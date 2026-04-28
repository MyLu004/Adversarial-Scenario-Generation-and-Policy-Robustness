"""
adversarial/failure_predictor.py
---------------------------------
MLP that predicts failure_score ∈ [0,1] from a latent z ∈ R^64.
Used as the classifier for guided diffusion sampling.

Training data:
    data/latents/generated.npy   — latent vectors  (N, 64)
    data/injection_results.json  — failure scores  (list of dicts)

Usage:
    .venv/Scripts/python.exe adversarial/failure_predictor.py
"""

import sys
import csv
import json
import argparse
import numpy as np
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader, TensorDataset, random_split

from rl.failure_reward import collect_episode_trajectories

CKPT_DIR     = REPO_ROOT / "checkpoints"
LOG_CSV      = REPO_ROOT / "data" / "failure_predictor_log.csv"
GENERATED    = REPO_ROOT / "data" / "latents" / "generated.npy"
RESULTS_JSON = REPO_ROOT / "data" / "injection_results.json"


# ─────────────────────────────────────────────────────────────────────────────
#  Model
# ─────────────────────────────────────────────────────────────────────────────

class FailurePredictor(nn.Module):
    """
    MLP(64 → 128 → 128 → 1) with ReLU, dropout=0.3, sigmoid output.
    """

    def __init__(self, latent_dim: int = 64, hidden: int = 128, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden,     hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden,     1),      nn.Sigmoid(),
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """z: (B, latent_dim) → (B,) scalar predictions."""
        return self.net(z).squeeze(-1)


def load_failure_predictor(ckpt_path: str | Path, device: torch.device) -> FailurePredictor:
    ckpt  = torch.load(str(ckpt_path), map_location=device)
    cfg   = ckpt.get("model_cfg", {})
    model = FailurePredictor(
        latent_dim=cfg.get("latent_dim", 64),
        hidden=cfg.get("hidden", 128),
        dropout=0.0,   # no dropout at inference
    )
    model.load_state_dict(ckpt["model_state_dict"])
    return model.to(device).eval()


# ─────────────────────────────────────────────────────────────────────────────
#  Training script
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--latents",  default=str(GENERATED))
    parser.add_argument("--results",  default=str(RESULTS_JSON))
    parser.add_argument("--epochs",   type=int,   default=100)
    parser.add_argument("--lr",       type=float, default=1e-3)
    parser.add_argument("--batch",    type=int,   default=32)
    parser.add_argument("--device",   default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--resume",   default=None)
    args = parser.parse_args()

    device = torch.device(args.device)
    CKPT_DIR.mkdir(exist_ok=True)

    # ── Load and pair data ────────────────────────────────────────────────────
    latents  = np.load(args.latents).astype(np.float32)          # (N, 64)
    episodes = collect_episode_trajectories(args.results)

    if not episodes:
        print("[ERROR] No episode results found. Run inject_scenario.py first.")
        sys.exit(1)

    # Build (z, score) pairs aligned by scene_idx
    idx_to_z = {i: latents[i] for i in range(len(latents))}
    zs, scores = [], []
    for ep in episodes:
        sidx = ep.get("scene_idx", -1)
        if sidx in idx_to_z:
            zs.append(idx_to_z[sidx])
            scores.append(ep["failure_score"])

    if len(zs) < 4:
        print(f"[ERROR] Only {len(zs)} paired samples — need at least 4.")
        sys.exit(1)

    Z      = torch.tensor(np.stack(zs),        dtype=torch.float32)
    S      = torch.tensor(scores,               dtype=torch.float32)
    ds     = TensorDataset(Z, S)
    n_val  = max(1, int(0.2 * len(ds)))
    n_train= len(ds) - n_val
    train_ds, val_ds = random_split(ds, [n_train, n_val],
                                    generator=torch.Generator().manual_seed(42))

    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True)
    val_dl   = DataLoader(val_ds,   batch_size=args.batch)

    print(f"Dataset: {n_train} train / {n_val} val")

    # ── Model ─────────────────────────────────────────────────────────────────
    model  = FailurePredictor().to(device)
    optim  = Adam(model.parameters(), lr=args.lr, weight_decay=1e-3)
    best_val_loss = float("inf")

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        optim.load_state_dict(ckpt["optimizer_state_dict"])
        best_val_loss = ckpt.get("best_val_loss", best_val_loss)
        print(f"Resumed from {args.resume}")

    # ── CSV logger ────────────────────────────────────────────────────────────
    LOG_CSV.parent.mkdir(exist_ok=True)
    log_f = open(LOG_CSV, "w", newline="")
    log_w = csv.writer(log_f)
    log_w.writerow(["epoch", "train_mse", "val_mse"])

    # ── Training loop ─────────────────────────────────────────────────────────
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for zb, sb in train_dl:
            zb, sb = zb.to(device), sb.to(device)
            pred   = model(zb)
            loss   = nn.functional.mse_loss(pred, sb)
            optim.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            train_loss += loss.item() * len(zb)
        train_loss /= n_train

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for zb, sb in val_dl:
                zb, sb = zb.to(device), sb.to(device)
                val_loss += nn.functional.mse_loss(model(zb), sb).item() * len(zb)
        val_loss /= n_val

        log_w.writerow([epoch, train_loss, val_loss])
        log_f.flush()

        if epoch % 10 == 0:
            print(f"  epoch {epoch:4d}  train={train_loss:.5f}  val={val_loss:.5f}")

        def save(path):
            torch.save({
                "model_state_dict":     model.state_dict(),
                "optimizer_state_dict": optim.state_dict(),
                "model_cfg":            {"latent_dim": 64, "hidden": 128, "dropout": 0.3},
                "best_val_loss":        best_val_loss,
                "epoch":                epoch,
            }, path)

        save(CKPT_DIR / "failure_predictor_last.pt")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save(CKPT_DIR / "failure_predictor_best.pt")

    log_f.close()
    print(f"\nDone. Best val MSE: {best_val_loss:.5f}")
