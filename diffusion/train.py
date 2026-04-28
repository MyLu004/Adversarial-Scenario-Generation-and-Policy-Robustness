"""
diffusion/train.py
------------------
Training loop for the EDM Scenario Diffusion Model.

Usage
-----
  .venv/Scripts/python.exe diffusion/train.py
  .venv/Scripts/python.exe diffusion/train.py --epochs 200 --hidden-dim 256 --batch-size 256
  .venv/Scripts/python.exe diffusion/train.py --resume

Outputs
-------
  checkpoints/diffusion_best.pt   -- best val-loss checkpoint
  checkpoints/diffusion_last.pt   -- checkpoint after every epoch
  data/diffusion_train_log.csv    -- per-epoch training log
"""

import sys
import argparse
import csv
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from diffusion.model import EDMDenoiser, edm_loss


# ── Paths ──────────────────────────────────────────────────────────────────────
LATENTS_DIR  = REPO_ROOT / "data" / "latents"
CKPT_DIR     = REPO_ROOT / "checkpoints"
LOG_CSV      = REPO_ROOT / "data" / "diffusion_train_log.csv"


# ─────────────────────────────────────────────────────────────────────────────
#  Argument parsing
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Train EDM Diffusion Model")
    p.add_argument("--epochs",      type=int,   default=300,   help="Max epochs (default 300)")
    p.add_argument("--batch-size",  type=int,   default=256,   help="Batch size (default 256)")
    p.add_argument("--hidden-dim",  type=int,   default=512,   help="MLP hidden dim (default 512)")
    p.add_argument("--emb-dim",     type=int,   default=128,   help="Noise emb dim (default 128)")
    p.add_argument("--lr",          type=float, default=1e-3,  help="Learning rate (default 1e-3)")
    p.add_argument("--patience",    type=int,   default=30,    help="Early stopping patience (default 30)")
    p.add_argument("--sigma-data",  type=float, default=0.85,  help="EDM sigma_data (default 0.85)")
    p.add_argument("--dropout",      type=float, default=0.20,  help="MLP dropout (default 0.20)")
    p.add_argument("--latent-noise", type=float, default=0.05,
                   help="Sigma for latent noise augmentation (0 to disable, default 0.05)")
    p.add_argument("--resume",      action="store_true",       help="Resume from diffusion_last.pt")
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
#  Data loading
# ─────────────────────────────────────────────────────────────────────────────

def load_datasets(batch_size: int):
    """Load train.npy and val.npy as TensorDatasets / DataLoaders.
    Rows with any NaN (from empty-mask frames) are removed before training."""
    train_z = np.load(str(LATENTS_DIR / "train.npy")).astype(np.float32)
    val_z   = np.load(str(LATENTS_DIR / "val.npy")).astype(np.float32)

    for name, z in [("train", train_z), ("val", val_z)]:
        nan_rows = np.isnan(z).any(axis=1).sum()
        if nan_rows:
            print(f"  [warn] {name}: {nan_rows} NaN rows removed")

    train_z = train_z[~np.isnan(train_z).any(axis=1)]
    val_z   = val_z[~np.isnan(val_z).any(axis=1)]

    print(f"Train latents : {train_z.shape}")
    print(f"Val   latents : {val_z.shape}")

    train_ds = TensorDataset(torch.from_numpy(train_z))
    val_ds   = TensorDataset(torch.from_numpy(val_z))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=0, drop_last=False)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                              num_workers=0, drop_last=False)

    return train_loader, val_loader, train_z.shape[1]


# ─────────────────────────────────────────────────────────────────────────────
#  Checkpoint helpers
# ─────────────────────────────────────────────────────────────────────────────

def save_checkpoint(path: Path, epoch: int, val_loss: float,
                    model, optimizer, scheduler, model_cfg: dict):
    torch.save({
        "epoch":            epoch,
        "val_loss":         val_loss,
        "model_state_dict": model.state_dict(),
        "optimizer":        optimizer.state_dict(),
        "scheduler":        scheduler.state_dict(),
        "model_cfg":        model_cfg,
    }, str(path))


def load_checkpoint(path: Path, model, optimizer, scheduler):
    ckpt = torch.load(str(path), map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"])
    optimizer.load_state_dict(ckpt["optimizer"])
    scheduler.load_state_dict(ckpt["scheduler"])
    return ckpt["epoch"], ckpt["val_loss"]


# ─────────────────────────────────────────────────────────────────────────────
#  One-epoch helpers
# ─────────────────────────────────────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, device, sigma_aug: float = 0.05):
    model.train()
    total_loss = 0.0
    n_batches  = 0
    for (z_batch,) in loader:
        z_batch = z_batch.to(device)
        optimizer.zero_grad()
        if sigma_aug > 0.0:
            z_aug = z_batch + sigma_aug * torch.randn_like(z_batch)
        else:
            z_aug = z_batch
        loss = edm_loss(model, z_aug)
        loss.backward()
        # Gradient clipping for stability
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item()
        n_batches  += 1
    return total_loss / max(n_batches, 1)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total_loss = 0.0
    n_batches  = 0
    for (z_batch,) in loader:
        z_batch = z_batch.to(device)
        loss = edm_loss(model, z_batch)
        total_loss += loss.item()
        n_batches  += 1
    return total_loss / max(n_batches, 1)


# ─────────────────────────────────────────────────────────────────────────────
#  Main training loop
# ─────────────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice       : {device}")
    print(f"Epochs       : {args.epochs}")
    print(f"Batch size   : {args.batch_size}")
    print(f"Hidden dim   : {args.hidden_dim}")
    print(f"Emb dim      : {args.emb_dim}")
    print(f"LR           : {args.lr}")
    print(f"Patience     : {args.patience}")
    print(f"Sigma data   : {args.sigma_data}")
    print(f"Dropout      : {args.dropout}")
    print(f"Latent noise : {args.latent_noise}")
    print(f"Resume       : {args.resume}\n")

    # ── Data ──────────────────────────────────────────────────────────────────
    train_loader, val_loader, latent_dim = load_datasets(args.batch_size)

    # ── Model ─────────────────────────────────────────────────────────────────
    model_cfg = {
        "latent_dim": latent_dim,
        "hidden_dim": args.hidden_dim,
        "emb_dim":    args.emb_dim,
        "sigma_data": args.sigma_data,
        "dropout":    args.dropout,
    }
    model = EDMDenoiser(**model_cfg).to(device)
    print(f"EDMDenoiser parameters: {model.n_parameters():,}\n")

    # ── Optimizer / Scheduler ─────────────────────────────────────────────────
    optimizer = torch.optim.AdamW(model.parameters(),
                                  lr=args.lr, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=10
    )

    # ── Resume ────────────────────────────────────────────────────────────────
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    last_ckpt = CKPT_DIR / "diffusion_last.pt"

    start_epoch = 1
    best_val    = float("inf")
    no_improve  = 0

    if args.resume and last_ckpt.exists():
        start_epoch, best_val = load_checkpoint(last_ckpt, model, optimizer, scheduler)
        start_epoch += 1
        print(f"Resumed from epoch {start_epoch - 1}  (best_val={best_val:.6f})\n")

    # ── CSV log ───────────────────────────────────────────────────────────────
    log_mode = "a" if (args.resume and LOG_CSV.exists()) else "w"
    csv_file = open(str(LOG_CSV), log_mode, newline="")
    writer   = csv.writer(csv_file)
    if log_mode == "w":
        writer.writerow(["epoch", "train_loss", "val_loss", "lr", "time_s", "status"])

    # ── Table header ──────────────────────────────────────────────────────────
    header = (f"{'Epoch':>6} | {'Train Loss':>10} | {'Val Loss':>10} | "
              f"{'LR':>9} | {'Time(s)':>7} | Status")
    print(header)
    print("-" * len(header))

    # ── Training loop ─────────────────────────────────────────────────────────
    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()

        train_loss = train_one_epoch(model, train_loader, optimizer, device,
                                     sigma_aug=args.latent_noise)
        val_loss   = evaluate(model, val_loader, device)
        elapsed    = time.time() - t0

        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step(val_loss)

        # ── Checkpoint logic ──────────────────────────────────────────────────
        status = ""
        if val_loss < best_val:
            best_val   = val_loss
            no_improve = 0
            status     = "BEST"
            save_checkpoint(CKPT_DIR / "diffusion_best.pt",
                            epoch, best_val, model, optimizer, scheduler, model_cfg)
        else:
            no_improve += 1
            status = f"no_improve={no_improve}"

        # Always save last checkpoint
        save_checkpoint(CKPT_DIR / "diffusion_last.pt",
                        epoch, val_loss, model, optimizer, scheduler, model_cfg)

        # ── Print row ─────────────────────────────────────────────────────────
        row_str = (f"{epoch:>6} | {train_loss:>10.6f} | {val_loss:>10.6f} | "
                   f"{current_lr:>9.2e} | {elapsed:>7.1f} | {status}")
        print(row_str)

        # ── CSV log ───────────────────────────────────────────────────────────
        writer.writerow([epoch, f"{train_loss:.6f}", f"{val_loss:.6f}",
                         f"{current_lr:.2e}", f"{elapsed:.1f}", status])
        csv_file.flush()

        # ── Early stopping ────────────────────────────────────────────────────
        if no_improve >= args.patience:
            print(f"\nEarly stopping at epoch {epoch} "
                  f"(no improvement for {args.patience} epochs).")
            break

    csv_file.close()

    print(f"\nTraining complete.")
    print(f"  Best val loss : {best_val:.6f}")
    print(f"  Best ckpt     : {CKPT_DIR / 'diffusion_best.pt'}")
    print(f"  Last ckpt     : {CKPT_DIR / 'diffusion_last.pt'}")
    print(f"  Log CSV       : {LOG_CSV}")


if __name__ == "__main__":
    main()
