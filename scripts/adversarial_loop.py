"""
scripts/adversarial_loop.py
----------------------------
Outer adversarial training loop.

Each iteration:
  1. Generate adversarial scenarios (guided diffusion)
  2. Inject into CARLA and collect failure data
  3. Compute failure scores
  4. Fine-tune FailurePredictor on new (z, score) pairs
  5. Run PPO update for --rl-steps steps with adversarial scenarios

Usage:
    .venv/Scripts/python.exe scripts/adversarial_loop.py \
        --iterations 10 --n-scenes 50 --rl-steps 50000
    .venv/Scripts/python.exe scripts/adversarial_loop.py \
        --dry-run --iterations 1 --n-scenes 5
"""

import sys
import csv
import json
import argparse
import subprocess
import numpy as np
from pathlib import Path
from copy import deepcopy

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import torch
from torch.optim import Adam
from torch.utils.data import DataLoader, TensorDataset

from adversarial.guided_sampler    import generate_adversarial_latents
from adversarial.failure_predictor import FailurePredictor, load_failure_predictor
from rl.failure_reward             import collect_episode_trajectories, failure_score

CKPT_DIR    = REPO_ROOT / "checkpoints"
DATA_DIR    = REPO_ROOT / "data"
ADV_NPY     = DATA_DIR / "latents" / "adversarial.npy"
RESULTS_JSON= DATA_DIR / "injection_results.json"
LOOP_LOG    = DATA_DIR / "adversarial_loop_log.csv"
PRED_BEST   = CKPT_DIR / "failure_predictor_best.pt"
PRED_LAST   = CKPT_DIR / "failure_predictor_last.pt"
RL_BEST     = CKPT_DIR / "rl_policy_best.pt"
RL_LAST     = CKPT_DIR / "rl_policy_last.pt"


# ─────────────────────────────────────────────────────────────────────────────
#  Fine-tune failure predictor on new data (short update, 20 epochs)
# ─────────────────────────────────────────────────────────────────────────────

def finetune_predictor(
    predictor:  FailurePredictor,
    latents_z:  np.ndarray,      # (N, 64)
    episodes:   list,            # list of episode result dicts with failure_score
    device:     torch.device,
    lr:         float = 1e-3,
    epochs:     int   = 20,
    batch:      int   = 32,
):
    idx_to_z = {ep["scene_idx"]: latents_z[ep["scene_idx"]]
                for ep in episodes
                if 0 <= ep.get("scene_idx", -1) < len(latents_z)}
    zs, scores = [], []
    for ep in episodes:
        sidx = ep.get("scene_idx", -1)
        if sidx in idx_to_z:
            zs.append(idx_to_z[sidx])
            scores.append(ep["failure_score"])

    if len(zs) < 2:
        print("  [skip predictor finetune] not enough paired samples")
        return

    Z  = torch.tensor(np.stack(zs), dtype=torch.float32)
    S  = torch.tensor(scores,        dtype=torch.float32)
    dl = DataLoader(TensorDataset(Z, S), batch_size=batch, shuffle=True)

    opt = Adam(predictor.parameters(), lr=lr)
    predictor.train()
    for ep_i in range(epochs):
        for zb, sb in dl:
            zb, sb = zb.to(device), sb.to(device)
            loss = torch.nn.functional.mse_loss(predictor(zb), sb)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(predictor.parameters(), 1.0)
            opt.step()
    predictor.eval()

    def save(path):
        torch.save({
            "model_state_dict": predictor.state_dict(),
            "model_cfg":        {"latent_dim": 64, "hidden": 128},
        }, path)
    save(PRED_LAST)
    save(PRED_BEST)   # treat each iteration's update as "best" for guided sampling


# ─────────────────────────────────────────────────────────────────────────────
#  RL fine-tune step (n steps of PPO in the adversarial env)
# ─────────────────────────────────────────────────────────────────────────────

def finetune_policy(args, adv_latents_path: str, rl_steps: int):
    """Launch rl/train.py as a subprocess for rl_steps total steps."""
    cmd = [
        str(REPO_ROOT / ".venv" / "Scripts" / "python.exe"),
        str(REPO_ROOT / "rl" / "train.py"),
        "--total-steps", str(rl_steps),
        "--map",         args.map,
        "--host",        args.host,
        "--port",        str(args.port),
        "--latents",     adv_latents_path,
    ]
    if RL_LAST.exists():
        cmd += ["--resume", str(RL_LAST)]
    print(f"  Launching PPO for {rl_steps:,} steps ...")
    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        print(f"  [WARN] rl/train.py exited with code {result.returncode}")


# ─────────────────────────────────────────────────────────────────────────────
#  Main loop
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations",     type=int,   default=10)
    parser.add_argument("--n-scenes",       type=int,   default=50)
    parser.add_argument("--rl-steps",       type=int,   default=50_000)
    parser.add_argument("--guidance-scale", type=float, default=2.0)
    parser.add_argument("--map",            default="Town03")
    parser.add_argument("--host",           default="localhost")
    parser.add_argument("--port",           type=int,   default=2000)
    parser.add_argument("--device",         default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dry-run",        action="store_true",
                        help="Skip CARLA — use random failure scores to test loop logic")
    args = parser.parse_args()

    device = torch.device(args.device)
    CKPT_DIR.mkdir(exist_ok=True)
    DATA_DIR.mkdir(exist_ok=True)

    # ── Load or init failure predictor ───────────────────────────────────────
    if PRED_BEST.exists():
        print(f"Loading failure predictor from {PRED_BEST}")
        predictor = load_failure_predictor(PRED_BEST, device)
        predictor.train()
    else:
        print("Initialising new FailurePredictor (no checkpoint found)")
        predictor = FailurePredictor().to(device)

    # ── CSV log ───────────────────────────────────────────────────────────────
    LOOP_LOG.parent.mkdir(exist_ok=True)
    log_f = open(LOOP_LOG, "a", newline="")
    log_w = csv.writer(log_f)
    if LOOP_LOG.stat().st_size == 0:
        log_w.writerow(["iteration", "mean_failure_score",
                        "collision_rate", "mean_episode_return"])

    for iteration in range(1, args.iterations + 1):
        print(f"\n{'='*60}")
        print(f"  Adversarial Loop  |  Iteration {iteration}/{args.iterations}")
        print(f"{'='*60}")

        # ── Step 1: Generate adversarial latents ──────────────────────────────
        if args.dry_run or not PRED_BEST.exists():
            print("  [Step 1] Dry-run / no predictor — using unguided diffusion samples")
            from diffusion.model   import EDMDenoiser
            from diffusion.sampler import edm_sample
            diff_ck = torch.load(str(CKPT_DIR / "diffusion_best.pt"), map_location=device)
            cfg     = diff_ck.get("model_cfg", {})
            den     = EDMDenoiser(
                latent_dim=cfg.get("latent_dim", 64),
                hidden_dim=cfg.get("hidden_dim", 256),
                emb_dim   =cfg.get("emb_dim",    128),
            )
            den.load_state_dict(diff_ck["model_state_dict"])
            z = edm_sample(den, n_samples=args.n_scenes, device=args.device).numpy()
            ADV_NPY.parent.mkdir(exist_ok=True)
            np.save(str(ADV_NPY), z)
        else:
            print(f"  [Step 1] Generating {args.n_scenes} adversarial latents ...")
            z = generate_adversarial_latents(
                n_samples=args.n_scenes,
                guidance_scale=args.guidance_scale,
                out_path=str(ADV_NPY),
                device=args.device,
            )

        # ── Step 2: Inject into CARLA (or dry-run) ────────────────────────────
        if args.dry_run:
            print("  [Step 2] Dry-run — generating synthetic failure data ...")
            episodes = []
            for i in range(args.n_scenes):
                ep = {
                    "scene_idx": i,
                    "collision": bool(np.random.rand() < 0.3),
                    "min_npc_distance": float(np.random.uniform(1.0, 15.0)),
                    "ego_positions": [[float(j), 0.0] for j in range(20)],
                    "ticks_completed": 200,
                    "spawned_npcs": 3,
                    "spawned_peds": 1,
                }
                ep["failure_score"] = failure_score(ep)
                episodes.append(ep)
            RESULTS_JSON.write_text(json.dumps(episodes, indent=2))
        else:
            print(f"  [Step 2] Injecting {args.n_scenes} scenes into CARLA ...")
            cmd = [
                str(REPO_ROOT / ".venv" / "Scripts" / "python.exe"),
                str(REPO_ROOT / "scripts" / "inject_scenario.py"),
                "--latents", str(ADV_NPY),
                "--n-scenes", str(args.n_scenes),
                "--map", args.map,
                "--host", args.host,
                "--port", str(args.port),
                "--out", str(RESULTS_JSON),
            ]
            result = subprocess.run(cmd, check=False)
            if result.returncode != 0:
                print(f"  [WARN] inject_scenario.py exited {result.returncode}")
            episodes = collect_episode_trajectories(RESULTS_JSON)

        # ── Step 3: Compute failure scores ────────────────────────────────────
        print(f"  [Step 3] Computing failure scores for {len(episodes)} episodes ...")
        scores     = [ep["failure_score"] for ep in episodes]
        col_rate   = float(np.mean([ep.get("collision", False) for ep in episodes]))
        mean_score = float(np.mean(scores)) if scores else 0.0
        print(f"    mean_failure={mean_score:.4f}  collision_rate={col_rate:.2f}")

        # ── Step 4: Fine-tune failure predictor ───────────────────────────────
        print("  [Step 4] Fine-tuning FailurePredictor (20 epochs) ...")
        adv_latents = np.load(str(ADV_NPY)).astype(np.float32)
        finetune_predictor(predictor, adv_latents, episodes, device)

        # ── Step 5: PPO policy update ─────────────────────────────────────────
        if args.dry_run:
            print("  [Step 5] Dry-run — skipping PPO (no CARLA)")
            mean_ep_return = 0.0
        else:
            print(f"  [Step 5] PPO fine-tune for {args.rl_steps:,} steps ...")
            finetune_policy(args, str(ADV_NPY), args.rl_steps)
            # Read last line of rl log for mean return
            mean_ep_return = 0.0
            rl_log = DATA_DIR / "rl_train_log.csv"
            if rl_log.exists():
                rows = rl_log.read_text().strip().splitlines()
                if len(rows) > 1:
                    try:
                        mean_ep_return = float(rows[-1].split(",")[2])
                    except (IndexError, ValueError):
                        pass

        # ── Step 6: Log iteration summary ─────────────────────────────────────
        log_w.writerow([iteration, mean_score, col_rate, mean_ep_return])
        log_f.flush()
        print(f"\n  [OK] Iteration {iteration} complete  "
              f"failure={mean_score:.4f}  collision={col_rate:.2f}  "
              f"ep_return={mean_ep_return:.2f}")

    log_f.close()
    print("\nAdversarial loop complete.")


if __name__ == "__main__":
    main()
