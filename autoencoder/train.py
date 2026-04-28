"""
train.py  —  Autoencoder training loop
---------------------------------------
Trains the SceneAutoencoder and saves:
    checkpoints/autoencoder_best.pt     best val-loss checkpoint
    checkpoints/autoencoder_last.pt     final checkpoint
    data/autoencoder_train_log.csv      per-epoch loss log

Usage:
    python autoencoder/train.py
    python autoencoder/train.py --epochs 150 --latent-dim 256 --batch-size 32
    python autoencoder/train.py --resume checkpoints/autoencoder_last.pt
"""

import sys
import csv
import json
import argparse
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tokenizer.torch_dataset import SceneDataset
from autoencoder.model import SceneAutoencoder, masked_scene_loss


# ─────────────────────────────────────────────────────────────
#  Training helpers
# ─────────────────────────────────────────────────────────────

def run_epoch(model, loader, optimizer, device, train: bool):
    model.train(train)
    total_loss = total_mse = total_bce = 0.0
    n_batches  = 0

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for tokens, masks in loader:
            tokens = tokens.to(device)
            masks  = masks.to(device)

            recon_raw, z = model(tokens, masks)

            # Targets: normalise continuous fields (same as encoder input)
            target = model.normalise(tokens)

            loss, info = masked_scene_loss(recon_raw, target, masks)

            if train:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            total_loss += info["loss"]
            total_mse  += info["mse"]
            total_bce  += info["bce"]
            n_batches  += 1

    n = max(n_batches, 1)
    return total_loss / n, total_mse / n, total_bce / n


def save_checkpoint(model, optimizer, scheduler, epoch, val_loss, path, model_cfg=None):
    torch.save({
        "epoch":            epoch,
        "val_loss":         val_loss,
        "model_state_dict": model.state_dict(),
        "optimizer":        optimizer.state_dict(),
        "scheduler":        scheduler.state_dict(),
        "model_cfg":        model_cfg or {"d_model": model.d_model, "latent_dim": model.latent_dim},
    }, path)


def load_checkpoint(path, model, optimizer, scheduler, device):
    ckpt = torch.load(path, map_location=device)
    state_key = "model_state_dict" if "model_state_dict" in ckpt else "model"
    model.load_state_dict(ckpt[state_key])
    optimizer.load_state_dict(ckpt["optimizer"])
    scheduler.load_state_dict(ckpt["scheduler"])
    return ckpt["epoch"], ckpt["val_loss"]


# ─────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Train SceneAutoencoder")
    parser.add_argument("--data",       default="data")
    parser.add_argument("--out",        default="checkpoints")
    parser.add_argument("--epochs",     type=int,   default=200)
    parser.add_argument("--batch-size", type=int,   default=64)
    parser.add_argument("--lr",         type=float, default=5e-4)
    parser.add_argument("--d-model",    type=int,   default=64)
    parser.add_argument("--latent-dim", type=int,   default=64)
    parser.add_argument("--n-enc",      type=int,   default=3)
    parser.add_argument("--n-dec",      type=int,   default=3)
    parser.add_argument("--n-heads",    type=int,   default=4)
    parser.add_argument("--dropout",    type=float, default=0.35)
    parser.add_argument("--patience",   type=int,   default=20,
                        help="Early stopping patience (epochs)")
    parser.add_argument("--resume",     default=None,
                        help="Path to checkpoint to resume from")
    parser.add_argument("--mse-weight", type=float, default=1.0)
    parser.add_argument("--bce-weight", type=float, default=0.5)
    parser.add_argument("--augment", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="Apply scene augmentation to training data (default: on)")
    args = parser.parse_args()

    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir   = Path(args.out)
    out_dir.mkdir(exist_ok=True)
    data_root = Path(args.data)

    print(f"\n{'='*60}")
    print(f"  Scene Autoencoder Training")
    print(f"{'='*60}")
    print(f"  Device     : {device}")
    print(f"  d_model    : {args.d_model}   latent_dim : {args.latent_dim}")
    print(f"  enc_layers : {args.n_enc}     dec_layers : {args.n_dec}")
    print(f"  batch_size : {args.batch_size}  lr: {args.lr}  epochs: {args.epochs}")
    print(f"  patience   : {args.patience}  augment: {args.augment}")
    print()

    # ── Datasets ──────────────────────────────────────────────
    splits = json.loads((data_root / "splits.json").read_text())
    ds_train = SceneDataset(data_root, run_filter=splits["train"], augment=args.augment)
    ds_val   = SceneDataset(data_root, run_filter=splits["val"],   augment=False)

    train_loader = DataLoader(ds_train, batch_size=args.batch_size,
                              shuffle=True,  num_workers=0, pin_memory=False)
    val_loader   = DataLoader(ds_val,   batch_size=args.batch_size,
                              shuffle=False, num_workers=0, pin_memory=False)

    # ── Model ─────────────────────────────────────────────────
    model = SceneAutoencoder(
        stats_path   = data_root / "stats.json",
        d_model      = args.d_model,
        n_heads      = args.n_heads,
        n_enc_layers = args.n_enc,
        n_dec_layers = args.n_dec,
        latent_dim   = args.latent_dim,
        dropout      = args.dropout,
    ).to(device)

    print(f"  Model parameters: {model.n_parameters():,}")
    print()

    # ── Optimiser & scheduler ─────────────────────────────────
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=7, min_lr=1e-6
    )

    # ── Resume ────────────────────────────────────────────────
    start_epoch   = 0
    best_val_loss = float("inf")
    if args.resume and Path(args.resume).exists():
        start_epoch, best_val_loss = load_checkpoint(
            args.resume, model, optimizer, scheduler, device
        )
        print(f"  Resumed from {args.resume}  (epoch {start_epoch}, val_loss {best_val_loss:.4f})")

    # ── CSV log ───────────────────────────────────────────────
    log_path = data_root / "autoencoder_train_log.csv"
    log_exists = log_path.exists() and args.resume
    log_file   = log_path.open("a" if log_exists else "w", newline="")
    csv_writer = csv.writer(log_file)
    if not log_exists:
        csv_writer.writerow(["epoch", "train_loss", "train_mse", "train_bce",
                             "val_loss", "val_mse", "val_bce", "lr", "elapsed_s"])

    # ── Training loop ─────────────────────────────────────────
    patience_counter = 0
    best_path = out_dir / "autoencoder_best.pt"
    last_path = out_dir / "autoencoder_last.pt"

    model_cfg = {
        "d_model":      args.d_model,
        "latent_dim":   args.latent_dim,
        "n_heads":      args.n_heads,
        "n_enc_layers": args.n_enc,
        "n_dec_layers": args.n_dec,
        "dropout":      args.dropout,
    }

    print(f"  {'Epoch':>6}  {'Train':>9}  {'Val':>9}  "
          f"{'MSE':>8}  {'BCE':>8}  {'LR':>9}  {'Time':>7}  Status")
    print(f"  {'-'*75}")

    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()

        tr_loss, tr_mse, tr_bce = run_epoch(
            model, train_loader, optimizer, device, train=True
        )
        va_loss, va_mse, va_bce = run_epoch(
            model, val_loader, optimizer, device, train=False
        )

        scheduler.step(va_loss)
        elapsed = time.time() - t0
        lr_now  = optimizer.param_groups[0]["lr"]

        # Early stopping
        status = ""
        if va_loss < best_val_loss:
            best_val_loss    = va_loss
            patience_counter = 0
            save_checkpoint(model, optimizer, scheduler, epoch, va_loss, best_path, model_cfg)
            status = "  <- best"
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"\n  Early stopping at epoch {epoch} "
                      f"(no improvement for {args.patience} epochs)")
                break

        # Log
        csv_writer.writerow([epoch, tr_loss, tr_mse, tr_bce,
                              va_loss, va_mse, va_bce, lr_now, f"{elapsed:.1f}"])
        log_file.flush()

        print(f"  {epoch:>6}  {tr_loss:>9.5f}  {va_loss:>9.5f}  "
              f"{va_mse:>8.5f}  {va_bce:>8.5f}  {lr_now:>9.2e}  "
              f"{elapsed:>5.1f}s{status}")

    # Save last checkpoint
    save_checkpoint(model, optimizer, scheduler, epoch, va_loss, last_path, model_cfg)
    log_file.close()

    print(f"\n{'='*60}")
    print(f"  Training complete.")
    print(f"  Best val loss : {best_val_loss:.5f}")
    print(f"  Best model    : {best_path}")
    print(f"  Last model    : {last_path}")
    print(f"  Training log  : {log_path}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
