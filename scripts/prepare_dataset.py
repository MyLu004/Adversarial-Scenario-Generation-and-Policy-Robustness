"""
prepare_dataset.py  —  Phase 2 data preparation (run before autoencoder)
-------------------------------------------------------------------------
Does three things in order:

  1. Tokenizes every annotation JSON in data/ and saves numpy arrays:
         data/tokenized/<run_name>/tokens.npy   (T, 70, 13)  float32
         data/tokenized/<run_name>/masks.npy    (T, 70)      bool
         data/tokenized/<run_name>/meta.json    per-frame metadata

  2. Creates a reproducible train / val / test split BY RUN (not by frame)
     and saves it to:
         data/splits.json

  3. Computes normalization statistics (mean, std per field) on the
     TRAINING RUNS ONLY and saves them to:
         data/stats.json

Usage:
    python scripts/prepare_dataset.py
    python scripts/prepare_dataset.py --data data --seed 42 --val 0.15 --test 0.15
"""

import sys
import json
import random
import argparse
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tokenizer import SceneTokenizer, schema


# ─────────────────────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────────────────────

def discover_runs(data_root: Path) -> list[Path]:
    """Return sorted list of valid dataset run directories."""
    return sorted(
        d for d in data_root.iterdir()
        if d.is_dir()
        and (d / "annotations").exists()
        and any((d / "annotations").glob("*.json"))
    )


def split_runs(runs: list[Path], val_frac: float, test_frac: float, seed: int):
    """
    Split run list into train / val / test by run (not by frame).
    Stratified by map so each split has representation from every map.
    """
    # Group by map name (first segment of folder name)
    from collections import defaultdict
    by_map = defaultdict(list)
    for r in runs:
        map_name = r.name.split("_")[0]
        by_map[map_name].append(r)

    train, val, test = [], [], []
    rng = random.Random(seed)

    for map_name, map_runs in sorted(by_map.items()):
        shuffled = list(map_runs)
        rng.shuffle(shuffled)
        n      = len(shuffled)
        n_test = max(1, round(n * test_frac))
        n_val  = max(1, round(n * val_frac))
        n_train = n - n_test - n_val

        # Ensure at least 1 in each split if possible
        if n_train < 1 and n >= 3:
            n_train = 1
        if n_val < 1 and n >= 2:
            n_val = 1

        test  += shuffled[:n_test]
        val   += shuffled[n_test:n_test + n_val]
        train += shuffled[n_test + n_val:]

    return sorted(train), sorted(val), sorted(test)


def compute_stats(tokenized_dir: Path, train_runs: list[Path]) -> dict:
    """
    Compute per-field mean and std from TRAINING RUNS ONLY.
    Returns dict: {field_name: {mean, std, min, max}}
    """
    tokenizer = SceneTokenizer()
    all_tokens_list = []
    all_masks_list  = []

    for run in train_runs:
        t_dir = tokenized_dir / run.name
        tok_path  = t_dir / "tokens.npy"
        mask_path = t_dir / "masks.npy"
        if not tok_path.exists():
            continue
        all_tokens_list.append(np.load(tok_path))
        all_masks_list.append(np.load(mask_path))

    if not all_tokens_list:
        raise RuntimeError("No tokenized training runs found for stats computation.")

    all_tokens = np.concatenate(all_tokens_list, axis=0)   # (N_total, 70, 13)
    all_masks  = np.concatenate(all_masks_list,  axis=0)   # (N_total, 70)
    return tokenizer.stats(all_tokens, all_masks)


# ─────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Phase 2 dataset preparation")
    parser.add_argument("--data",  default="data",    help="Root data directory")
    parser.add_argument("--seed",  type=int, default=42)
    parser.add_argument("--val",   type=float, default=0.15, help="Val fraction")
    parser.add_argument("--test",  type=float, default=0.15, help="Test fraction")
    args = parser.parse_args()

    data_root     = Path(args.data)
    tokenized_dir = data_root / "tokenized"
    tokenized_dir.mkdir(exist_ok=True)

    tokenizer = SceneTokenizer()

    # ── Step 1: Tokenize all runs ─────────────────────────────
    print("\n" + "="*60)
    print("  Step 1 — Tokenize all runs")
    print("="*60)

    runs = discover_runs(data_root)
    if not runs:
        print("ERROR: no valid run folders found in", data_root)
        sys.exit(1)

    print(f"  Found {len(runs)} run(s)\n")
    total_frames = 0

    for run in runs:
        out_dir = tokenized_dir / run.name
        tok_path  = out_dir / "tokens.npy"
        mask_path = out_dir / "masks.npy"
        meta_path = out_dir / "meta.json"

        # Skip if already tokenized AND source data hasn't grown
        if tok_path.exists() and mask_path.exists():
            n     = np.load(tok_path, mmap_mode="r").shape[0]
            n_src = len(list((run / "annotations").glob("*.json")))
            if n >= n_src:
                print(f"  [skip]  {run.name:<50}  already tokenized ({n} frames)")
                total_frames += n
                continue
            print(f"  [redo]  {run.name:<50}  source={n_src} frames, tokenized={n} -- re-tokenizing")

        out_dir.mkdir(exist_ok=True)
        try:
            tokens, masks, meta = tokenizer.tokenize_run(run)
        except Exception as e:
            print(f"  [FAIL]  {run.name}: {e}")
            continue

        np.save(tok_path,  tokens)
        np.save(mask_path, masks)
        with open(meta_path, "w") as f:
            json.dump(meta, f)

        total_frames += tokens.shape[0]
        n_valid_mean = masks.sum(axis=1).mean()
        print(f"  [done]  {run.name:<50}  {tokens.shape[0]} frames  "
              f"({n_valid_mean:.1f} valid tokens/frame)")

    print(f"\n  Total frames tokenized: {total_frames}")

    # ── Step 2: Train / val / test split ─────────────────────
    print("\n" + "="*60)
    print("  Step 2 — Train / Val / Test split  (by run)")
    print("="*60)

    # Only split runs that were successfully tokenized
    tokenized_runs = [r for r in runs if (tokenized_dir / r.name / "tokens.npy").exists()]
    train_runs, val_runs, test_runs = split_runs(
        tokenized_runs, args.val, args.test, args.seed
    )

    splits = {
        "train": [r.name for r in train_runs],
        "val":   [r.name for r in val_runs],
        "test":  [r.name for r in test_runs],
        "seed":  args.seed,
        "val_frac":  args.val,
        "test_frac": args.test,
    }
    splits_path = data_root / "splits.json"
    with open(splits_path, "w") as f:
        json.dump(splits, f, indent=2)

    def frame_count(run_list):
        total = 0
        for r in run_list:
            p = tokenized_dir / r.name / "tokens.npy"
            if p.exists():
                total += np.load(p, mmap_mode="r").shape[0]
        return total

    print(f"\n  Train  ({len(train_runs):2d} runs, {frame_count(train_runs):5d} frames):")
    for r in train_runs:
        print(f"    {r.name}")
    print(f"\n  Val    ({len(val_runs):2d} runs, {frame_count(val_runs):5d} frames):")
    for r in val_runs:
        print(f"    {r.name}")
    print(f"\n  Test   ({len(test_runs):2d} runs, {frame_count(test_runs):5d} frames):")
    for r in test_runs:
        print(f"    {r.name}")
    print(f"\n  Saved -> {splits_path}")

    # ── Step 3: Normalization statistics (training set only) ──
    print("\n" + "="*60)
    print("  Step 3 — Normalization statistics  (training set only)")
    print("="*60)

    stats = compute_stats(tokenized_dir, train_runs)

    stats_path = data_root / "stats.json"
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)

    print(f"\n  {'Field':<18}  {'Mean':>8}  {'Std':>8}  {'Min':>8}  {'Max':>8}")
    print(f"  {'-'*56}")
    for name, s in stats.items():
        print(f"  {name:<18}  {s['mean']:8.4f}  {s['std']:8.4f}"
              f"  {s['min']:8.4f}  {s['max']:8.4f}")
    print(f"\n  Saved -> {stats_path}")

    # ── Done ──────────────────────────────────────────────────
    print("\n" + "="*60)
    print("  All done. Ready to build the autoencoder.")
    print(f"  Tokenized arrays : {tokenized_dir}")
    print(f"  Split manifest   : {splits_path}")
    print(f"  Norm stats       : {stats_path}")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()
