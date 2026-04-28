"""
extract_latents.py
------------------
Encode all tokenized scenes through the Phase-2 autoencoder encoder and
save the resulting latent vectors for each data split.

Outputs
-------
  data/latents/train.npy  (2600, 64)  float32
  data/latents/val.npy    ( 600, 64)
  data/latents/test.npy   ( 800, 64)
  data/latents/meta.json  list of {run, frame, weather, map, split}
                          for ALL splits in order train -> val -> test

Usage
-----
  .venv/Scripts/python.exe scripts/extract_latents.py
"""

import sys
import json
from pathlib import Path

# Make repo-root importable regardless of where this script is invoked from
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader

from autoencoder.model import SceneAutoencoder

# ── Config ────────────────────────────────────────────────────────────────────
SPLITS_JSON      = REPO_ROOT / "data" / "splits.json"
TOKENIZED_DIR    = REPO_ROOT / "data" / "tokenized"
LATENTS_DIR      = REPO_ROOT / "data" / "latents"
CHECKPOINT       = REPO_ROOT / "checkpoints" / "autoencoder_best.pt"
STATS_PATH       = REPO_ROOT / "data" / "stats.json"
BATCH_SIZE       = 128


def load_autoencoder(ckpt_path: Path, stats_path: Path, device: torch.device):
    """Load SceneAutoencoder from checkpoint, reconstructing config from ckpt."""
    ckpt = torch.load(ckpt_path, map_location=device)
    cfg  = ckpt.get("model_cfg", {})

    # Fall back to known best-checkpoint values if keys are missing
    d_model      = cfg.get("d_model",      32)
    latent_dim   = cfg.get("latent_dim",   64)
    n_enc_layers = cfg.get("n_enc_layers", 2)
    n_dec_layers = cfg.get("n_dec_layers", 2)
    dropout      = cfg.get("dropout",      0.25)

    model = SceneAutoencoder(
        stats_path   = stats_path,
        d_model      = d_model,
        n_heads      = 4,
        n_enc_layers = n_enc_layers,
        n_dec_layers = n_dec_layers,
        latent_dim   = latent_dim,
        dropout      = dropout,
    )
    # Autoencoder checkpoint uses key "model" for the state dict
    state_key = "model_state_dict" if "model_state_dict" in ckpt else "model"
    model.load_state_dict(ckpt[state_key])
    model.to(device)
    model.eval()

    print(f"Loaded autoencoder  d_model={d_model}  latent_dim={latent_dim}  "
          f"n_enc={n_enc_layers}  n_dec={n_dec_layers}")
    return model


def load_split_data(runs: list[str]):
    """
    Load pre-tokenized npy files for a list of runs.
    Frames where all tokens are masked (empty scene) are skipped to prevent NaN latents.

    Returns
    -------
    tokens_list : list of np.ndarray  (N_clean, MAX_TOKENS, TOKEN_DIM)
    masks_list  : list of np.ndarray  (N_clean, MAX_TOKENS)
    meta_list   : list of dicts
    """
    tokens_all = []
    masks_all  = []
    meta_all   = []
    total_skipped = 0

    for run in runs:
        run_dir = TOKENIZED_DIR / run
        tok_file  = run_dir / "tokens.npy"
        mask_file = run_dir / "masks.npy"
        meta_file = run_dir / "meta.json"

        if not tok_file.exists():
            print(f"  [SKIP] {run}: tokens.npy not found")
            continue

        tokens = np.load(str(tok_file)).astype(np.float32)   # (N, 70, 13)
        masks  = np.load(str(mask_file)).astype(bool)         # (N, 70)
        meta   = json.loads(meta_file.read_text())            # list of dicts

        # Filter out frames with all-zero masks (empty scenes -> NaN encoder output)
        valid = masks.sum(axis=1) > 0                         # (N,) bool
        n_skip = (~valid).sum()
        if n_skip:
            total_skipped += n_skip
            tokens = tokens[valid]
            masks  = masks[valid]
            meta   = [m for m, v in zip(meta, valid) if v]

        tokens_all.append(tokens)
        masks_all.append(masks)
        meta_all.extend(meta)

        skip_str = f"  ({n_skip} empty skipped)" if n_skip else ""
        print(f"  {run:<50}  {tokens.shape[0]} frames{skip_str}")

    if total_skipped:
        print(f"  [total filtered] {total_skipped} empty-mask frames removed")

    tokens_all = np.concatenate(tokens_all, axis=0)
    masks_all  = np.concatenate(masks_all,  axis=0)
    return tokens_all, masks_all, meta_all


@torch.no_grad()
def encode_split(model, tokens_np, masks_np, device, split_name):
    """
    Encode all frames in (tokens_np, masks_np) into latent z.

    Returns
    -------
    latents : np.ndarray  (N, latent_dim)  float32
    """
    N = tokens_np.shape[0]
    latents = []

    for start in range(0, N, BATCH_SIZE):
        end     = min(start + BATCH_SIZE, N)
        t_batch = torch.from_numpy(tokens_np[start:end]).to(device)
        m_batch = torch.from_numpy(masks_np[start:end]).to(device)

        z = model.encode(t_batch, m_batch)          # (B, latent_dim)
        latents.append(z.cpu().numpy())

        if (start // BATCH_SIZE) % 5 == 0:
            print(f"  [{split_name}] encoded {end}/{N} frames ...", end="\r")

    print(f"  [{split_name}] encoded {N}/{N} frames       ")
    latents = np.concatenate(latents, axis=0).astype(np.float32)
    return latents


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── Load autoencoder ──────────────────────────────────────────────────────
    model = load_autoencoder(CHECKPOINT, STATS_PATH, device)

    # ── Load split definitions ────────────────────────────────────────────────
    splits = json.loads(SPLITS_JSON.read_text())

    # ── Output directory ──────────────────────────────────────────────────────
    LATENTS_DIR.mkdir(parents=True, exist_ok=True)

    all_meta    = []   # combined meta for every split
    split_sizes = {}

    for split_name in ("train", "val", "test"):
        run_list = splits[split_name]
        print(f"\n=== {split_name.upper()} ({len(run_list)} runs) ===")

        tokens_np, masks_np, meta = load_split_data(run_list)
        print(f"  Loaded tokens shape : {tokens_np.shape}")
        print(f"  Loaded masks  shape : {masks_np.shape}")

        latents = encode_split(model, tokens_np, masks_np, device, split_name)
        print(f"  Latents shape : {latents.shape}")
        print(f"  Latents mean  : {latents.mean():.4f}  std: {latents.std():.4f}")
        print(f"  Latents range : [{latents.min():.4f}, {latents.max():.4f}]")

        out_file = LATENTS_DIR / f"{split_name}.npy"
        np.save(str(out_file), latents)
        print(f"  Saved -> {out_file}")

        # Annotate meta with split and map (derived from run name)
        for entry in meta:
            run_name = entry.get("run", "")
            # Map is the first token of the run folder name (e.g. "Town03")
            map_name = run_name.split("_")[0] if run_name else "unknown"
            all_meta.append({
                "run":    run_name,
                "frame":  entry.get("frame", -1),
                "weather": entry.get("weather", ""),
                "map":    map_name,
                "split":  split_name,
            })

        split_sizes[split_name] = latents.shape[0]

    # ── Save combined meta ────────────────────────────────────────────────────
    meta_file = LATENTS_DIR / "meta.json"
    meta_file.write_text(json.dumps(all_meta, indent=2))
    print(f"\nSaved meta -> {meta_file}  ({len(all_meta)} entries)")

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n=== SUMMARY ===")
    for split_name, size in split_sizes.items():
        print(f"  {split_name:<6} : {size} frames  -> data/latents/{split_name}.npy")
    print(f"  meta   : {len(all_meta)} entries -> data/latents/meta.json")
    print("Done.")


if __name__ == "__main__":
    main()
