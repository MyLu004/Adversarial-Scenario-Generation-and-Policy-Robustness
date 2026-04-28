"""
torch_dataset.py
----------------
PyTorch Dataset that loads tokenized scenes from all collected run folders.
Requires: torch  (pip install torch)

Usage:
    from tokenizer.torch_dataset import SceneDataset
    ds = SceneDataset("data")
    tokens, mask = ds[0]        # (MAX_TOKENS, TOKEN_DIM), (MAX_TOKENS,)

    loader = torch.utils.data.DataLoader(ds, batch_size=32, shuffle=True)
    for tokens, masks in loader:
        # tokens: (B, MAX_TOKENS, TOKEN_DIM)
        # masks:  (B, MAX_TOKENS)
"""

import json
from pathlib import Path

import numpy as np

try:
    import torch
    from torch.utils.data import Dataset
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    # Stub so the file can be imported without crashing
    class Dataset:
        pass

import math

from .scene_tokenizer import SceneTokenizer
from .schema import (MAX_TOKENS, TOKEN_DIM,
                     X_NORM, Y_NORM, COS_YAW, SIN_YAW,
                     SPEED_NORM, LENGTH_NORM, WIDTH_NORM, LIGHT_STATE)


class SceneDataset(Dataset):
    """
    Loads every annotation frame from every valid run folder under data_root.
    Prefers pre-tokenized .npy files in data/tokenized/ when available (much faster).
    Frames where all tokens are masked (empty scene) are automatically filtered out.

    Args:
        data_root   : path to the data/ directory
        run_filter  : optional list of folder names to include
                      (e.g. ["Town03_ClearNoon_seed42"]).  None = all.
        max_frames  : cap on total frames loaded (useful for quick tests)
        augment     : if True, apply random rotation + Gaussian noise in __getitem__
                      (should be True only for training splits)
    """

    def __init__(
        self,
        data_root: str | Path,
        run_filter: list[str] | None = None,
        max_frames: int | None = None,
        augment: bool = False,
    ):
        self.augment = augment
        if not TORCH_AVAILABLE:
            raise ImportError(
                "PyTorch is required for SceneDataset.\n"
                "Install it with:  pip install torch"
            )

        self.data_root = Path(data_root)
        self.tokenizer = SceneTokenizer()
        self._frames: list[tuple[np.ndarray, np.ndarray]] = []
        self._meta:   list[dict] = []

        tokenized_root = self.data_root / "tokenized"

        run_dirs = sorted(
            d for d in self.data_root.iterdir()
            if d.is_dir()
            and (d / "annotations").exists()
            and (run_filter is None or d.name in run_filter)
        )

        print(f"SceneDataset: loading {len(run_dirs)} run(s) from {self.data_root}")
        skipped_empty = 0

        for run_dir in run_dirs:
            # Prefer pre-tokenized .npy files over re-tokenizing from JSON
            pre_tok = tokenized_root / run_dir.name
            if (pre_tok / "tokens.npy").exists() and (pre_tok / "masks.npy").exists():
                tokens = np.load(pre_tok / "tokens.npy")
                masks  = np.load(pre_tok / "masks.npy")
                meta_path = pre_tok / "meta.json"
                meta = json.loads(meta_path.read_text()) if meta_path.exists() else [{}] * len(tokens)
            else:
                try:
                    tokens, masks, meta = self.tokenizer.tokenize_run(run_dir)
                except FileNotFoundError as e:
                    print(f"  [SKIP] {run_dir.name}: {e}")
                    continue

            n_before = len(self._frames)
            for t, m, info in zip(tokens, masks, meta):
                if m.sum() == 0:
                    skipped_empty += 1
                    continue
                self._frames.append((t, m))
                self._meta.append(info)
                if max_frames and len(self._frames) >= max_frames:
                    break

            n_added = len(self._frames) - n_before
            print(f"  {run_dir.name:<50}  {n_added} frames")
            if max_frames and len(self._frames) >= max_frames:
                break

        if skipped_empty:
            print(f"  [filtered] {skipped_empty} empty-mask frames removed")
        print(f"SceneDataset: {len(self._frames)} total frames  "
              f"| shape per frame: ({MAX_TOKENS}, {TOKEN_DIM})\n")

    def __len__(self) -> int:
        return len(self._frames)

    def __getitem__(self, idx: int):
        tokens, mask = self._frames[idx]
        t = torch.from_numpy(tokens).clone()   # clone: must not mutate cached numpy array
        m = torch.from_numpy(mask)
        if self.augment:
            t = self._augment_scene(t, m)
        return t, m

    def _augment_scene(
        self,
        tokens: "torch.Tensor",   # (MAX_TOKENS, TOKEN_DIM)  float32, already cloned
        mask:   "torch.Tensor",   # (MAX_TOKENS,)             bool
    ) -> "torch.Tensor":
        """
        Apply random scene rotation + small per-field Gaussian noise to non-padded tokens.
        Rotation is around the ego vehicle (which sits at the origin by construction).
        Binary fields (7-11) are left unchanged.
        """
        valid = mask.nonzero(as_tuple=True)[0]   # indices of non-padded slots

        # ── Random rotation ──────────────────────────────────────────────────────
        theta = torch.empty(1).uniform_(0.0, 2.0 * math.pi).item()
        cos_t = math.cos(theta)
        sin_t = math.sin(theta)

        x = tokens[valid, X_NORM].clone()
        y = tokens[valid, Y_NORM].clone()
        tokens[valid, X_NORM] = x * cos_t - y * sin_t
        tokens[valid, Y_NORM] = x * sin_t + y * cos_t

        c = tokens[valid, COS_YAW].clone()
        s = tokens[valid, SIN_YAW].clone()
        tokens[valid, COS_YAW] = c * cos_t - s * sin_t
        tokens[valid, SIN_YAW] = c * sin_t + s * cos_t

        tokens[valid, X_NORM] = tokens[valid, X_NORM].clamp(-1.05, 1.05)
        tokens[valid, Y_NORM] = tokens[valid, Y_NORM].clamp(-1.05, 1.05)

        # ── Gaussian noise on continuous fields ──────────────────────────────────
        n = len(valid)
        for field_idx, sigma in (
            (X_NORM,      0.02),
            (Y_NORM,      0.02),
            (SPEED_NORM,  0.01),
            (LENGTH_NORM, 0.01),
            (WIDTH_NORM,  0.01),
            (LIGHT_STATE, 0.01),
        ):
            tokens[valid, field_idx] += sigma * torch.randn(n)

        tokens[valid, X_NORM] = tokens[valid, X_NORM].clamp(-1.05, 1.05)
        tokens[valid, Y_NORM] = tokens[valid, Y_NORM].clamp(-1.05, 1.05)

        return tokens

    def get_meta(self, idx: int) -> dict:
        """Return per-frame metadata (run name, ego position, weather)."""
        return self._meta[idx]

    def compute_stats(self) -> dict:
        """
        Compute mean/std over the full dataset for each token field.
        Returns a dict compatible with SceneTokenizer.stats().
        """
        all_tokens = np.stack([f[0] for f in self._frames], axis=0)
        all_masks  = np.stack([f[1] for f in self._frames], axis=0)
        return self.tokenizer.stats(all_tokens, all_masks)
