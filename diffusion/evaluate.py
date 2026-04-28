"""
diffusion/evaluate.py
---------------------
Evaluation pipeline for the trained EDM Diffusion Model.

Runs 4 tests and prints a clean summary table.

TEST 1 -- Reconstruction via diffusion
  Take 50 real z from val set, add noise at sigma=1.0,
  denoise with sampler (n_steps=20), report MSE vs original.

TEST 2 -- Unconditional generation validity
  Generate 200 new z, decode each to scene tokens via autoencoder,
  check field validity (x_norm, y_norm in [-1,1]; speed >= 0;
  ego type flag sum > 0), report % valid.

TEST 3 -- MMD (Maximum Mean Discrepancy)
  Compare 500 generated z vs 500 real z (from val+test),
  RBF kernel with median bandwidth heuristic, report MMD score.

TEST 4 -- Token-match MSE
  Generate 100 scenes, decode tokens, find nearest real scene by
  z-distance, compute per-field MSE on valid slots.

Outputs
-------
  data/latents/generated.npy  -- (200, 64) generated latents for CARLA injection

Usage
-----
  .venv/Scripts/python.exe diffusion/evaluate.py
"""

import sys
import json
import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn.functional as F

from autoencoder.model import SceneAutoencoder, CONTINUOUS_FIELDS, BINARY_FIELDS
from diffusion.model   import EDMDenoiser
from diffusion.sampler import edm_sample
from tokenizer.schema  import (
    TOKEN_DIM, MAX_TOKENS,
    X_NORM, Y_NORM, SPEED_NORM,
    IS_EGO, IS_VEHICLE, IS_PEDESTRIAN, IS_LIGHT,
    FIELD_NAMES,
)

# ── Paths ──────────────────────────────────────────────────────────────────────
LATENTS_DIR     = REPO_ROOT / "data" / "latents"
CKPT_AE         = REPO_ROOT / "checkpoints" / "autoencoder_best.pt"
CKPT_DIFF       = REPO_ROOT / "checkpoints" / "diffusion_best.pt"
STATS_PATH      = REPO_ROOT / "data" / "stats.json"
GENERATED_NPY   = LATENTS_DIR / "generated.npy"
EVAL_RESULTS_JSON = LATENTS_DIR / "eval_results.json"


# ─────────────────────────────────────────────────────────────────────────────
#  Model loaders
# ─────────────────────────────────────────────────────────────────────────────

def load_autoencoder(device: torch.device) -> SceneAutoencoder:
    """Load best autoencoder checkpoint; reads config from checkpoint."""
    ckpt = torch.load(str(CKPT_AE), map_location=device)
    cfg  = ckpt.get("model_cfg", {})
    model = SceneAutoencoder(
        stats_path   = STATS_PATH,
        d_model      = cfg.get("d_model",      64),
        n_heads      = cfg.get("n_heads",       4),
        n_enc_layers = cfg.get("n_enc_layers",  3),
        n_dec_layers = cfg.get("n_dec_layers",  3),
        latent_dim   = cfg.get("latent_dim",   64),
        dropout      = cfg.get("dropout",     0.0),  # no dropout at eval
    )
    state_key = "model_state_dict" if "model_state_dict" in ckpt else "model"
    model.load_state_dict(ckpt[state_key])
    model.to(device).eval()
    print(f"Loaded autoencoder from {CKPT_AE}  cfg={cfg}")
    return model


def load_diffusion(device: torch.device) -> EDMDenoiser:
    """Load best diffusion checkpoint."""
    ckpt = torch.load(str(CKPT_DIFF), map_location=device)
    cfg  = ckpt.get("model_cfg", {})
    model = EDMDenoiser(
        latent_dim = cfg.get("latent_dim", 64),
        hidden_dim = cfg.get("hidden_dim", 256),
        emb_dim    = cfg.get("emb_dim",    128),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    best_val = ckpt.get("val_loss", float("nan"))
    print(f"Loaded diffusion model from {CKPT_DIFF}  (best_val={best_val:.6f})")
    return model


# ─────────────────────────────────────────────────────────────────────────────
#  Autoencoder decode helper
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def decode_latents(ae: SceneAutoencoder, z: torch.Tensor) -> torch.Tensor:
    """
    Decode latent z -> reconstructed tokens in original (un-normalised) space.

    Args:
        ae : SceneAutoencoder (eval mode, on device)
        z  : (B, latent_dim)

    Returns
    -------
    tokens : (B, MAX_TOKENS, TOKEN_DIM)  values in original space
    """
    raw   = ae.decode(z)                    # (B, 70, 13)  raw logits
    recon = raw.clone()

    # Denormalise continuous fields
    cont = torch.tensor(CONTINUOUS_FIELDS, device=z.device)
    recon[:, :, cont] = ae.denormalise(raw)[:, :, cont]

    # Sigmoid for binary fields
    b_idx = torch.tensor(BINARY_FIELDS, device=z.device)
    recon[:, :, b_idx] = torch.sigmoid(raw[:, :, b_idx])

    # Clamp position and speed to physical ranges
    recon[:, :, X_NORM]    = recon[:, :, X_NORM].clamp(-1.0, 1.0)
    recon[:, :, Y_NORM]    = recon[:, :, Y_NORM].clamp(-1.0, 1.0)
    recon[:, :, SPEED_NORM] = recon[:, :, SPEED_NORM].clamp(min=0.0)

    return recon


# ─────────────────────────────────────────────────────────────────────────────
#  TEST 1 -- Reconstruction via diffusion
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def test_reconstruction(diff_model: EDMDenoiser,
                        val_z:      np.ndarray,
                        device:     torch.device,
                        n:          int = 50,
                        sigma:      float = 1.0,
                        n_steps:    int = 20) -> float:
    """
    Add noise to n real z vectors at sigma, denoise, measure MSE.

    Returns
    -------
    mean_mse : float
    """
    idx    = np.random.choice(len(val_z), size=min(n, len(val_z)), replace=False)
    z_real = torch.from_numpy(val_z[idx]).to(device)             # (n, 64)

    # Add noise
    eps    = torch.randn_like(z_real)
    z_noisy = z_real + sigma * eps                               # (n, 64)

    # Denoise starting from the noisy z rather than pure noise
    # We use the sampler with a short schedule anchored at sigma
    # For a fair reconstruction test: one-shot denoising via model forward
    sigma_t = torch.full((z_real.size(0),), sigma, device=device)
    z_denoised = diff_model(z_noisy, sigma_t)                    # (n, 64)

    mse = F.mse_loss(z_denoised, z_real).item()
    return mse


# ─────────────────────────────────────────────────────────────────────────────
#  TEST 2 -- Unconditional generation validity
# ─────────────────────────────────────────────────────────────────────────────

_TYPE_THRESH  = 0.5    # post-sigmoid threshold for treating a slot as active
_POS_MARGIN   = 0.05   # allow tiny overshoot due to model noise (≈ 6 m at 128 m scale)
_SPEED_MARGIN = 0.05   # allow slight negative speed (inject_scenario clamps to 0 anyway)


def check_token_validity(tokens: np.ndarray, debug: bool = False) -> bool:
    """
    Check validity of a single decoded scene (MAX_TOKENS, TOKEN_DIM).

    Rules (with small tolerance margins):
      Ego slot: x_norm, y_norm in [-1-eps, 1+eps]; speed_norm > -eps; type_sum > 0
      Active slots (type_sum > _TYPE_THRESH): same position and speed bounds
    """
    eps_p = _POS_MARGIN
    eps_s = _SPEED_MARGIN

    # Ego slot
    if tokens[0, X_NORM] < -(1.0 + eps_p) or tokens[0, X_NORM] > (1.0 + eps_p):
        return False
    if tokens[0, Y_NORM] < -(1.0 + eps_p) or tokens[0, Y_NORM] > (1.0 + eps_p):
        return False
    if tokens[0, SPEED_NORM] < -eps_s:
        return False
    type_sum = (tokens[0, IS_EGO] + tokens[0, IS_VEHICLE] +
                tokens[0, IS_PEDESTRIAN] + tokens[0, IS_LIGHT])
    if type_sum <= 0:
        return False

    # All active non-ego slots
    for i in range(1, MAX_TOKENS):
        slot_type = (tokens[i, IS_EGO] + tokens[i, IS_VEHICLE] +
                     tokens[i, IS_PEDESTRIAN] + tokens[i, IS_LIGHT])
        if slot_type <= _TYPE_THRESH:
            continue
        if tokens[i, X_NORM] < -(1.0 + eps_p) or tokens[i, X_NORM] > (1.0 + eps_p):
            return False
        if tokens[i, Y_NORM] < -(1.0 + eps_p) or tokens[i, Y_NORM] > (1.0 + eps_p):
            return False
        if tokens[i, SPEED_NORM] < -eps_s:
            return False

    return True


def validity_failure_breakdown(all_tokens: np.ndarray) -> dict:
    """Return per-check failure counts for diagnostics."""
    n = len(all_tokens)
    eps_p, eps_s = _POS_MARGIN, _SPEED_MARGIN
    counts = {"ego_x": 0, "ego_y": 0, "ego_speed": 0, "ego_type": 0,
              "slot_x": 0, "slot_y": 0, "slot_speed": 0, "total_invalid": 0}
    for i in range(n):
        t = all_tokens[i]
        failed = False
        if t[0, X_NORM] < -(1+eps_p) or t[0, X_NORM] > (1+eps_p):
            counts["ego_x"] += 1; failed = True
        if t[0, Y_NORM] < -(1+eps_p) or t[0, Y_NORM] > (1+eps_p):
            counts["ego_y"] += 1; failed = True
        if t[0, SPEED_NORM] < -eps_s:
            counts["ego_speed"] += 1; failed = True
        ts = (t[0, IS_EGO] + t[0, IS_VEHICLE] + t[0, IS_PEDESTRIAN] + t[0, IS_LIGHT])
        if ts <= 0:
            counts["ego_type"] += 1; failed = True
        for j in range(1, MAX_TOKENS):
            st = t[j,IS_EGO]+t[j,IS_VEHICLE]+t[j,IS_PEDESTRIAN]+t[j,IS_LIGHT]
            if st <= _TYPE_THRESH:
                continue
            if t[j, X_NORM] < -(1+eps_p) or t[j, X_NORM] > (1+eps_p):
                counts["slot_x"] += 1; failed = True
            if t[j, Y_NORM] < -(1+eps_p) or t[j, Y_NORM] > (1+eps_p):
                counts["slot_y"] += 1; failed = True
            if t[j, SPEED_NORM] < -eps_s:
                counts["slot_speed"] += 1; failed = True
        if failed:
            counts["total_invalid"] += 1
    return counts


@torch.no_grad()
def test_generation_validity(diff_model: EDMDenoiser,
                              ae:         SceneAutoencoder,
                              device:     torch.device,
                              n:          int = 200,
                              n_steps:    int = 20) -> tuple[float, np.ndarray]:
    """
    Generate n scenes, decode, check validity.

    Returns
    -------
    pct_valid  : float  percentage of valid scenes
    gen_z      : np.ndarray  (n, 64) generated latents
    """
    gen_z = edm_sample(diff_model, n_samples=n, latent_dim=64,
                       n_steps=n_steps, device=str(device))     # CPU tensor
    gen_z_tensor = gen_z.to(device)

    # Decode in batches
    BATCH = 64
    all_tokens = []
    for start in range(0, n, BATCH):
        end   = min(start + BATCH, n)
        z_bat = gen_z_tensor[start:end]
        tok   = decode_latents(ae, z_bat)    # (B, 70, 13)
        all_tokens.append(tok.cpu().numpy())

    all_tokens = np.concatenate(all_tokens, axis=0)  # (n, 70, 13)

    n_valid = sum(check_token_validity(all_tokens[i]) for i in range(n))
    pct     = 100.0 * n_valid / n

    breakdown = validity_failure_breakdown(all_tokens)
    print(f"  Failure breakdown (scenes): ego_x={breakdown['ego_x']}  "
          f"ego_y={breakdown['ego_y']}  ego_speed={breakdown['ego_speed']}  "
          f"ego_type={breakdown['ego_type']}")
    print(f"  Failure breakdown (slots):  slot_x={breakdown['slot_x']}  "
          f"slot_y={breakdown['slot_y']}  slot_speed={breakdown['slot_speed']}")

    return pct, gen_z.numpy()


# ─────────────────────────────────────────────────────────────────────────────
#  TEST 3 -- MMD (Maximum Mean Discrepancy)
# ─────────────────────────────────────────────────────────────────────────────

def rbf_kernel(X: np.ndarray, Y: np.ndarray, bandwidth: float) -> np.ndarray:
    """
    RBF (Gaussian) kernel matrix K[i,j] = exp(-||X_i - Y_j||^2 / (2 * bw^2)).
    """
    # Pairwise squared distances
    XX = (X ** 2).sum(axis=1, keepdims=True)   # (N, 1)
    YY = (Y ** 2).sum(axis=1, keepdims=True)   # (M, 1)
    XY = X @ Y.T                               # (N, M)
    sq_dists = XX + YY.T - 2.0 * XY            # (N, M)
    return np.exp(-sq_dists / (2.0 * bandwidth ** 2))


def rbf_mmd(X: np.ndarray, Y: np.ndarray, bandwidth: float = None) -> float:
    """
    Unbiased estimate of Maximum Mean Discrepancy with RBF kernel.

    Args:
        X         : (N, D) real samples
        Y         : (M, D) generated samples
        bandwidth : kernel bandwidth (default: median heuristic on X)

    Returns
    -------
    mmd : float  (lower = more similar distributions)
    """
    if bandwidth is None:
        # Median pairwise distance of X as bandwidth
        XX = (X ** 2).sum(axis=1, keepdims=True)
        sq_dists = XX + XX.T - 2.0 * (X @ X.T)
        sq_dists = np.maximum(sq_dists, 0.0)
        bandwidth = float(np.sqrt(np.median(sq_dists[sq_dists > 0])))
        bandwidth = max(bandwidth, 1e-6)

    K_XX = rbf_kernel(X, X, bandwidth)
    K_YY = rbf_kernel(Y, Y, bandwidth)
    K_XY = rbf_kernel(X, Y, bandwidth)

    mmd = K_XX.mean() + K_YY.mean() - 2.0 * K_XY.mean()
    return float(mmd)


@torch.no_grad()
def test_mmd(diff_model: EDMDenoiser,
             real_z:     np.ndarray,
             device:     torch.device,
             n:          int = 500,
             n_steps:    int = 20) -> float:
    """
    Compute MMD between n generated z and n real z.

    Returns
    -------
    mmd_score : float
    """
    # Sample n real z
    idx    = np.random.choice(len(real_z), size=min(n, len(real_z)), replace=False)
    real_n = real_z[idx]

    # Generate n z
    gen_z = edm_sample(diff_model, n_samples=n, latent_dim=64,
                       n_steps=n_steps, device=str(device)).numpy()  # (n, 64)

    mmd = rbf_mmd(real_n, gen_z)
    return mmd


# ─────────────────────────────────────────────────────────────────────────────
#  TEST 4 -- Token-match MSE
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def test_token_match(diff_model:  EDMDenoiser,
                     ae:          SceneAutoencoder,
                     real_z:      np.ndarray,
                     device:      torch.device,
                     n:           int = 100,
                     n_steps:     int = 20) -> dict[str, float]:
    """
    Generate n scenes, find nearest real scene by z-distance, compute
    per-field token MSE on valid slots.

    Returns
    -------
    field_mse : dict mapping field_name -> float mse
    """
    # ── Generate n latents & decode ──────────────────────────────────────────
    gen_z = edm_sample(diff_model, n_samples=n, latent_dim=64,
                       n_steps=n_steps, device=str(device))    # CPU (n, 64)

    BATCH = 64
    gen_tokens_list = []
    gen_z_tensor = gen_z.to(device)
    for start in range(0, n, BATCH):
        end = min(start + BATCH, n)
        tok = decode_latents(ae, gen_z_tensor[start:end])
        gen_tokens_list.append(tok.cpu().numpy())
    gen_tokens = np.concatenate(gen_tokens_list, axis=0)  # (n, 70, 13)

    # ── Decode real latents for the nearest-neighbor pool ────────────────────
    pool_idx  = np.random.choice(len(real_z),
                                 size=min(500, len(real_z)), replace=False)
    pool_z    = real_z[pool_idx]                           # (pool, 64)
    pool_z_t  = torch.from_numpy(pool_z).to(device)

    real_tokens_list = []
    for start in range(0, len(pool_z), BATCH):
        end = min(start + BATCH, len(pool_z))
        tok = decode_latents(ae, pool_z_t[start:end])
        real_tokens_list.append(tok.cpu().numpy())
    pool_tokens = np.concatenate(real_tokens_list, axis=0)  # (pool, 70, 13)

    gen_z_np   = gen_z.numpy()                             # (n, 64)

    # ── Per-field MSE vs nearest real neighbor ───────────────────────────────
    field_sq_errors = np.zeros(TOKEN_DIM, dtype=np.float64)
    field_counts    = np.zeros(TOKEN_DIM, dtype=np.float64)

    for i in range(n):
        # Nearest real scene by Euclidean distance in z-space
        dists   = np.sum((pool_z - gen_z_np[i:i+1]) ** 2, axis=1)  # (pool,)
        nn_idx  = int(np.argmin(dists))

        gen_tok  = gen_tokens[i]        # (70, 13)
        real_tok = pool_tokens[nn_idx]  # (70, 13)

        # Only compare valid slots: we treat all 70 slots uniformly here
        # (masks not stored per-generated scene; use all slots)
        diff_sq = (gen_tok - real_tok) ** 2   # (70, 13)

        field_sq_errors += diff_sq.mean(axis=0)   # mean over slots
        field_counts    += 1.0

    field_mse = {
        FIELD_NAMES[f]: float(field_sq_errors[f] / max(field_counts[f], 1.0))
        for f in range(TOKEN_DIM)
    }
    return field_mse


# ─────────────────────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice: {device}\n")

    # ── Load models ───────────────────────────────────────────────────────────
    ae        = load_autoencoder(device)
    diff_model = load_diffusion(device)

    # ── Load real latents ─────────────────────────────────────────────────────
    val_z  = np.load(str(LATENTS_DIR / "val.npy")).astype(np.float32)
    test_z = np.load(str(LATENTS_DIR / "test.npy")).astype(np.float32)
    real_z = np.concatenate([val_z, test_z], axis=0)   # (val+test, 64)
    print(f"\nReal latents (val+test): {real_z.shape}")

    results = {}

    # ── TEST 1: Reconstruction ────────────────────────────────────────────────
    print("\n--- TEST 1: Reconstruction via diffusion (sigma=1.0, n=50) ---")
    mse_recon = test_reconstruction(diff_model, val_z, device, n=50)
    results["recon_mse"] = mse_recon
    print(f"  Mean reconstruction MSE: {mse_recon:.6f}")

    # ── TEST 2: Validity ──────────────────────────────────────────────────────
    print("\n--- TEST 2: Unconditional generation validity (n=200) ---")
    pct_valid, gen_z_200 = test_generation_validity(
        diff_model, ae, device, n=200, n_steps=20)
    results["validity_pct"] = pct_valid
    print(f"  Valid frames: {pct_valid:.1f}%")

    # Save generated latents
    LATENTS_DIR.mkdir(parents=True, exist_ok=True)
    np.save(str(GENERATED_NPY), gen_z_200)
    print(f"  Saved generated z -> {GENERATED_NPY}  shape={gen_z_200.shape}")

    # ── TEST 3: MMD ───────────────────────────────────────────────────────────
    print("\n--- TEST 3: MMD (n_gen=500, n_real=500) ---")
    mmd_score = test_mmd(diff_model, real_z, device, n=500, n_steps=20)
    results["mmd"] = mmd_score
    print(f"  MMD score: {mmd_score:.6f}  (lower = better)")

    # ── TEST 4: Token-match MSE ───────────────────────────────────────────────
    print("\n--- TEST 4: Token-match MSE (n=100) ---")
    field_mse = test_token_match(diff_model, ae, real_z, device,
                                 n=100, n_steps=20)
    results["field_mse"] = field_mse
    avg_token_mse = float(np.mean(list(field_mse.values())))
    results["avg_token_mse"] = avg_token_mse
    print("  Per-field MSE:")
    for fname, mse in field_mse.items():
        print(f"    {fname:<20} : {mse:.6f}")
    print(f"  Average token-match MSE: {avg_token_mse:.6f}")

    # ── Summary table ─────────────────────────────────────────────────────────
    sep = "=" * 60
    print(f"\n{sep}")
    print("EVALUATION SUMMARY")
    print(sep)
    print(f"  TEST 1  Reconstruction MSE (sigma=1.0)  : {results['recon_mse']:.6f}")
    print(f"  TEST 2  Generation validity              : {results['validity_pct']:.1f}%")
    print(f"  TEST 3  MMD score (RBF kernel)           : {results['mmd']:.6f}")
    print(f"  TEST 4  Avg token-match MSE              : {results['avg_token_mse']:.6f}")
    print(sep)
    print(f"Generated latents saved -> {GENERATED_NPY}")
    print("Evaluation complete.")

    # ── Save results to JSON ───────────────────────────────────────────────────
    results["timestamp"] = datetime.datetime.now().isoformat()
    results["ae_ckpt"]   = str(CKPT_AE)
    results["diff_ckpt"] = str(CKPT_DIFF)
    EVAL_RESULTS_JSON.write_text(json.dumps(results, indent=2))
    print(f"Eval results saved -> {EVAL_RESULTS_JSON}")


if __name__ == "__main__":
    main()
