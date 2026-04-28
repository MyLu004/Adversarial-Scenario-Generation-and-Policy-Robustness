"""
adversarial/guided_sampler.py
------------------------------
Classifier-guided EDM sampling that biases generated latents toward
high-failure scenarios by injecting gradients from the FailurePredictor.

At each denoising step:
    x_guided = x + guidance_scale * sigma * grad(failure_predictor(x), x)

Usage:
    .venv/Scripts/python.exe adversarial/guided_sampler.py \
        --n-samples 200 --guidance-scale 2.0 \
        --out data/latents/adversarial.npy
"""

import sys
import argparse
import numpy as np
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import torch
import torch.nn as nn

from diffusion.model   import EDMDenoiser
from diffusion.sampler import build_sigma_schedule
from adversarial.failure_predictor import FailurePredictor, load_failure_predictor
from scripts.inject_scenario import load_autoencoder

CKPT_DIR  = REPO_ROOT / "checkpoints"
CKPT_DIFF = CKPT_DIR / "diffusion_best.pt"
CKPT_PRED = CKPT_DIR / "failure_predictor_best.pt"
CKPT_AE   = CKPT_DIR / "autoencoder_best.pt"
OUT_DEFAULT = REPO_ROOT / "data" / "latents" / "adversarial.npy"


# ─────────────────────────────────────────────────────────────────────────────
#  Guided sampler
# ─────────────────────────────────────────────────────────────────────────────

def guided_edm_sample(
    denoiser:          nn.Module,
    failure_predictor: nn.Module,
    n_samples:         int   = 1,
    latent_dim:        int   = 64,
    guidance_scale:    float = 2.0,
    n_steps:           int   = 20,
    sigma_max:         float = 80.0,
    sigma_min:         float = 0.002,
    rho:               float = 7.0,
    device:            torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """
    Heun 2nd-order EDM sampler with classifier guidance from failure_predictor.

    The standard Heun loop (from diffusion/sampler.py edm_sample) is reproduced
    here with an additional guidance term at each step.

    Returns: (n_samples, latent_dim) float32 on CPU.
    """
    denoiser.to(device).eval()
    failure_predictor.to(device).eval()

    sigmas = build_sigma_schedule(n_steps, sigma_max, sigma_min, rho).to(device)
    z = torch.randn(n_samples, latent_dim, device=device) * sigma_max

    for i in range(n_steps):
        sigma_cur  = sigmas[i]
        sigma_next = sigmas[i + 1]
        s_cur      = sigma_cur.expand(n_samples)
        s_next     = sigma_next.expand(n_samples)

        # ── Guidance gradient at current z ──────────────────────────────────
        z_grad = z.detach().requires_grad_(True)
        pred   = failure_predictor(z_grad)    # (B,)
        grad   = torch.autograd.grad(pred.sum(), z_grad)[0]  # (B, D)
        z = z.detach() + guidance_scale * float(sigma_cur) * grad.detach()

        # ── Heun 1st-order step ──────────────────────────────────────────────
        with torch.no_grad():
            d_cur     = denoiser(z, s_cur)
            score_cur = (z - d_cur) / sigma_cur
            z_euler   = z + (sigma_next - sigma_cur) * score_cur

            # ── Heun 2nd-order correction ────────────────────────────────────
            if sigma_next > 0:
                d_next     = denoiser(z_euler, s_next)
                score_next = (z_euler - d_next) / sigma_next
                score_avg  = 0.5 * (score_cur + score_next)
                z = z + (sigma_next - sigma_cur) * score_avg
            else:
                z = z_euler

    return z.detach().cpu()


# ─────────────────────────────────────────────────────────────────────────────
#  High-level generation function
# ─────────────────────────────────────────────────────────────────────────────

def generate_adversarial_latents(
    n_samples:       int   = 200,
    guidance_scale:  float = 2.0,
    ae_ckpt:         str   = str(CKPT_AE),
    diff_ckpt:       str   = str(CKPT_DIFF),
    pred_ckpt:       str   = str(CKPT_PRED),
    out_path:        str   = str(OUT_DEFAULT),
    device:          str   = "cpu",
) -> np.ndarray:
    """
    Load all three checkpoints, run guided sampling, save and return latents.
    """
    dev = torch.device(device)

    # Load diffusion denoiser
    diff_ck  = torch.load(diff_ckpt, map_location=dev)
    cfg      = diff_ck.get("model_cfg", {})
    denoiser = EDMDenoiser(
        latent_dim=cfg.get("latent_dim", 64),
        hidden_dim=cfg.get("hidden_dim", 256),
        emb_dim=cfg.get("emb_dim",       128),
    )
    denoiser.load_state_dict(diff_ck["model_state_dict"])

    # Load failure predictor
    predictor = load_failure_predictor(pred_ckpt, dev)

    print(f"Generating {n_samples} adversarial latents "
          f"(guidance_scale={guidance_scale}) ...")
    z = guided_edm_sample(
        denoiser, predictor,
        n_samples=n_samples, guidance_scale=guidance_scale, device=dev,
    )
    z_np = z.numpy()

    # Report predicted failure scores
    with torch.no_grad():
        scores = predictor(torch.from_numpy(z_np).to(dev)).cpu().numpy()
    print(f"  Mean predicted failure score: {scores.mean():.4f}  "
          f"(max={scores.max():.4f}  min={scores.min():.4f})")

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, z_np)
    print(f"  Saved to {out_path}")
    return z_np


# ─────────────────────────────────────────────────────────────────────────────
#  CLI
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-samples",       type=int,   default=200)
    parser.add_argument("--guidance-scale",  type=float, default=2.0)
    parser.add_argument("--ae-ckpt",         default=str(CKPT_AE))
    parser.add_argument("--diff-ckpt",       default=str(CKPT_DIFF))
    parser.add_argument("--pred-ckpt",       default=str(CKPT_PRED))
    parser.add_argument("--out",             default=str(OUT_DEFAULT))
    parser.add_argument("--device",          default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    generate_adversarial_latents(
        n_samples=args.n_samples,
        guidance_scale=args.guidance_scale,
        ae_ckpt=args.ae_ckpt,
        diff_ckpt=args.diff_ckpt,
        pred_ckpt=args.pred_ckpt,
        out_path=args.out,
        device=args.device,
    )
