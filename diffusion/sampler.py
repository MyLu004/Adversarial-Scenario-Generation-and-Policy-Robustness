"""
diffusion/sampler.py
--------------------
EDM deterministic sampler -- Heun's 2nd-order method (Algorithm 2 from
Karras et al. 2022, "Elucidating the Design Space of Diffusion-Based
Generative Models").

The sigma schedule follows the polynomial noise schedule:
    sigma_i = (sigma_max^(1/rho) + i/(n_steps-1) * (sigma_min^(1/rho) - sigma_max^(1/rho)))^rho
with an extra sigma = 0 appended as the final step.

Usage
-----
    from diffusion.sampler import edm_sample
    z = edm_sample(model, n_samples=100, device='cpu')
    # z.shape -> (100, 64)
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import torch


def build_sigma_schedule(
    n_steps:   int   = 20,
    sigma_max: float = 80.0,
    sigma_min: float = 0.002,
    rho:       float = 7.0,
) -> torch.Tensor:
    """
    Build the EDM noise schedule of length n_steps+1 (last entry = 0).

    Returns
    -------
    sigmas : (n_steps+1,) tensor  descending, ends at 0
    """
    # Polynomial schedule: sigma_i = (A + i/(n-1) * (B - A))^rho
    # where A = sigma_max^(1/rho), B = sigma_min^(1/rho)
    A = sigma_max ** (1.0 / rho)
    B = sigma_min ** (1.0 / rho)

    steps  = torch.arange(n_steps, dtype=torch.float64)
    t      = steps / (n_steps - 1)               # [0, 1]
    sigmas = (A + t * (B - A)) ** rho            # (n_steps,)

    # Append a zero for the final clean step
    sigmas = torch.cat([sigmas, sigmas.new_zeros(1)])  # (n_steps+1,)
    return sigmas.float()


@torch.no_grad()
def edm_sample(
    model,
    n_samples:  int   = 1,
    latent_dim: int   = 64,
    n_steps:    int   = 20,
    sigma_max:  float = 80.0,
    sigma_min:  float = 0.002,
    rho:        float = 7.0,
    device:     str   = "cpu",
) -> torch.Tensor:
    """
    Generate samples with Heun's 2nd-order EDM sampler (Algorithm 2).

    Args:
        model      : EDMDenoiser (or any callable with signature model(z, sigma))
        n_samples  : number of samples to generate
        latent_dim : dimensionality of the latent space (default 64)
        n_steps    : number of denoising steps        (default 20)
        sigma_max  : starting noise level             (default 80.0)
        sigma_min  : ending noise level               (default 0.002)
        rho        : schedule exponent                (default 7.0)
        device     : torch device string              (default 'cpu')

    Returns
    -------
    z_denoised : (n_samples, latent_dim) float32 on CPU
    """
    dev    = torch.device(device)
    model  = model.to(dev)
    model.eval()

    # Build sigma schedule on the target device
    sigmas = build_sigma_schedule(n_steps, sigma_max, sigma_min, rho).to(dev)
    # sigmas shape: (n_steps+1,)  [sigma_max, ..., sigma_min, 0]

    # Initial sample: z ~ N(0, sigma_max^2 * I)
    z = torch.randn(n_samples, latent_dim, device=dev) * sigma_max

    # Heun's 2nd-order loop (Algorithm 2, Karras et al. 2022)
    for i in range(n_steps):
        sigma_cur  = sigmas[i]       # current sigma level
        sigma_next = sigmas[i + 1]   # next sigma level (lower)

        # Batch of sigmas for this step, shape (n_samples,)
        s_cur  = sigma_cur.expand(n_samples)
        s_next = sigma_next.expand(n_samples)

        # ── 1st-order Euler step ─────────────────────────────────────────────
        d_cur = model(z, s_cur)                    # denoised z estimate  (B, D)
        # Score function: (z - D) / sigma
        score_cur = (z - d_cur) / sigma_cur        # (B, D)

        # Euler step
        z_next_euler = z + (sigma_next - sigma_cur) * score_cur

        # ── 2nd-order Heun correction (skip on last step where sigma_next=0) ─
        if sigma_next > 0:
            d_next  = model(z_next_euler, s_next)  # denoised z at next level
            score_next = (z_next_euler - d_next) / sigma_next

            # Average the two score estimates
            score_avg = 0.5 * (score_cur + score_next)
            z = z + (sigma_next - sigma_cur) * score_avg
        else:
            # Last step: accept the Euler prediction directly
            z = z_next_euler

    return z.cpu()


if __name__ == "__main__":
    # Quick smoke test -- requires EDMDenoiser
    from diffusion.model import EDMDenoiser

    model  = EDMDenoiser(latent_dim=64)
    result = edm_sample(model, n_samples=4, n_steps=5, device="cpu")
    print(f"Sample output shape: {result.shape}")   # (4, 64)
    print(f"Sample range: [{result.min():.3f}, {result.max():.3f}]")
