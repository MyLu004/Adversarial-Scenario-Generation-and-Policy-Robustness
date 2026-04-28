"""
diffusion/model.py
------------------
EDM Denoiser with MLP body and EDM preconditioning (Karras et al. 2022).

Architecture summary
--------------------
  Input  : z_noisy (B, latent_dim), sigma (B,)
  Body   : 5 hidden MLP layers (hidden_dim=256) with SiLU + skip connections
           Noise sigma embedded via sinusoidal Fourier features, projected to
           emb_dim=128, then injected as AdaGN-style scale-shift at each layer.
  Output : denoised z_0 (B, latent_dim)

EDM preconditioning (wraps raw network F):
  sigma_data = 0.5
  c_skip  = sigma_data^2 / (sigma^2 + sigma_data^2)
  c_out   = sigma * sigma_data / sqrt(sigma^2 + sigma_data^2)
  c_in    = 1 / sqrt(sigma^2 + sigma_data^2)
  c_noise = 0.25 * log(sigma)
  D(z,s)  = c_skip * z + c_out * F(c_in * z, c_noise)

Training loss (edm_loss):
  log(sigma) ~ N(P_mean=-1.2, P_std=1.2),  sigma clamped to [0.002, 80]
  z_noisy = z_clean + sigma * eps,  eps ~ N(0,I)
  weight  = (sigma^2 + sigma_data^2) / (sigma * sigma_data)^2
  loss    = mean(weight * ||D(z_noisy, sigma) - z_clean||^2)
"""

import sys
import math
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import torch
import torch.nn as nn
import torch.nn.functional as F


# ── Constants ─────────────────────────────────────────────────────────────────
SIGMA_DATA = 0.85         # matches actual latent z distribution std (~0.846)
P_MEAN     = -1.2         # EDM log-normal noise schedule mean
P_STD      =  1.2         # EDM log-normal noise schedule std
SIGMA_MIN  =  0.002
SIGMA_MAX  = 80.0


# ─────────────────────────────────────────────────────────────────────────────
#  Sinusoidal / Fourier noise embedding
# ─────────────────────────────────────────────────────────────────────────────

class FourierNoiseEmb(nn.Module):
    """
    Sinusoidal embedding of a scalar noise level c_noise = 0.25 * log(sigma).
    Projects to `emb_dim` via a small MLP.
    """

    def __init__(self, emb_dim: int = 128, n_freqs: int = 64):
        super().__init__()
        self.n_freqs = n_freqs
        # Fixed random frequencies (not learned), stored as buffer
        freqs = torch.randn(n_freqs) * 0.01  # small init; scaled below
        self.register_buffer("freqs", freqs)

        # Project 2*n_freqs sinusoidal features -> emb_dim
        self.proj = nn.Sequential(
            nn.Linear(2 * n_freqs, emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, emb_dim),
        )

    def forward(self, c_noise: torch.Tensor) -> torch.Tensor:
        """
        c_noise : (B,)  = 0.25 * log(sigma)
        returns  : (B, emb_dim)
        """
        # Standard sinusoidal embedding over log-scale
        x = c_noise.unsqueeze(-1)                               # (B, 1)
        angles = x * (self.freqs * 2 * math.pi).unsqueeze(0)   # (B, n_freqs)
        emb = torch.cat([angles.sin(), angles.cos()], dim=-1)   # (B, 2*n_freqs)
        return self.proj(emb)                                    # (B, emb_dim)


# ─────────────────────────────────────────────────────────────────────────────
#  AdaLN-style conditioning block
# ─────────────────────────────────────────────────────────────────────────────

class AdaScaleShift(nn.Module):
    """
    Produces per-sample scale and shift from a noise embedding,
    which are applied to a hidden activation:
        h_out = h * (1 + scale) + shift
    """

    def __init__(self, emb_dim: int, hidden_dim: int):
        super().__init__()
        self.linear = nn.Linear(emb_dim, 2 * hidden_dim)

    def forward(self, h: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        """
        h   : (B, hidden_dim)
        emb : (B, emb_dim)
        """
        gamma_beta = self.linear(emb)                   # (B, 2*hidden_dim)
        gamma, beta = gamma_beta.chunk(2, dim=-1)
        return h * (1.0 + gamma) + beta


# ─────────────────────────────────────────────────────────────────────────────
#  Raw MLP with skip connections (inner network F)
# ─────────────────────────────────────────────────────────────────────────────

class ResMLPBody(nn.Module):
    """
    5-layer MLP with:
      - SiLU activations
      - AdaScaleShift noise conditioning at every layer
      - Skip connections: layer1 output added back at layer5 input
                          layer2 output added back at layer4 input
      - Dropout for regularisation
    """

    def __init__(
        self,
        latent_dim: int   = 64,
        hidden_dim: int   = 256,
        emb_dim:    int   = 128,
        dropout:    float = 0.20,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim

        # Input projection
        self.input_proj = nn.Linear(latent_dim, hidden_dim)

        # 5 hidden layers
        self.layers = nn.ModuleList([
            nn.Linear(hidden_dim, hidden_dim) for _ in range(5)
        ])

        # Noise conditioning: one AdaScaleShift per layer
        self.ada_layers = nn.ModuleList([
            AdaScaleShift(emb_dim, hidden_dim) for _ in range(5)
        ])

        self.drop = nn.Dropout(dropout)

        # Output projection back to latent_dim
        self.output_proj = nn.Linear(hidden_dim, latent_dim)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        """
        x   : (B, latent_dim)   already scaled by c_in
        emb : (B, emb_dim)      noise embedding
        returns: (B, latent_dim)  raw denoised output
        """
        h = self.input_proj(x)          # (B, hidden_dim)

        # Layer 1
        h1 = self.drop(F.silu(self.ada_layers[0](self.layers[0](h),  emb)))
        # Layer 2
        h2 = self.drop(F.silu(self.ada_layers[1](self.layers[1](h1), emb)))
        # Layer 3
        h3 = self.drop(F.silu(self.ada_layers[2](self.layers[2](h2), emb)))
        # Layer 4 -- add skip from layer 2
        h4 = self.drop(F.silu(self.ada_layers[3](self.layers[3](h3 + h2), emb)))
        # Layer 5 -- add skip from layer 1
        h5 = self.drop(F.silu(self.ada_layers[4](self.layers[4](h4 + h1), emb)))

        return self.output_proj(h5)     # (B, latent_dim)


# ─────────────────────────────────────────────────────────────────────────────
#  EDMDenoiser  (preconditioning wrapper)
# ─────────────────────────────────────────────────────────────────────────────

class EDMDenoiser(nn.Module):
    """
    EDM-preconditioned denoiser for latent vectors z in R^{latent_dim}.

    D(z, sigma) = c_skip(sigma) * z  +  c_out(sigma) * F(c_in(sigma) * z, c_noise(sigma))

    where F is ResMLPBody.

    Args:
        latent_dim : dimension of the latent space (default 64)
        hidden_dim : MLP hidden width             (default 256)
        emb_dim    : noise embedding dimension    (default 128)
        sigma_data : assumed data std for preconditioning (default 0.5)
    """

    def __init__(
        self,
        latent_dim: int   = 64,
        hidden_dim: int   = 256,
        emb_dim:    int   = 128,
        sigma_data: float = SIGMA_DATA,
        dropout:    float = 0.20,
    ):
        super().__init__()
        self.latent_dim  = latent_dim
        self.sigma_data  = sigma_data

        self.noise_emb = FourierNoiseEmb(emb_dim=emb_dim)
        self.net       = ResMLPBody(latent_dim=latent_dim,
                                    hidden_dim=hidden_dim,
                                    emb_dim=emb_dim,
                                    dropout=dropout)

    # ── EDM preconditioning coefficients ─────────────────────────────────────

    def _c_skip(self, sigma: torch.Tensor) -> torch.Tensor:
        sd2 = self.sigma_data ** 2
        return sd2 / (sigma ** 2 + sd2)

    def _c_out(self, sigma: torch.Tensor) -> torch.Tensor:
        sd = self.sigma_data
        return sigma * sd / (sigma ** 2 + sd ** 2).sqrt()

    def _c_in(self, sigma: torch.Tensor) -> torch.Tensor:
        sd2 = self.sigma_data ** 2
        return 1.0 / (sigma ** 2 + sd2).sqrt()

    def _c_noise(self, sigma: torch.Tensor) -> torch.Tensor:
        return 0.25 * sigma.log()

    # ── Forward ──────────────────────────────────────────────────────────────

    def forward(self, z_noisy: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        """
        z_noisy : (B, latent_dim)
        sigma   : (B,)  noise level (positive)
        returns : (B, latent_dim)  denoised estimate of z_0
        """
        # Reshape sigma for broadcasting over latent_dim
        s = sigma.view(-1, 1)                   # (B, 1)

        c_skip  = self._c_skip(s)               # (B, 1)
        c_out   = self._c_out(s)                # (B, 1)
        c_in    = self._c_in(s)                 # (B, 1)
        c_noise = self._c_noise(sigma)          # (B,)

        emb    = self.noise_emb(c_noise)        # (B, emb_dim)
        F_out  = self.net(c_in * z_noisy, emb)  # (B, latent_dim)

        return c_skip * z_noisy + c_out * F_out  # (B, latent_dim)

    # ── Parameter count ───────────────────────────────────────────────────────

    def n_parameters(self) -> int:
        """Total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ─────────────────────────────────────────────────────────────────────────────
#  EDM training loss
# ─────────────────────────────────────────────────────────────────────────────

def edm_loss(model: EDMDenoiser, z_clean: torch.Tensor) -> torch.Tensor:
    """
    EDM training loss for one batch.

    Steps:
      1. Sample sigma from log-normal:  log(sigma) ~ N(P_mean, P_std^2)
         Clamp sigma to [SIGMA_MIN, SIGMA_MAX].
      2. Sample epsilon ~ N(0, I), form z_noisy = z_clean + sigma * eps.
      3. Predict D_out = model(z_noisy, sigma).
      4. Compute weighted MSE:
           lambda(sigma) = (sigma^2 + sigma_data^2) / (sigma * sigma_data)^2
           loss = mean(lambda * ||D_out - z_clean||^2)

    Args:
        model   : EDMDenoiser
        z_clean : (B, latent_dim)  clean latent vectors

    Returns:
        scalar loss tensor
    """
    B = z_clean.size(0)
    device = z_clean.device
    sd = model.sigma_data

    # Sample noise levels from log-normal
    log_sigma = torch.randn(B, device=device) * P_STD + P_MEAN
    sigma     = log_sigma.exp().clamp(SIGMA_MIN, SIGMA_MAX)  # (B,)

    # Add noise
    eps     = torch.randn_like(z_clean)
    z_noisy = z_clean + sigma.view(-1, 1) * eps              # (B, latent_dim)

    # Predict denoised
    D_out = model(z_noisy, sigma)                             # (B, latent_dim)

    # EDM weighting
    weight = (sigma ** 2 + sd ** 2) / (sigma * sd) ** 2      # (B,)
    weight = weight.view(-1, 1)                               # (B, 1)

    loss = (weight * (D_out - z_clean) ** 2).mean()
    return loss



if __name__ == "__main__":
    # Quick smoke test
    model = EDMDenoiser(latent_dim=64, hidden_dim=256, emb_dim=128)
    print(f"EDMDenoiser  parameters: {model.n_parameters():,}")

    z = torch.randn(4, 64)
    s = torch.tensor([0.1, 1.0, 5.0, 20.0])
    out = model(z, s)
    print(f"Forward output shape: {out.shape}")   # (4, 64)

    loss = edm_loss(model, z)
    print(f"EDM loss: {loss.item():.4f}")
