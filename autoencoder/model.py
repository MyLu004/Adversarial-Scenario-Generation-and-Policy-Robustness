"""
model.py  —  Scene Autoencoder
-------------------------------
Transformer-based autoencoder that compresses a tokenized driving scene
(70 tokens × 13 features) into a fixed latent vector z, then reconstructs it.

Architecture:
    Input (B, 70, 13)
        └─ input_proj  ──────────────────────── Linear(13 → d_model)
        └─ + slot_embed ─────────────────────── Embedding(70, d_model)
        └─ TransformerEncoder (n_enc_layers)
        └─ masked_mean_pool ─────────────────── (B, d_model)
        └─ to_latent ────────────────────────── Linear(d_model → latent_dim)
           z  (B, latent_dim)
        └─ from_latent ──────────────────────── Linear(latent_dim → d_model)
        └─ broadcast + decoder_slot_embed ────── (B, 70, d_model)
        └─ TransformerEncoder (n_dec_layers)
        └─ output_proj ──────────────────────── Linear(d_model → 13)
    Output (B, 70, 13)

Loss (computed only on valid / non-padded tokens):
    continuous fields  → MSE
    binary fields      → BCE with logits
    total = mse_weight * mse_loss + bce_weight * bce_loss
"""

import json
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tokenizer.schema import TOKEN_DIM, MAX_TOKENS, FIELD_NAMES

# ── Field index groups ────────────────────────────────────────
#   continuous: MSE loss, z-score normalised before input
#   binary:     BCE loss, kept as-is (0/1)
CONTINUOUS_FIELDS = [0, 1, 2, 3, 4, 5, 6, 12]   # x,y,cos,sin,speed,len,wid,light_state
BINARY_FIELDS     = [7, 8, 9, 10, 11]             # is_ego/veh/ped/light, occluded


# ─────────────────────────────────────────────────────────────
#  Masked loss
# ─────────────────────────────────────────────────────────────

def masked_scene_loss(
    recon:  torch.Tensor,   # (B, MAX_TOKENS, TOKEN_DIM)  raw output (pre-sigmoid for binary)
    target: torch.Tensor,   # (B, MAX_TOKENS, TOKEN_DIM)  normalised input
    mask:   torch.Tensor,   # (B, MAX_TOKENS)             True = valid token
    mse_weight:      float = 1.0,
    bce_weight:      float = 0.5,
    label_smoothing: float = 0.05,
) -> tuple[torch.Tensor, dict]:
    """
    Compute masked MSE + BCE loss over valid tokens only.
    Returns (total_loss, dict of component losses for logging).
    """
    # Expand mask: (B, MAX_TOKENS, 1) → broadcast over features
    m = mask.unsqueeze(-1).float()           # (B, 70, 1)
    n_valid = m.sum().clamp(min=1.0)

    # Continuous MSE
    cont_idx   = torch.tensor(CONTINUOUS_FIELDS, device=recon.device)
    recon_cont = recon[:, :, cont_idx]
    tgt_cont   = target[:, :, cont_idx]
    mse = ((recon_cont - tgt_cont) ** 2 * m).sum() / (n_valid * len(CONTINUOUS_FIELDS))

    # Binary BCE (recon treated as logits)
    bin_idx    = torch.tensor(BINARY_FIELDS, device=recon.device)
    recon_bin  = recon[:, :, bin_idx]
    tgt_bin    = target[:, :, bin_idx]
    if label_smoothing > 0.0:
        # Soft labels: 1→(1-ε/2), 0→ε/2  — prevents overconfident binary predictions
        tgt_bin = tgt_bin * (1.0 - label_smoothing) + label_smoothing / 2.0
    bce_all    = F.binary_cross_entropy_with_logits(recon_bin, tgt_bin, reduction="none")
    bce        = (bce_all * m).sum() / (n_valid * len(BINARY_FIELDS))

    total = mse_weight * mse + bce_weight * bce
    return total, {"loss": total.item(), "mse": mse.item(), "bce": bce.item()}


# ─────────────────────────────────────────────────────────────
#  SceneAutoencoder
# ─────────────────────────────────────────────────────────────

class SceneAutoencoder(nn.Module):
    """
    Scene token autoencoder.

    Args:
        stats_path   : path to data/stats.json (for input normalisation)
        d_model      : transformer hidden dimension         (default 64)
        n_heads      : attention heads (must divide d_model) (default 4)
        n_enc_layers : transformer encoder depth            (default 3)
        n_dec_layers : transformer decoder depth            (default 3)
        latent_dim   : bottleneck size                      (default 128)
        dropout      : dropout in transformer layers        (default 0.1)
    """

    def __init__(
        self,
        stats_path:   str | Path = "data/stats.json",
        d_model:      int   = 64,
        n_heads:      int   = 4,
        n_enc_layers: int   = 3,
        n_dec_layers: int   = 3,
        latent_dim:   int   = 128,
        dropout:      float = 0.1,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.d_model    = d_model

        # ── Normalisation buffers (loaded from stats.json) ────────
        # Only continuous fields are z-score normalised.
        stats = json.loads(Path(stats_path).read_text())
        norm_mean = torch.zeros(TOKEN_DIM)
        norm_std  = torch.ones(TOKEN_DIM)
        for idx in CONTINUOUS_FIELDS:
            field_name = FIELD_NAMES[idx]   # use canonical name, not dict key order
            norm_mean[idx] = stats[field_name]["mean"]
            norm_std[idx]  = max(stats[field_name]["std"], 1e-6)

        # Register as buffers → saved in state_dict, moved with .to(device)
        self.register_buffer("norm_mean", norm_mean)
        self.register_buffer("norm_std",  norm_std)

        # ── Encoder ───────────────────────────────────────────────
        self.input_proj  = nn.Linear(TOKEN_DIM, d_model)
        self.slot_embed  = nn.Embedding(MAX_TOKENS, d_model)

        enc_layer = nn.TransformerEncoderLayer(
            d_model, n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True,        # Pre-LN: more stable training
        )
        self.encoder  = nn.TransformerEncoder(enc_layer, n_enc_layers,
                                               enable_nested_tensor=False)
        self.to_latent = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, latent_dim),
        )

        # ── Decoder ───────────────────────────────────────────────
        self.from_latent      = nn.Linear(latent_dim, d_model)
        self.decoder_slot_embed = nn.Embedding(MAX_TOKENS, d_model)

        dec_layer = nn.TransformerEncoderLayer(
            d_model, n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.decoder     = nn.TransformerEncoder(dec_layer, n_dec_layers,
                                                  enable_nested_tensor=False)
        self.output_proj = nn.Linear(d_model, TOKEN_DIM)

        self._init_weights()

    # ── Weight initialisation ─────────────────────────────────
    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, std=0.02)

    # ── Normalisation helpers ─────────────────────────────────
    def normalise(self, tokens: torch.Tensor) -> torch.Tensor:
        """Z-score continuous fields; binary fields unchanged."""
        return (tokens - self.norm_mean) / self.norm_std

    def denormalise(self, tokens: torch.Tensor) -> torch.Tensor:
        return tokens * self.norm_std + self.norm_mean

    # ── Encode ────────────────────────────────────────────────
    def encode(self, tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        tokens : (B, MAX_TOKENS, TOKEN_DIM)
        mask   : (B, MAX_TOKENS)  True = valid
        returns: z (B, latent_dim)
        """
        x = self.normalise(tokens)
        x = self.input_proj(x)                                  # (B, 70, d_model)

        slots = torch.arange(MAX_TOKENS, device=x.device)
        x = x + self.slot_embed(slots)                          # add slot embeddings

        # PyTorch TransformerEncoder: src_key_padding_mask True = IGNORE
        pad_mask = ~mask                                         # (B, 70)
        # Guard: if all tokens masked, unmask slot 0 to prevent NaN in softmax
        all_masked = pad_mask.all(dim=-1)                        # (B,)
        if all_masked.any():
            pad_mask = pad_mask.clone()
            pad_mask[all_masked, 0] = False
        x = self.encoder(x, src_key_padding_mask=pad_mask)      # (B, 70, d_model)

        # Masked mean pool over valid tokens
        m   = mask.unsqueeze(-1).float()                         # (B, 70, 1)
        z   = (x * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0) # (B, d_model)
        return self.to_latent(z)                                 # (B, latent_dim)

    # ── Decode ────────────────────────────────────────────────
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """
        z      : (B, latent_dim)
        returns: (B, MAX_TOKENS, TOKEN_DIM)  raw (not denormalised)
        """
        B  = z.size(0)
        h  = self.from_latent(z).unsqueeze(1)                   # (B, 1, d_model)

        slots = torch.arange(MAX_TOKENS, device=z.device)
        sq = self.decoder_slot_embed(slots).unsqueeze(0).expand(B, -1, -1)
        x  = sq + h                                             # broadcast latent

        x = self.decoder(x)                                     # (B, 70, d_model)
        return self.output_proj(x)                              # (B, 70, TOKEN_DIM)

    # ── Forward ───────────────────────────────────────────────
    def forward(self, tokens: torch.Tensor, mask: torch.Tensor):
        """
        tokens : (B, MAX_TOKENS, TOKEN_DIM)
        mask   : (B, MAX_TOKENS)
        returns: (recon_raw, z)
            recon_raw : (B, MAX_TOKENS, TOKEN_DIM)  raw decoder output
            z         : (B, latent_dim)
        """
        z         = self.encode(tokens, mask)
        recon_raw = self.decode(z)
        return recon_raw, z

    def reconstruct(self, tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Convenience: returns fully reconstructed tokens in original space.
        Binary fields passed through sigmoid; continuous fields denormalised.
        Position fields (x_norm, y_norm) clamped to [-1, 1].
        """
        recon_raw, _ = self.forward(tokens, mask)
        recon = recon_raw.clone()

        # Denormalise continuous
        cont = torch.tensor(CONTINUOUS_FIELDS, device=recon.device)
        recon[:, :, cont] = self.denormalise(recon_raw)[:, :, cont]

        # Sigmoid for binary
        b_idx = torch.tensor(BINARY_FIELDS, device=recon.device)
        recon[:, :, b_idx] = torch.sigmoid(recon_raw[:, :, b_idx])

        # Clamp position fields to physical range
        from tokenizer.schema import X_NORM, Y_NORM, SPEED_NORM
        recon[:, :, X_NORM]    = recon[:, :, X_NORM].clamp(-1.0, 1.0)
        recon[:, :, Y_NORM]    = recon[:, :, Y_NORM].clamp(-1.0, 1.0)
        recon[:, :, SPEED_NORM] = recon[:, :, SPEED_NORM].clamp(min=0.0)

        return recon

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
