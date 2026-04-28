"""
visualize_generated.py  —  Inspect & visualize generated scenes
----------------------------------------------------------------
Decodes generated latent vectors through the autoencoder and renders
Bird's-Eye-View plots of the reconstructed driving scenes.

Outputs
    figures/generated_grid.png      grid of N scenes
    figures/generated_stats.png     per-field histogram comparison
                                    (generated vs real)

Usage
    python scripts/visualize_generated.py
    python scripts/visualize_generated.py --n-scenes 16 --cols 4
    python scripts/visualize_generated.py --scene-idx 0 5 12 --single
"""

import sys
import argparse
import math
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")           # headless – works without a display
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrow
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from autoencoder.model import SceneAutoencoder
from tokenizer import schema

# ── colour palette ────────────────────────────────────────────
C_EGO   = "#FF4444"   # red
C_VEH   = "#4488FF"   # blue
C_PED   = "#FFCC00"   # yellow
C_LIGHT_RED    = "#FF2222"
C_LIGHT_GREEN  = "#22FF44"
C_LIGHT_YELLOW = "#FFDD00"
C_LIGHT_OFF    = "#888888"
C_BG    = "#1A1A2E"
C_GRID  = "#2A2A4E"


# ─────────────────────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────────────────────

def load_autoencoder(ckpt_path: Path, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    cfg  = ckpt["model_cfg"]
    sd   = ckpt["model"]

    # Infer layer counts from state_dict keys
    enc_layers = max(int(k.split(".")[2]) for k in sd if k.startswith("encoder.layers.")) + 1
    dec_layers = max(int(k.split(".")[2]) for k in sd if k.startswith("decoder.layers.")) + 1

    stats_path = Path("data/stats.json")
    model = SceneAutoencoder(
        stats_path   = stats_path,
        d_model      = cfg["d_model"],
        latent_dim   = cfg["latent_dim"],
        n_enc_layers = enc_layers,
        n_dec_layers = dec_layers,
    ).to(device)
    model.load_state_dict(sd)
    model.eval()
    print(f"  n_enc_layers={enc_layers}  n_dec_layers={dec_layers}")
    return model


def decode_latents(model, z: np.ndarray, device) -> np.ndarray:
    """
    z : (N, latent_dim) numpy
    returns decoded tokens (N, MAX_TOKENS, TOKEN_DIM) numpy, original space
    """
    z_t = torch.tensor(z, dtype=torch.float32, device=device)
    with torch.no_grad():
        recon_raw = model.decode(z_t)               # (N, 70, 13)
        recon = recon_raw.clone()

        # Denormalise continuous fields
        cont = torch.tensor([0,1,2,3,4,5,6,12], device=device)
        recon[:, :, cont] = model.denormalise(recon_raw)[:, :, cont]

        # Sigmoid for binary fields
        b_idx = torch.tensor([7,8,9,10,11], device=device)
        recon[:, :, b_idx] = torch.sigmoid(recon_raw[:, :, b_idx])

    return recon.cpu().numpy()


def classify_token(tok):
    """Return agent type string from token vector."""
    is_ego  = tok[schema.IS_EGO]   > 0.5
    is_veh  = tok[schema.IS_VEHICLE] > 0.5
    is_ped  = tok[schema.IS_PEDESTRIAN] > 0.5
    is_lit  = tok[schema.IS_LIGHT] > 0.5
    if is_ego:
        return "ego"
    elif is_veh:
        return "vehicle"
    elif is_ped:
        return "pedestrian"
    elif is_lit:
        return "light"
    return "unknown"


def light_color(tok):
    state = tok[schema.LIGHT_STATE]
    if state < -0.5:
        return C_LIGHT_RED
    elif state > 0.5:
        return C_LIGHT_GREEN
    else:
        return C_LIGHT_YELLOW


# ─────────────────────────────────────────────────────────────
#  Draw a single BEV scene
# ─────────────────────────────────────────────────────────────

def draw_scene(ax, tokens: np.ndarray, title: str = "", threshold: float = 0.5):
    """
    tokens : (MAX_TOKENS, TOKEN_DIM) in original space
    mask is inferred by checking is_ego|is_vehicle|is_pedestrian|is_light > threshold
    """
    ax.set_facecolor(C_BG)
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-1.05, 1.05)

    # Grid lines
    for v in [-0.5, 0.0, 0.5]:
        ax.axhline(v, color=C_GRID, lw=0.5, zorder=0)
        ax.axvline(v, color=C_GRID, lw=0.5, zorder=0)

    # Outer boundary ring
    circle = plt.Circle((0, 0), 1.0, color=C_GRID, fill=False, lw=0.8)
    ax.add_patch(circle)

    # Range labels (in metres)
    for r, label in [(0.5, "64m"), (1.0, "128m")]:
        ax.text(r * 0.707 + 0.02, r * 0.707 + 0.02, label,
                color=C_GRID, fontsize=5, zorder=1)

    counts = {"ego": 0, "vehicle": 0, "pedestrian": 0, "light": 0}

    for slot, tok in enumerate(tokens):
        # Infer validity: at least one type flag > threshold
        valid = (tok[schema.IS_EGO]        > threshold or
                 tok[schema.IS_VEHICLE]     > threshold or
                 tok[schema.IS_PEDESTRIAN]  > threshold or
                 tok[schema.IS_LIGHT]       > threshold)
        if not valid:
            continue

        atype  = classify_token(tok)
        x      = tok[schema.X_NORM]
        y      = tok[schema.Y_NORM]
        cos_y  = tok[schema.COS_YAW]
        sin_y  = tok[schema.SIN_YAW]
        speed  = tok[schema.SPEED_NORM]
        occ    = tok[schema.OCCLUDED] > 0.5

        counts[atype] = counts.get(atype, 0) + 1

        if atype == "ego":
            col = C_EGO
            marker = "*"
            ms = 120
        elif atype == "vehicle":
            col = C_EGO if occ else C_VEH
            # slightly transparent if occluded
            alpha = 0.45 if occ else 0.9
            marker = "s"
            ms = 40
        elif atype == "pedestrian":
            col = C_PED
            alpha = 0.45 if occ else 0.85
            marker = "o"
            ms = 20
        else:   # light
            col = light_color(tok)
            alpha = 0.9
            marker = "^"
            ms = 30

        alpha = 0.9 if atype == "ego" else (0.45 if occ else 0.85)

        ax.scatter(x, y, c=col, s=ms, marker=marker,
                   alpha=alpha, edgecolors="white",
                   linewidths=0.3 if atype != "ego" else 0.5,
                   zorder=3)

        # Heading arrow (vehicles + ego)
        if atype in ("ego", "vehicle"):
            arrow_len = 0.04 + speed * 0.06
            dx = cos_y * arrow_len
            dy = sin_y * arrow_len
            ax.annotate("", xy=(x + dx, y + dy), xytext=(x, y),
                        arrowprops=dict(arrowstyle="->",
                                        color="white", lw=0.7,
                                        mutation_scale=6),
                        zorder=4)

    # Title with counts
    n_veh = counts.get("vehicle", 0)
    n_ped = counts.get("pedestrian", 0)
    n_lit = counts.get("light", 0)
    info  = f"V={n_veh} P={n_ped} L={n_lit}"
    full_title = f"{title}\n{info}" if title else info
    ax.set_title(full_title, color="white", fontsize=7, pad=2)
    ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor(C_GRID)


# ─────────────────────────────────────────────────────────────
#  Figure 1: grid of scenes
# ─────────────────────────────────────────────────────────────

def make_grid_figure(tokens_all: np.ndarray, n_scenes: int, n_cols: int,
                     title: str, out_path: Path):
    n_scenes = min(n_scenes, len(tokens_all))
    n_rows   = math.ceil(n_scenes / n_cols)

    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(n_cols * 2.8, n_rows * 2.8))
    fig.patch.set_facecolor(C_BG)
    axes = np.array(axes).flatten()

    for i in range(n_scenes):
        draw_scene(axes[i], tokens_all[i], title=f"Scene {i}")

    # Hide empty subplots
    for j in range(n_scenes, len(axes)):
        axes[j].set_visible(False)

    # Legend
    legend_items = [
        mpatches.Patch(color=C_EGO,         label="Ego"),
        mpatches.Patch(color=C_VEH,         label="Vehicle"),
        mpatches.Patch(color=C_PED,         label="Pedestrian"),
        mpatches.Patch(color=C_LIGHT_RED,   label="Light (red)"),
        mpatches.Patch(color=C_LIGHT_GREEN, label="Light (green)"),
        mpatches.Patch(color=C_LIGHT_YELLOW,label="Light (yellow/off)"),
    ]
    fig.legend(handles=legend_items, loc="lower center",
               ncol=6, fontsize=7, facecolor=C_BG, labelcolor="white",
               framealpha=0.5, bbox_to_anchor=(0.5, 0.0))

    fig.suptitle(title, color="white", fontsize=11, y=1.01)
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig(out_path, dpi=150, bbox_inches="tight",
                facecolor=C_BG)
    plt.close(fig)
    print(f"  Saved -> {out_path}")


# ─────────────────────────────────────────────────────────────
#  Figure 2: field histograms (generated vs real)
# ─────────────────────────────────────────────────────────────

def make_stats_figure(tokens_gen: np.ndarray, tokens_real: np.ndarray,
                      out_path: Path):
    """
    tokens_gen  : (N_gen,  MAX_TOKENS, TOKEN_DIM) — decoded generated
    tokens_real : (N_real, MAX_TOKENS, TOKEN_DIM) — decoded real val/test
    Only valid tokens are compared (inferred by type flag).
    """

    def valid_mask(tokens_array):
        # shape (N, 70, TOKEN_DIM) → valid bool (N, 70)
        return ((tokens_array[:, :, schema.IS_EGO]         > 0.5) |
                (tokens_array[:, :, schema.IS_VEHICLE]      > 0.5) |
                (tokens_array[:, :, schema.IS_PEDESTRIAN]   > 0.5) |
                (tokens_array[:, :, schema.IS_LIGHT]        > 0.5))

    mask_g = valid_mask(tokens_gen)
    mask_r = valid_mask(tokens_real)

    flat_gen  = tokens_gen[mask_g]    # (M_gen,  TOKEN_DIM)
    flat_real = tokens_real[mask_r]   # (M_real, TOKEN_DIM)

    fields_to_plot = [
        (schema.X_NORM,        "x_norm",       (-1.1, 1.1)),
        (schema.Y_NORM,        "y_norm",        (-1.1, 1.1)),
        (schema.SPEED_NORM,    "speed_norm",    (-0.05, 1.05)),
        (schema.COS_YAW,       "cos_yaw",       (-1.1, 1.1)),
        (schema.SIN_YAW,       "sin_yaw",       (-1.1, 1.1)),
        (schema.LENGTH_NORM,   "length_norm",   (-0.05, 1.05)),
        (schema.WIDTH_NORM,    "width_norm",    (-0.05, 1.05)),
        (schema.IS_VEHICLE,    "is_vehicle",    (-0.1, 1.1)),
        (schema.IS_PEDESTRIAN, "is_pedestrian", (-0.1, 1.1)),
        (schema.IS_LIGHT,      "is_light",      (-0.1, 1.1)),
        (schema.OCCLUDED,      "occluded",      (-0.1, 1.1)),
        (schema.LIGHT_STATE,   "light_state",   (-1.1, 1.1)),
    ]

    n_cols = 4
    n_rows = math.ceil(len(fields_to_plot) / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(n_cols * 3.5, n_rows * 2.5))
    fig.patch.set_facecolor(C_BG)
    axes = np.array(axes).flatten()

    for i, (idx, name, xlim) in enumerate(fields_to_plot):
        ax = axes[i]
        ax.set_facecolor(C_BG)
        bins = np.linspace(xlim[0], xlim[1], 35)
        ax.hist(flat_real[:, idx], bins=bins, density=True,
                alpha=0.55, color=C_VEH,  label="real",  histtype="stepfilled")
        ax.hist(flat_gen[:, idx],  bins=bins, density=True,
                alpha=0.55, color=C_EGO, label="gen",   histtype="stepfilled")
        ax.set_title(name, color="white", fontsize=8)
        ax.tick_params(colors="white", labelsize=6)
        for spine in ax.spines.values():
            spine.set_edgecolor(C_GRID)

    # Legend in last empty cell if any, else add to figure
    for j in range(len(fields_to_plot), len(axes)):
        axes[j].set_visible(False)

    fig.legend(["real (val+test)", "generated"],
               loc="lower right", fontsize=8,
               facecolor=C_BG, labelcolor="white", framealpha=0.5)

    fig.suptitle("Field distributions: generated vs real (valid tokens)",
                 color="white", fontsize=11, y=1.01)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=C_BG)
    plt.close(fig)
    print(f"  Saved -> {out_path}")


# ─────────────────────────────────────────────────────────────
#  Figure 3: latent space PCA scatter
# ─────────────────────────────────────────────────────────────

def make_pca_figure(z_gen: np.ndarray, z_real: np.ndarray, out_path: Path):
    from sklearn.decomposition import PCA
    all_z  = np.concatenate([z_real, z_gen], axis=0)
    pca    = PCA(n_components=2)
    all_2d = pca.fit_transform(all_z)
    n_real = len(z_real)

    fig, ax = plt.subplots(figsize=(6, 5))
    fig.patch.set_facecolor(C_BG)
    ax.set_facecolor(C_BG)

    ax.scatter(all_2d[:n_real, 0], all_2d[:n_real, 1],
               c=C_VEH, s=8, alpha=0.4, label=f"real ({n_real})")
    ax.scatter(all_2d[n_real:, 0], all_2d[n_real:, 1],
               c=C_EGO, s=8, alpha=0.6, label=f"generated ({len(z_gen)})")

    var = pca.explained_variance_ratio_
    ax.set_xlabel(f"PC1  ({var[0]*100:.1f}%)", color="white")
    ax.set_ylabel(f"PC2  ({var[1]*100:.1f}%)", color="white")
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor(C_GRID)

    ax.legend(fontsize=9, facecolor=C_BG, labelcolor="white", framealpha=0.5)
    ax.set_title("Latent space PCA  (real vs generated z)", color="white", fontsize=10)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=C_BG)
    plt.close(fig)
    print(f"  Saved -> {out_path}")


# ─────────────────────────────────────────────────────────────
#  Console statistics
# ─────────────────────────────────────────────────────────────

def print_stats(tokens_all: np.ndarray, label: str):
    """Quick per-scene statistics."""
    print(f"\n  [{label}]  {len(tokens_all)} scenes")
    n_veh = n_ped = n_lit = 0
    speeds = []
    for toks in tokens_all:
        for tok in toks:
            is_ego  = tok[schema.IS_EGO]        > 0.5
            is_veh  = tok[schema.IS_VEHICLE]     > 0.5
            is_ped  = tok[schema.IS_PEDESTRIAN]  > 0.5
            is_lit  = tok[schema.IS_LIGHT]       > 0.5
            if is_veh:
                n_veh += 1
                speeds.append(tok[schema.SPEED_NORM])
            if is_ped:
                n_ped += 1
            if is_lit:
                n_lit += 1

    N = len(tokens_all)
    print(f"    Avg vehicles/scene    : {n_veh/N:.2f}")
    print(f"    Avg pedestrians/scene : {n_ped/N:.2f}")
    print(f"    Avg lights/scene      : {n_lit/N:.2f}")
    if speeds:
        speeds = np.array(speeds)
        print(f"    Speed (norm) mean/std : {speeds.mean():.3f} / {speeds.std():.3f}")


# ─────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Visualize generated scenes")
    parser.add_argument("--generated",  default="data/latents/generated.npy")
    parser.add_argument("--real-val",   default="data/latents/val.npy")
    parser.add_argument("--real-test",  default="data/latents/test.npy")
    parser.add_argument("--autoencoder",default="checkpoints/autoencoder_best.pt")
    parser.add_argument("--out-dir",    default="figures")
    parser.add_argument("--n-scenes",   type=int, default=16,
                        help="How many scenes to show in the grid")
    parser.add_argument("--cols",       type=int, default=4,
                        help="Columns in the scene grid")
    parser.add_argument("--no-pca",     action="store_true",
                        help="Skip PCA figure (needs scikit-learn)")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(exist_ok=True)

    device = torch.device("cpu")

    # ── Load model ────────────────────────────────────────────
    print("\nLoading autoencoder ...")
    model = load_autoencoder(Path(args.autoencoder), device)
    print(f"  d_model={model.d_model}  latent_dim={model.latent_dim}")

    # ── Load latents ──────────────────────────────────────────
    z_gen  = np.load(args.generated)
    z_val  = np.load(args.real_val)
    z_test = np.load(args.real_test)
    z_real = np.concatenate([z_val, z_test], axis=0)

    print(f"\nLatent shapes:")
    print(f"  generated : {z_gen.shape}")
    print(f"  real      : {z_real.shape}")

    # ── Decode ────────────────────────────────────────────────
    print("\nDecoding generated latents ...")
    tokens_gen  = decode_latents(model, z_gen,  device)

    print("Decoding real latents (val+test) ...")
    tokens_real = decode_latents(model, z_real, device)

    # ── Console stats ─────────────────────────────────────────
    print_stats(tokens_gen,  "Generated")
    print_stats(tokens_real, "Real (val+test)")

    # ── Figure 1: scene grid ──────────────────────────────────
    print("\nRendering scene grid ...")
    make_grid_figure(tokens_gen,
                     n_scenes = args.n_scenes,
                     n_cols   = args.cols,
                     title    = "Generated Driving Scenes  (decoded from diffusion model)",
                     out_path = out_dir / "generated_grid.png")

    # Also render a grid of real scenes for comparison
    make_grid_figure(tokens_real,
                     n_scenes = args.n_scenes,
                     n_cols   = args.cols,
                     title    = "Real Driving Scenes  (val + test set, decoded)",
                     out_path = out_dir / "real_grid.png")

    # ── Figure 2: field histograms ────────────────────────────
    print("Rendering field histograms ...")
    make_stats_figure(tokens_gen, tokens_real,
                      out_path = out_dir / "generated_stats.png")

    # ── Figure 3: PCA ─────────────────────────────────────────
    if not args.no_pca:
        try:
            print("Rendering PCA scatter ...")
            make_pca_figure(z_gen, z_real, out_path=out_dir / "latent_pca.png")
        except ImportError:
            print("  [skip] scikit-learn not installed  (pip install scikit-learn)")

    print(f"\nAll figures saved to {out_dir}/")


if __name__ == "__main__":
    main()
