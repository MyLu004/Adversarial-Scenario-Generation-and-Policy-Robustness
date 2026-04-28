"""
validate_quality.py  —  Phase 3 quality audit
----------------------------------------------
Runs 6 concrete checks to assess whether training is trustworthy:

  CHECK 1 : Loss curve plot (autoencoder + diffusion)
  CHECK 2 : Memorization test — nearest-neighbor distance gen vs train
  CHECK 3 : Autoencoder reconstruction fidelity (per-field R²)
  CHECK 4 : Generated scene physical plausibility (hard rules)
  CHECK 5 : Per-run latent statistics (detect distribution shift)
  CHECK 6 : Diversity of generated scenes (pairwise distances)

Usage:
    python scripts/validate_quality.py
"""

import sys, csv, json, math
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

sys.path.insert(0, str(Path(".").resolve()))
from autoencoder.model import SceneAutoencoder
from tokenizer import schema

OUT  = Path("figures")
OUT.mkdir(exist_ok=True)
C_BG = "#1A1A2E"; C_GRID = "#2A2A4E"

PASS = "[PASS]"; WARN = "[WARN]"; FAIL = "[FAIL]"

def tag(cond, warn_cond=None):
    if not cond: return FAIL
    if warn_cond is not None and not warn_cond: return WARN
    return PASS


# ─────────────────────────────────────────────────────────────
#  Load models & data
# ─────────────────────────────────────────────────────────────

def load_ae():
    ckpt = torch.load("checkpoints/autoencoder_best.pt", map_location="cpu")
    sd   = ckpt["model"]
    enc  = max(int(k.split(".")[2]) for k in sd if k.startswith("encoder.layers.")) + 1
    dec  = max(int(k.split(".")[2]) for k in sd if k.startswith("decoder.layers.")) + 1
    cfg  = ckpt["model_cfg"]
    model = SceneAutoencoder(stats_path="data/stats.json",
                             d_model=cfg["d_model"], latent_dim=cfg["latent_dim"],
                             n_enc_layers=enc, n_dec_layers=dec)
    model.load_state_dict(sd); model.eval()
    return model, ckpt

def decode_z(model, z_np):
    z_t = torch.tensor(z_np, dtype=torch.float32)
    with torch.no_grad():
        raw = model.decode(z_t)
        recon = raw.clone()
        cont  = torch.tensor([0,1,2,3,4,5,6,12])
        recon[:,:,cont] = model.denormalise(raw)[:,:,cont]
        recon[:,:,[7,8,9,10,11]] = torch.sigmoid(raw[:,:,[7,8,9,10,11]])
    return recon.numpy()


# ─────────────────────────────────────────────────────────────
#  CHECK 1 : Loss curves
# ─────────────────────────────────────────────────────────────

def check1_loss_curves():
    print("\n" + "="*60)
    print("CHECK 1 : Loss curves")
    print("="*60)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.patch.set_facecolor(C_BG)

    for ax, log_path, title, labels in [
        (axes[0], "data/autoencoder_train_log.csv",
         "Autoencoder", ("train_loss", "val_loss")),
        (axes[1], "data/diffusion_train_log.csv",
         "Diffusion (EDM)", ("train_loss", "val_loss")),
    ]:
        rows = list(csv.DictReader(open(log_path)))
        epochs = [int(float(r["epoch"])) for r in rows]
        train  = [float(r[labels[0]]) for r in rows]
        val    = [float(r[labels[1]]) for r in rows]

        ax.set_facecolor(C_BG)
        ax.plot(epochs, train, color="#4488FF", lw=1.5, label="train")
        ax.plot(epochs, val,   color="#FF4444", lw=1.5, label="val")
        ax.set_title(title, color="white")
        ax.set_xlabel("Epoch", color="white")
        ax.set_ylabel("Loss",  color="white")
        ax.tick_params(colors="white")
        ax.legend(facecolor=C_BG, labelcolor="white")
        for spine in ax.spines.values():
            spine.set_edgecolor(C_GRID)

        # Calculate final train/val gap
        final_gap = val[-1] - train[-1]
        best_val  = min(val)
        print(f"  {title}:")
        print(f"    Best val loss  : {best_val:.5f}  (epoch {val.index(best_val)})")
        print(f"    Final gap      : {final_gap:+.5f}  (val - train)")
        print(f"    Verdict        : {tag(final_gap < 0.25, final_gap < 0.15)}")

        # Mark best val
        best_ep = val.index(best_val)
        ax.axvline(best_ep, color="white", lw=0.7, ls="--", alpha=0.5)
        ax.text(best_ep + 0.5, best_val, f" best={best_val:.3f}",
                color="white", fontsize=7, va="bottom")

    fig.suptitle("Training Loss Curves", color="white", fontsize=12)
    plt.tight_layout()
    fig.savefig(OUT / "check1_loss_curves.png", dpi=150,
                bbox_inches="tight", facecolor=C_BG)
    plt.close()
    print(f"  -> figures/check1_loss_curves.png")


# ─────────────────────────────────────────────────────────────
#  CHECK 2 : Memorization test
# ─────────────────────────────────────────────────────────────

def check2_memorization(z_gen, z_train, z_val):
    print("\n" + "="*60)
    print("CHECK 2 : Memorization test")
    print("="*60)
    print("  Nearest-neighbour distance: generated -> train vs generated -> val")
    print("  If model memorized, gen->train << gen->val")

    n = min(200, len(z_gen))
    zg = z_gen[:n]

    # Pairwise L2: gen vs train
    # (n, d) vs (m, d) -> (n, m)
    def nn_dist(query, db):
        dists = []
        for q in query:
            d = np.linalg.norm(db - q, axis=1)
            dists.append(d.min())
        return np.array(dists)

    nn_train = nn_dist(zg, z_train)
    nn_val   = nn_dist(zg, z_val)
    nn_self  = nn_dist(zg, zg + 1e-6 * np.eye(n, z_gen.shape[1]))  # exclude self

    ratio = nn_train.mean() / nn_val.mean()

    print(f"  Gen -> Train  NN dist: {nn_train.mean():.4f} ± {nn_train.std():.4f}")
    print(f"  Gen -> Val    NN dist: {nn_val.mean():.4f} ± {nn_val.std():.4f}")
    print(f"  Gen -> Gen    NN dist: {nn_self.mean():.4f} ± {nn_self.std():.4f}  (internal diversity)")
    print(f"  Train/Val ratio      : {ratio:.3f}  (1.0 = unbiased, <0.7 = memorized)")
    print(f"  Verdict              : {tag(ratio > 0.7, ratio > 0.85)}")

    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    fig.patch.set_facecolor(C_BG)
    for ax, data, label, color in [
        (axes[0], nn_train, "Gen -> Train NN dist", "#4488FF"),
        (axes[1], nn_val,   "Gen -> Val NN dist",   "#FF4444"),
        (axes[2], nn_self,  "Gen -> Gen NN dist\n(diversity)", "#FFCC00"),
    ]:
        ax.set_facecolor(C_BG)
        ax.hist(data, bins=25, color=color, alpha=0.8)
        ax.axvline(data.mean(), color="white", lw=1.5, ls="--",
                   label=f"mean={data.mean():.3f}")
        ax.set_title(label, color="white", fontsize=8)
        ax.tick_params(colors="white")
        ax.legend(facecolor=C_BG, labelcolor="white", fontsize=7)
        for spine in ax.spines.values():
            spine.set_edgecolor(C_GRID)

    fig.suptitle(f"Memorization Test  (train/val ratio={ratio:.3f})",
                 color="white", fontsize=11)
    plt.tight_layout()
    fig.savefig(OUT / "check2_memorization.png", dpi=150,
                bbox_inches="tight", facecolor=C_BG)
    plt.close()
    print(f"  -> figures/check2_memorization.png")


# ─────────────────────────────────────────────────────────────
#  CHECK 3 : Autoencoder reconstruction R²
# ─────────────────────────────────────────────────────────────

def check3_reconstruction(model):
    print("\n" + "="*60)
    print("CHECK 3 : Autoencoder reconstruction fidelity  (R² per field)")
    print("="*60)

    # Use val tokenized data directly
    splits = json.load(open("data/splits.json"))
    all_tokens, all_masks = [], []
    for run in splits["val"][:3]:
        tp = Path("data/tokenized") / run / "tokens.npy"
        mp = Path("data/tokenized") / run / "masks.npy"
        if tp.exists():
            all_tokens.append(np.load(tp))
            all_masks.append(np.load(mp))

    if not all_tokens:
        print("  [SKIP] No tokenized val data found")
        return

    tokens = np.concatenate(all_tokens, axis=0)[:500]   # cap at 500 frames
    masks  = np.concatenate(all_masks,  axis=0)[:500]

    tok_t  = torch.tensor(tokens, dtype=torch.float32)
    mask_t = torch.tensor(masks,  dtype=torch.bool)
    with torch.no_grad():
        recon_raw, _ = model(tok_t, mask_t)
        recon = recon_raw.clone()
        cont  = torch.tensor([0,1,2,3,4,5,6,12])
        recon[:,:,cont] = model.denormalise(recon_raw)[:,:,cont]
        recon[:,:,[7,8,9,10,11]] = torch.sigmoid(recon_raw[:,:,[7,8,9,10,11]])

    recon_np = recon.numpy()   # (N, 70, 13)
    orig_np  = tokens           # (N, 70, 13)
    mask_np  = masks            # (N, 70)

    print(f"  Frames evaluated: {len(tokens)}")
    print(f"  {'Field':<18}  {'R²':>6}  {'MSE':>8}  {'Verdict'}")
    print(f"  {'-'*52}")

    r2_scores = []
    fig, axes = plt.subplots(3, 5, figsize=(15, 9))
    fig.patch.set_facecolor(C_BG)
    axes = axes.flatten()

    for i, name in enumerate(schema.FIELD_NAMES):
        # Only valid tokens
        orig_f  = orig_np[mask_np][:, i]
        recon_f = recon_np[mask_np][:, i]

        ss_res = ((orig_f - recon_f) ** 2).sum()
        ss_tot = ((orig_f - orig_f.mean()) ** 2).sum()
        r2  = 1 - ss_res / (ss_tot + 1e-8)
        mse = ((orig_f - recon_f) ** 2).mean()
        r2_scores.append(r2)

        v = tag(r2 > 0.5, r2 > 0.8)
        print(f"  {name:<18}  {r2:>6.3f}  {mse:>8.5f}  {v}")

        ax = axes[i]
        ax.set_facecolor(C_BG)
        lim = max(abs(orig_f).max(), abs(recon_f).max()) * 1.05
        sample = np.random.choice(len(orig_f), min(1000, len(orig_f)), replace=False)
        ax.scatter(orig_f[sample], recon_f[sample],
                   s=2, alpha=0.3, color="#4488FF")
        ax.plot([-lim, lim], [-lim, lim], "r--", lw=0.8)
        ax.set_title(f"{name}\nR²={r2:.3f}", color="white", fontsize=7)
        ax.tick_params(colors="white", labelsize=5)
        for spine in ax.spines.values():
            spine.set_edgecolor(C_GRID)

    for j in range(len(schema.FIELD_NAMES), len(axes)):
        axes[j].set_visible(False)

    mean_r2 = np.mean(r2_scores)
    print(f"\n  Mean R²: {mean_r2:.3f}  {tag(mean_r2 > 0.6, mean_r2 > 0.75)}")

    fig.suptitle(f"Autoencoder Reconstruction (R² per field, mean={mean_r2:.3f})",
                 color="white", fontsize=11)
    plt.tight_layout()
    fig.savefig(OUT / "check3_reconstruction.png", dpi=150,
                bbox_inches="tight", facecolor=C_BG)
    plt.close()
    print(f"  -> figures/check3_reconstruction.png")


# ─────────────────────────────────────────────────────────────
#  CHECK 4 : Physical plausibility of generated scenes
# ─────────────────────────────────────────────────────────────

def check4_plausibility(tokens_gen):
    print("\n" + "="*60)
    print("CHECK 4 : Physical plausibility of generated scenes")
    print("="*60)

    n_scenes = len(tokens_gen)
    results = {
        "has_ego":       0,
        "ego_near_center": 0,
        "speed_valid":   0,
        "xy_in_range":   0,
        "no_overlap":    0,
        "has_vehicles":  0,
    }

    overlap_gaps = []

    for toks in tokens_gen:
        # Infer valid tokens
        valid = ((toks[:, schema.IS_EGO]        > 0.5) |
                 (toks[:, schema.IS_VEHICLE]     > 0.5) |
                 (toks[:, schema.IS_PEDESTRIAN]  > 0.5) |
                 (toks[:, schema.IS_LIGHT]       > 0.5))

        vt = toks[valid]
        if len(vt) == 0:
            continue

        # ego present
        has_ego = (vt[:, schema.IS_EGO] > 0.5).any()
        if has_ego:
            results["has_ego"] += 1

        # ego near center (<30m from origin in normalised space = <0.234)
        ego_rows = vt[vt[:, schema.IS_EGO] > 0.5]
        if len(ego_rows) > 0:
            ego_dist = math.sqrt(ego_rows[0, schema.X_NORM]**2 +
                                  ego_rows[0, schema.Y_NORM]**2) * 128.0
            if ego_dist < 30.0:
                results["ego_near_center"] += 1

        # speed valid (all vehicle speeds in [0, 1] normalised)
        veh_rows = vt[vt[:, schema.IS_VEHICLE] > 0.5]
        if len(veh_rows) > 0:
            spd = veh_rows[:, schema.SPEED_NORM]
            if ((spd >= -0.1) & (spd <= 1.1)).all():
                results["speed_valid"] += 1
            results["has_vehicles"] += 1

        # x/y in [-1.05, 1.05] normalised
        xy = vt[:, [schema.X_NORM, schema.Y_NORM]]
        if (np.abs(xy) <= 1.05).all():
            results["xy_in_range"] += 1

        # No severe vehicle overlap (min pairwise dist > 2m in real space)
        if len(veh_rows) >= 2:
            positions = veh_rows[:, [schema.X_NORM, schema.Y_NORM]] * 128.0
            min_gap = float("inf")
            for a in range(len(positions)):
                for b in range(a+1, len(positions)):
                    d = np.linalg.norm(positions[a] - positions[b])
                    min_gap = min(min_gap, d)
            overlap_gaps.append(min_gap)
            if min_gap > 1.5:   # 1.5m minimum separation
                results["no_overlap"] += 1

    print(f"  Scenes evaluated: {n_scenes}")
    print(f"  {'Check':<28}  {'Rate':>6}  Verdict")
    print(f"  {'-'*48}")

    checks = [
        ("Ego token present",         results["has_ego"],         n_scenes, 0.95, 1.0),
        ("Ego near center (<30m)",     results["ego_near_center"], n_scenes, 0.80, 0.90),
        ("Speed in valid range",       results["speed_valid"],     results["has_vehicles"], 0.95, 1.0),
        ("x/y within bounds",          results["xy_in_range"],     n_scenes, 0.95, 1.0),
        ("No severe vehicle overlap",  results["no_overlap"],      len(overlap_gaps), 0.80, 0.90),
    ]
    all_ok = True
    for label, num, den, warn_thr, pass_thr in checks:
        rate = num / max(den, 1)
        v = tag(rate >= warn_thr, rate >= pass_thr)
        if v == FAIL: all_ok = False
        print(f"  {label:<28}  {rate:>5.1%}  {v}")

    if overlap_gaps:
        print(f"\n  Min vehicle separation: mean={np.mean(overlap_gaps):.1f}m  "
              f"min={np.min(overlap_gaps):.1f}m")

    print(f"\n  Overall: {PASS if all_ok else WARN}")


# ─────────────────────────────────────────────────────────────
#  CHECK 5 : Per-run latent distribution shift
# ─────────────────────────────────────────────────────────────

def check5_per_run_stats(z_train, z_val, z_test):
    print("\n" + "="*60)
    print("CHECK 5 : Per-run latent statistics (distribution shift)")
    print("="*60)

    meta = json.load(open("data/latents/meta.json"))

    # Group by run
    from collections import defaultdict
    run_z = defaultdict(list)
    for entry, z in zip(meta, np.concatenate([z_train, z_val, z_test], axis=0)):
        run_z[entry["run"]].append(z)

    print(f"  {'Run':<40}  {'N':>4}  {'Mean':>7}  {'Std':>7}  {'Split'}")
    print(f"  {'-'*68}")
    splits = json.load(open("data/splits.json"))
    split_map = {}
    for s in ("train", "val", "test"):
        for r in splits[s]:
            split_map[r] = s

    for run, zs in sorted(run_z.items()):
        zs = np.stack(zs)
        sp = split_map.get(run, "?")
        print(f"  {run:<40}  {len(zs):>4}  {zs.mean():>7.4f}  {zs.std():>7.4f}  {sp}")

    # Check if val/test mean is far from train mean
    train_means = np.concatenate([run_z[r] for r in splits["train"] if r in run_z])
    val_means   = np.concatenate([run_z[r] for r in splits["val"]   if r in run_z])
    test_means  = np.concatenate([run_z[r] for r in splits["test"]  if r in run_z])

    train_mu = train_means.mean(axis=0)
    val_shift   = np.linalg.norm(val_means.mean(axis=0)  - train_mu)
    test_shift  = np.linalg.norm(test_means.mean(axis=0) - train_mu)
    print(f"\n  Mean vector shift  val  vs train: {val_shift:.4f}")
    print(f"  Mean vector shift  test vs train: {test_shift:.4f}")
    print(f"  (< 0.5 = similar distribution, > 1.0 = significant shift)")
    print(f"  Verdict: {tag(val_shift < 1.0, val_shift < 0.5)} val   {tag(test_shift < 1.0, test_shift < 0.5)} test")


# ─────────────────────────────────────────────────────────────
#  CHECK 6 : Diversity of generated scenes
# ─────────────────────────────────────────────────────────────

def check6_diversity(z_gen, z_train):
    print("\n" + "="*60)
    print("CHECK 6 : Generated scene diversity")
    print("="*60)

    n = min(200, len(z_gen))
    zg = z_gen[:n]

    # Pairwise distances within generated set (sample 100 pairs)
    idx = np.random.choice(n, min(100, n), replace=False)
    pairwise = []
    for i in range(len(idx)):
        for j in range(i+1, len(idx)):
            pairwise.append(np.linalg.norm(zg[idx[i]] - zg[idx[j]]))
    pairwise = np.array(pairwise)

    # Compare with pairwise in training set (same count)
    idx_tr = np.random.choice(len(z_train), min(100, len(z_train)), replace=False)
    pairwise_tr = []
    for i in range(len(idx_tr)):
        for j in range(i+1, len(idx_tr)):
            pairwise_tr.append(np.linalg.norm(z_train[idx_tr[i]] - z_train[idx_tr[j]]))
    pairwise_tr = np.array(pairwise_tr)

    ratio = pairwise.mean() / pairwise_tr.mean()
    print(f"  Generated pairwise dist: {pairwise.mean():.4f} ± {pairwise.std():.4f}")
    print(f"  Training  pairwise dist: {pairwise_tr.mean():.4f} ± {pairwise_tr.std():.4f}")
    print(f"  Diversity ratio (gen/train): {ratio:.3f}")
    print(f"  (>0.8 = diverse, 0.5-0.8 = moderate, <0.5 = collapsed)")
    print(f"  Verdict: {tag(ratio > 0.5, ratio > 0.8)}")

    # Plot pairwise distance histograms
    fig, ax = plt.subplots(figsize=(7, 4))
    fig.patch.set_facecolor(C_BG); ax.set_facecolor(C_BG)
    ax.hist(pairwise_tr, bins=30, alpha=0.6, color="#4488FF", label=f"train (mean={pairwise_tr.mean():.2f})", density=True)
    ax.hist(pairwise,    bins=30, alpha=0.6, color="#FF4444", label=f"generated (mean={pairwise.mean():.2f})", density=True)
    ax.set_xlabel("Pairwise L2 distance in latent space", color="white")
    ax.set_ylabel("Density", color="white")
    ax.tick_params(colors="white")
    ax.legend(facecolor=C_BG, labelcolor="white")
    ax.set_title(f"Scene Diversity  (ratio={ratio:.3f})", color="white")
    for spine in ax.spines.values():
        spine.set_edgecolor(C_GRID)
    plt.tight_layout()
    fig.savefig(OUT / "check6_diversity.png", dpi=150, bbox_inches="tight", facecolor=C_BG)
    plt.close()
    print(f"  -> figures/check6_diversity.png")


# ─────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────

def main():
    print("\n" + "="*60)
    print("  Phase 3 Quality Audit")
    print("="*60)

    model, ckpt = load_ae()
    print(f"  Autoencoder: best val={ckpt['val_loss']:.5f}  epoch={ckpt['epoch']}")

    z_train = np.load("data/latents/train.npy")
    z_val   = np.load("data/latents/val.npy")
    z_test  = np.load("data/latents/test.npy")
    z_gen   = np.load("data/latents/generated.npy")

    tokens_gen = decode_z(model, z_gen)

    check1_loss_curves()
    check2_memorization(z_gen, z_train, z_val)
    check3_reconstruction(model)
    check4_plausibility(tokens_gen)
    check5_per_run_stats(z_train, z_val, z_test)
    check6_diversity(z_gen, z_train)

    print("\n" + "="*60)
    print("  Quality audit complete.")
    print(f"  All figures saved to figures/")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()
