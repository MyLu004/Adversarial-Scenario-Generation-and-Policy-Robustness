"""
verify_tokenizer.py
-------------------
Quick sanity check for the SceneTokenizer.
Loads one run, tokenizes all frames, prints a human-readable report.

Usage (from repo root):
    python tokenizer/verify_tokenizer.py
    python tokenizer/verify_tokenizer.py --run data/Town03_ClearNoon_seed42
    python tokenizer/verify_tokenizer.py --run data/Town03_ClearNoon_seed42 --frame 5
"""

import sys
import json
import argparse
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tokenizer import SceneTokenizer, schema

PASS = "\033[92mPASS\033[0m"
FAIL = "\033[91mFAIL\033[0m"


def check(label, cond, detail=""):
    tag = PASS if cond else FAIL
    msg = f"  [{tag}]  {label}"
    if detail:
        msg += f"  ->  {detail}"
    print(msg)
    return cond


def print_frame(tokenizer, tokens, mask, meta):
    print(f"\n  --- Frame {meta['frame']}  ego=({meta['ego_x']:.1f}, {meta['ego_y']:.1f})"
          f"  weather={meta['weather']} ---")
    decoded = tokenizer.decode_frame(tokens, mask, (meta["ego_x"], meta["ego_y"]))
    for a in decoded["agents"]:
        if a["type"] == "light":
            print(f"    slot {a['slot']:2d}  LIGHT        "
                  f"x={a['x']:7.1f}  y={a['y']:7.1f}  state={a['state']}")
        elif a["type"] == "pedestrian":
            print(f"    slot {a['slot']:2d}  PEDESTRIAN   "
                  f"x={a['x']:7.1f}  y={a['y']:7.1f}  "
                  f"yaw={a['yaw']:6.1f}  speed={a['speed']:.1f}m/s  "
                  f"{'[OCC]' if a['occluded'] else ''}")
        else:
            role = "EGO     " if a["type"] == "ego" else "VEHICLE "
            print(f"    slot {a['slot']:2d}  {role}     "
                  f"x={a['x']:7.1f}  y={a['y']:7.1f}  "
                  f"yaw={a['yaw']:6.1f}  speed={a['speed']:.1f}m/s  "
                  f"{'[OCC]' if a['occluded'] else ''}")
    print(f"    -> {decoded['n_tokens']} valid tokens / {schema.MAX_TOKENS} slots")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run",   default="data/Town03_ClearNoon_seed42",
                        help="Run directory to test")
    parser.add_argument("--frame", type=int, default=0,
                        help="Which frame to print in detail")
    parser.add_argument("--all-runs", action="store_true",
                        help="Run checks on every folder in data/")
    args = parser.parse_args()

    tokenizer = SceneTokenizer()

    run_dirs = (
        sorted(Path("data").iterdir())
        if args.all_runs
        else [Path(args.run)]
    )

    all_pass = True
    total_frames = 0

    for run_dir in run_dirs:
        if not (run_dir / "annotations").exists():
            continue

        print(f"\n{'='*60}")
        print(f"  Run: {run_dir.name}")
        print(f"{'='*60}")

        try:
            tokens, masks, meta = tokenizer.tokenize_run(run_dir)
        except Exception as e:
            print(f"  [FAIL]  tokenize_run raised: {e}")
            all_pass = False
            continue

        T = tokens.shape[0]
        total_frames += T

        # ── Structural checks ─────────────────────────────────────
        ok = check("Output shape",
                   tokens.shape == (T, schema.MAX_TOKENS, schema.TOKEN_DIM),
                   f"{tokens.shape}")
        all_pass = all_pass and ok

        ok = check("Mask shape",
                   masks.shape == (T, schema.MAX_TOKENS),
                   f"{masks.shape}")
        all_pass = all_pass and ok

        ok = check("No NaN in tokens",
                   not np.isnan(tokens).any(),
                   "clean" if not np.isnan(tokens).any() else "NaN detected!")
        all_pass = all_pass and ok

        ok = check("No Inf in tokens",
                   not np.isinf(tokens).any())
        all_pass = all_pass and ok

        # ── Ego always present in slot 0 ──────────────────────────
        ego_always = masks[:, 0].all()
        ok = check("Ego present in every frame (slot 0)",
                   ego_always,
                   f"{masks[:, 0].sum()}/{T} frames have ego")
        all_pass = all_pass and ok

        # ── Type flags are mutually exclusive ─────────────────────
        type_sum = (tokens[:, :, schema.IS_EGO]
                    + tokens[:, :, schema.IS_VEHICLE]
                    + tokens[:, :, schema.IS_PEDESTRIAN]
                    + tokens[:, :, schema.IS_LIGHT])
        # vehicles have IS_EGO + IS_VEHICLE = 2, others have 1
        valid_flat = tokens[masks]  # (N_valid, TOKEN_DIM)
        is_ego_rows  = valid_flat[:, schema.IS_EGO]  > 0.5
        is_veh_rows  = valid_flat[:, schema.IS_VEHICLE] > 0.5
        is_ped_rows  = valid_flat[:, schema.IS_PEDESTRIAN] > 0.5
        is_lit_rows  = valid_flat[:, schema.IS_LIGHT] > 0.5
        # Non-ego vehicle tokens: is_vehicle=1, is_ego=0
        # Ego tokens: is_vehicle=1, is_ego=1
        # No overlap between (vehicle) and (pedestrian), (vehicle) and (light)
        overlap_veh_ped = (is_veh_rows & is_ped_rows).sum()
        overlap_veh_lit = (is_veh_rows & is_lit_rows).sum()
        ok = check("Type flags no overlap (vehicle/ped/light)",
                   overlap_veh_ped == 0 and overlap_veh_lit == 0,
                   f"veh+ped overlaps={overlap_veh_ped}  veh+light overlaps={overlap_veh_lit}")
        all_pass = all_pass and ok

        # ── Value range checks ────────────────────────────────────
        xy_ok    = (np.abs(tokens[masks][:, [schema.X_NORM, schema.Y_NORM]]) <= 1.0).all()
        speed_ok = (tokens[masks][:, schema.SPEED_NORM] >= 0.0).all()
        light_ok = (np.abs(tokens[masks][:, schema.LIGHT_STATE]) <= 1.0).all()
        ok = check("x/y normalised in [-1, 1]", xy_ok)
        all_pass = all_pass and ok
        ok = check("speed normalised >= 0",     speed_ok)
        all_pass = all_pass and ok
        ok = check("light_state in [-1, 1]",    light_ok)
        all_pass = all_pass and ok

        # ── Token count stats ─────────────────────────────────────
        n_valid   = masks.sum(axis=1)        # per-frame valid count
        n_veh     = masks[:, schema.VEHICLE_START:schema.VEHICLE_END].sum(axis=1)
        n_ped     = masks[:, schema.PEDESTRIAN_START:schema.PEDESTRIAN_END].sum(axis=1)
        n_lit     = masks[:, schema.LIGHT_START:schema.LIGHT_END].sum(axis=1)

        print(f"\n  Token counts (mean over {T} frames):")
        print(f"    Vehicles    : {n_veh.mean():.1f}  (max {n_veh.max()})")
        print(f"    Pedestrians : {n_ped.mean():.1f}  (max {n_ped.max()})")
        print(f"    Lights      : {n_lit.mean():.1f}  (max {n_lit.max()})")
        print(f"    Total valid : {n_valid.mean():.1f} / {schema.MAX_TOKENS}")

        # ── Field statistics ──────────────────────────────────────
        stats = tokenizer.stats(tokens, masks)
        print(f"\n  Field statistics (valid tokens only):")
        print(f"    {'Field':<18}  {'Mean':>7}  {'Std':>7}  {'Min':>7}  {'Max':>7}")
        print(f"    {'-'*55}")
        for name, s in stats.items():
            print(f"    {name:<18}  {s['mean']:7.3f}  {s['std']:7.3f}"
                  f"  {s['min']:7.3f}  {s['max']:7.3f}")

        # ── Print one frame in detail ─────────────────────────────
        fi = min(args.frame, T - 1)
        print_frame(tokenizer, tokens[fi], masks[fi], meta[fi])

    print(f"\n{'='*60}")
    print(f"  Total frames tokenized: {total_frames}")
    if all_pass:
        print(f"  \033[92mAll checks passed.\033[0m")
    else:
        print(f"  \033[91mSome checks FAILED — review output above.\033[0m")
    print(f"{'='*60}\n")
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
