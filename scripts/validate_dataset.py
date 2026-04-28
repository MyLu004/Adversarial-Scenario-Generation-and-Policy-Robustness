"""
validate_dataset.py  —  Phase 1 data quality checker
-----------------------------------------------------
Checks a collected dataset folder and prints a pass/fail report for:
  1. Frame count  (PNG files match expected)
  2. Annotation count  (JSON files match frames)
  3. BEV image content  (not black, agents visible)
  4. Pedestrians on BEV  (yellow pixels present)
  5. Traffic lights logged  (non-empty list in annotations)
  6. Weather field populated
  7. Occlusion labels present
  8. Agent counts per frame  (mean vehicles / pedestrians)

Usage:
    python scripts/validate_dataset.py --dir data/Town03_ClearNoon_seed42
    python scripts/validate_dataset.py --dir data/Town03_ClearNoon_seed42 --frames 50
"""

import sys
import json
import argparse
import random
from pathlib import Path

import cv2
import numpy as np


PASS = "\033[92m PASS\033[0m"
FAIL = "\033[91m FAIL\033[0m"
WARN = "\033[93m WARN\033[0m"


def check(label: str, condition: bool, detail: str = "", warn_only=False):
    tag = (WARN if warn_only else FAIL) if not condition else PASS
    line = f"  [{tag} ]  {label}"
    if detail:
        line += f"  ->  {detail}"
    print(line)
    return condition


def load_sample_annotations(ann_dir: Path, n: int = 20):
    """Load up to n annotation files spread across the run."""
    files = sorted(ann_dir.glob("*.json"))
    if not files:
        return []
    step  = max(1, len(files) // n)
    sample = files[::step][:n]
    loaded = []
    for f in sample:
        with open(f) as fh:
            loaded.append(json.load(fh))
    return loaded


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir",    required=True, help="Dataset folder, e.g. data/Town03_ClearNoon_seed42")
    parser.add_argument("--frames", type=int, default=None,
                        help="Expected frame count (reads from scenario.json if omitted)")
    parser.add_argument("--sample", type=int, default=20,
                        help="Number of frames to sample for image checks (default 20)")
    args = parser.parse_args()

    root = Path(args.dir)
    if not root.exists():
        print(f"ERROR: folder not found: {root}")
        sys.exit(1)

    frames_dir = root / "frames"
    ann_dir    = root / "annotations"
    scenario_f = root / "scenario.json"

    print(f"\n{'='*58}")
    print(f"  Validating: {root}")
    print(f"{'='*58}\n")

    all_pass = True

    # ── Load scenario.json ───────────────────────────────────────────────────
    scenario = {}
    if scenario_f.exists():
        with open(scenario_f) as f:
            scenario = json.load(f)
        print(f"  scenario.json  ->  map={scenario.get('map','?')}  "
              f"weather={scenario.get('weather',{}).get('preset','?')}  "
              f"fps={scenario.get('fps','?')}  frames={scenario.get('frames','?')}")
        expected_frames = args.frames or scenario.get("frames", 0)
        bev = scenario.get("bev", {})
        print(f"  BEV origin: ({bev.get('origin_x','?')}, {bev.get('origin_y','?')})  "
              f"mpp={bev.get('meters_per_px','?')}\n")
    else:
        print(f"  [WARN] scenario.json not found — skipping metadata checks\n")
        expected_frames = args.frames or 0

    # ── CHECK 1: Frame count ──────────────────────────────────────────────────
    png_files = sorted(frames_dir.glob("*.png")) if frames_dir.exists() else []
    ok = check("Frame count",
               len(png_files) == expected_frames,
               f"{len(png_files)} PNGs  (expected {expected_frames})")
    all_pass = all_pass and ok

    # ── CHECK 2: Annotation count ─────────────────────────────────────────────
    json_files = sorted(ann_dir.glob("*.json")) if ann_dir.exists() else []
    ok = check("Annotation count",
               len(json_files) == len(png_files),
               f"{len(json_files)} JSONs  vs  {len(png_files)} PNGs")
    all_pass = all_pass and ok

    if not png_files:
        print("\n  No frames found — stopping early.\n")
        sys.exit(1)

    # ── Sample frames for image checks ───────────────────────────────────────
    step   = max(1, len(png_files) // args.sample)
    sample = png_files[::step][: args.sample]

    # ── CHECK 3: BEV images are not black ────────────────────────────────────
    non_black = 0
    for p in sample:
        img = cv2.imread(str(p))
        if img is not None and img.max() > 10:
            non_black += 1
    ok = check("BEV images not black",
               non_black == len(sample),
               f"{non_black}/{len(sample)} sampled frames have content")
    all_pass = all_pass and ok

    # ── CHECK 4: Pedestrians visible on BEV (yellow pixels) ──────────────────
    # Yellow in BGR = (0, 255, 255)  — from draw_pedestrian_dots()
    ped_frames = 0
    for p in sample:
        img = cv2.imread(str(p))
        if img is None:
            continue
        # Count pixels that are roughly yellow: B<50, G>200, R>200
        mask = (img[:, :, 0] < 50) & (img[:, :, 1] > 200) & (img[:, :, 2] > 200)
        if mask.sum() > 0:
            ped_frames += 1

    ok = check("Pedestrians on BEV (yellow pixels)",
               ped_frames > 0,
               f"yellow pixels found in {ped_frames}/{len(sample)} sampled frames",
               warn_only=(ped_frames == 0))
    all_pass = all_pass and ok

    # ── Load sample annotations ───────────────────────────────────────────────
    ann_samples = load_sample_annotations(ann_dir, n=args.sample)

    if not ann_samples:
        print("  [FAIL] No annotations could be loaded.")
        sys.exit(1)

    # ── CHECK 5: Traffic lights logged ───────────────────────────────────────
    frames_with_lights = sum(1 for a in ann_samples if len(a.get("traffic_lights", [])) > 0)
    ok = check("Traffic lights logged",
               frames_with_lights > 0,
               f"{frames_with_lights}/{len(ann_samples)} sampled frames have traffic light data",
               warn_only=True)
    all_pass = all_pass and ok

    # ── CHECK 6: Weather field populated ─────────────────────────────────────
    frames_with_weather = sum(1 for a in ann_samples
                              if a.get("weather", {}).get("preset"))
    ok = check("Weather field populated",
               frames_with_weather == len(ann_samples),
               f"{frames_with_weather}/{len(ann_samples)} frames have weather data")
    all_pass = all_pass and ok

    # ── CHECK 7: Occlusion labels present ────────────────────────────────────
    has_occlusion = sum(
        1 for a in ann_samples
        if any("occluded" in v for v in a.get("vehicles", []))
    )
    ok = check("Occlusion labels on vehicles",
               has_occlusion > 0,
               f"{has_occlusion}/{len(ann_samples)} sampled frames have occlusion labels")
    all_pass = all_pass and ok

    # ── CHECK 8: Agent counts ─────────────────────────────────────────────────
    avg_vehicles    = sum(len(a.get("vehicles", []))    for a in ann_samples) / len(ann_samples)
    avg_pedestrians = sum(len(a.get("pedestrians", [])) for a in ann_samples) / len(ann_samples)
    avg_lights      = sum(len(a.get("traffic_lights", [])) for a in ann_samples) / len(ann_samples)

    ok_veh = check("Mean vehicles per frame  >= 2",
                   avg_vehicles >= 2,
                   f"{avg_vehicles:.1f} vehicles/frame")
    ok_ped = check("Mean pedestrians per frame >= 1",
                   avg_pedestrians >= 1,
                   f"{avg_pedestrians:.1f} pedestrians/frame",
                   warn_only=True)
    print(f"  [INFO]  Mean traffic lights/frame: {avg_lights:.1f}")
    all_pass = all_pass and ok_veh

    # ── CHECK 9: Occlusion rate is non-trivial ────────────────────────────────
    occ_counts = []
    for a in ann_samples:
        n_occ = sum(1 for v in a.get("vehicles", []) if v.get("occluded"))
        n_tot = len(a.get("vehicles", []))
        if n_tot > 1:
            occ_counts.append(n_occ / (n_tot - 1))   # exclude ego
    if occ_counts:
        avg_occ_rate = sum(occ_counts) / len(occ_counts)
        ok = check("Occlusion rate is non-zero",
                   avg_occ_rate > 0,
                   f"{avg_occ_rate*100:.1f}% of non-ego vehicles occluded on average",
                   warn_only=True)

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'='*58}")
    if all_pass:
        print("  \033[92mAll checks passed — dataset looks good.\033[0m")
    else:
        print("  \033[91mSome checks FAILED — review output above before training.\033[0m")
    print(f"{'='*58}\n")

    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
