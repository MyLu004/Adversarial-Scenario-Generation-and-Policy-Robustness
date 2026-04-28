"""
batch_collect.py  -- Multi-town CARLA dataset collection
---------------------------------------------------------
Calls collect_bev_dataset.py for each run that doesn't already exist.
Skips completed runs (safe to re-run after interruption).
Retries failed runs once after a short wait.

Strategy:
  - Town01 : 8 runs  (all 7 weathers + extra ClearNoon seed)
  - Town02 : 4 runs  (diverse weather/seeds)
  - Town03 : 6 runs  (intersection-heavy map, most useful)
  - Town04 : 7 runs  (highway map, all weathers)
  - Town05 : 4 runs  (urban grid)
  - Town10HD_Opt : 4 runs (city centre, HD textures)
  Total: 33 runs × 400 frames = ~13,200 new scene frames

Usage:
    python scripts/batch_collect.py
    python scripts/batch_collect.py --dry-run       # print commands without running
    python scripts/batch_collect.py --start 5       # resume from run N
    python scripts/batch_collect.py --host localhost --port 2000
    python scripts/batch_collect.py --frames 200    # faster test run
"""

import sys
import time
import argparse
import subprocess
from pathlib import Path

# ─────────────────────────────────────────────────────────────
#  Target runs: (map, weather, seed)
#  Add more entries here if you want even more data later.
# ─────────────────────────────────────────────────────────────

NEW_RUNS = [
    # ── Town01 (new map --8 runs) ───────────────────────────────────────────
    ("Town01", "ClearNoon",       42),
    ("Town01", "CloudyNoon",      21),
    ("Town01", "WetNoon",         99),
    ("Town01", "MidRainyNoon",   100),
    ("Town01", "HardRainNoon",   200),
    ("Town01", "ClearSunset",    300),
    ("Town01", "SoftRainSunset", 400),
    ("Town01", "ClearNoon",      777),   # second ClearNoon with different seed

    # ── Town02 (4 more seeds) ───────────────────────────────────────────────
    ("Town02", "CloudyNoon",      42),
    ("Town02", "WetNoon",        123),
    ("Town02", "HardRainNoon",   200),
    ("Town02", "SoftRainSunset", 999),

    # ── Town03 (6 new seeds for more intersection diversity) ────────────────
    ("Town03", "ClearNoon",      999),
    ("Town03", "CloudyNoon",      11),
    ("Town03", "SoftRainSunset", 100),
    ("Town03", "ClearSunset",    888),
    ("Town03", "WetNoon",        222),
    ("Town03", "MidRainyNoon",   333),

    # ── Town04 (new map --7 runs, all weathers) ─────────────────────────────
    ("Town04", "ClearNoon",       42),
    ("Town04", "CloudyNoon",      21),
    ("Town04", "WetNoon",        100),
    ("Town04", "MidRainyNoon",   200),
    ("Town04", "HardRainNoon",   300),
    ("Town04", "ClearSunset",    400),
    ("Town04", "SoftRainSunset", 500),

    # ── Town05 (4 new seeds) ────────────────────────────────────────────────
    ("Town05", "ClearNoon",       99),
    ("Town05", "WetNoon",        111),
    ("Town05", "MidRainyNoon",   222),
    ("Town05", "ClearSunset",    333),

    # ── Town10HD_Opt (remaining weathers) ───────────────────────────────────
    ("Town10HD_Opt", "ClearSunset",  100),
    ("Town10HD_Opt", "WetNoon",      200),
    ("Town10HD_Opt", "HardRainNoon", 300),
    ("Town10HD_Opt", "CloudyNoon",   400),
]


def run_name(map_name, weather, seed):
    return f"{map_name}_{weather}_seed{seed}"


def already_collected(data_root, map_name, weather, seed, min_frames: int = 100):
    """Check if a run is complete (has at least min_frames annotation files)."""
    name = run_name(map_name, weather, seed)
    ann_dir = Path(data_root) / name / "annotations"
    if not ann_dir.exists():
        return False
    return len(list(ann_dir.glob("*.json"))) >= min_frames


def build_command(args, map_name, weather, seed):
    return [
        sys.executable, "scripts/collect_bev_dataset.py",
        "--maps",        map_name,
        "--weathers",    weather,
        "--seed",        str(seed),
        "--frames",      str(args.frames),
        "--npcs",        str(args.npcs),
        "--pedestrians", str(args.pedestrians),
        "--fps",         str(args.fps),
        "--out-root",    args.data,
        "--host",        args.host,
        "--port",        str(args.port),
    ]


def map_change_pause(prev_map: str | None, next_map: str) -> float:
    """Return seconds to wait when switching maps (larger maps need more time)."""
    if prev_map is None or prev_map == next_map:
        return 3.0   # same map: short pause to let actors despawn
    if any(x in next_map for x in ["Town04", "Town10", "HD"]):
        return 15.0  # large/HD maps take longer to load
    return 8.0       # normal map switch


def run_one(args, map_name, weather, seed, attempt: int = 1) -> bool:
    """Run collect_bev_dataset.py for one (map, weather, seed). Returns True on success."""
    cmd = build_command(args, map_name, weather, seed)
    if attempt > 1:
        print(f"  [retry {attempt}] {' '.join(cmd)}")
    result = subprocess.run(cmd)
    return result.returncode == 0


def main():
    parser = argparse.ArgumentParser(description="Multi-town CARLA dataset collection")
    parser.add_argument("--data",        default="data",
                        help="Output root directory (default: data)")
    parser.add_argument("--frames",      type=int, default=400,
                        help="Frames per run (default: 400 = 40s at 10 FPS)")
    parser.add_argument("--fps",         type=int, default=10)
    parser.add_argument("--npcs",        type=int, default=15,
                        help="NPC vehicles per run (default: 15)")
    parser.add_argument("--pedestrians", type=int, default=25,
                        help="Pedestrians per run (default: 25)")
    parser.add_argument("--host",        default="localhost")
    parser.add_argument("--port",        type=int, default=2000)
    parser.add_argument("--retries",     type=int, default=1,
                        help="Retry count on failure (default: 1)")
    parser.add_argument("--retry-wait",  type=int, default=15,
                        help="Seconds to wait before retry (default: 15)")
    parser.add_argument("--dry-run",     action="store_true",
                        help="Print commands without executing them")
    parser.add_argument("--start",       type=int, default=0,
                        help="Skip first N pending runs (resume from run N)")
    args = parser.parse_args()

    # ── Filter out already-collected runs ────────────────────────────────────
    # Completion threshold: at least frames * 0.9 annotation files
    min_frames = max(50, int(args.frames * 0.9))
    pending = []
    skipped = []
    for map_name, weather, seed in NEW_RUNS:
        if already_collected(args.data, map_name, weather, seed, min_frames):
            skipped.append(run_name(map_name, weather, seed))
        else:
            pending.append((map_name, weather, seed))

    total_frames = len(pending) * args.frames
    print(f"\n{'='*60}")
    print(f"  Multi-town CARLA Collection")
    print(f"{'='*60}")
    print(f"  Total runs planned   : {len(NEW_RUNS)}")
    print(f"  Already collected    : {len(skipped)}")
    print(f"  Runs to collect now  : {len(pending)}")
    print(f"  Frames per run       : {args.frames}")
    print(f"  NPCs / Pedestrians   : {args.npcs} / {args.pedestrians}")
    print(f"  Estimated new frames : ~{total_frames:,}")
    print(f"  Retries on failure   : {args.retries}")

    if skipped:
        print(f"\n  [already done]")
        for s in skipped:
            print(f"    {s}")

    if not pending:
        print("\n  All runs already collected. Nothing to do.")
        return

    print(f"\n  [to collect]")
    for i, (m, w, s) in enumerate(pending):
        marker = "  <-- start here" if i == args.start else ""
        print(f"    {i+1:2d}. {run_name(m, w, s)}{marker}")

    if args.dry_run:
        print("\n  [dry-run] Commands that would be executed:")
        for m, w, s in pending[args.start:]:
            cmd = build_command(args, m, w, s)
            print(f"\n  $ {' '.join(cmd)}")
        return

    print(f"\n  Starting from run {args.start + 1} of {len(pending)} ...")
    print(f"  CARLA server expected at {args.host}:{args.port}\n")

    success_count = 0
    fail_count    = 0
    prev_map      = None

    for i, (map_name, weather, seed) in enumerate(pending[args.start:], start=args.start):
        name = run_name(map_name, weather, seed)
        print(f"\n{'-'*60}")
        print(f"  Run {i+1}/{len(pending)}: {name}")
        print(f"{'-'*60}")

        # Pause based on whether the map is changing
        pause = map_change_pause(prev_map, map_name)
        if pause > 3.0:
            print(f"  Pausing {pause:.0f}s (map change: {prev_map} -> {map_name}) ...")
        time.sleep(pause)

        # Attempt with optional retries
        ok = False
        for attempt in range(1, args.retries + 2):   # +2 so retries=1 -> 2 total attempts
            ok = run_one(args, map_name, weather, seed, attempt)
            if ok:
                break
            # Data may have been fully written even if cleanup threw; skip retry if so
            if already_collected(args.data, map_name, weather, seed, min_frames):
                print(f"  [OK] {name} -- data complete despite non-zero exit (cleanup timeout)")
                ok = True
                break
            if attempt <= args.retries:
                print(f"  [FAIL] attempt {attempt} -- waiting {args.retry_wait}s before retry ...")
                time.sleep(args.retry_wait)

        if ok:
            print(f"  [OK] {name}")
            success_count += 1
            prev_map = map_name
        else:
            print(f"  [FAIL] {name}  --all {args.retries + 1} attempts failed, continuing.")
            fail_count += 1
            # Don't update prev_map --CARLA may be in a bad state for this map

    print(f"\n{'='*60}")
    print(f"  Batch collection complete.")
    print(f"  Success : {success_count}   Failed : {fail_count}")
    print(f"{'='*60}")

    if success_count > 0:
        print(f"\n  Next steps to retrain with expanded dataset:")
        print(f"    1. .venv/Scripts/python.exe scripts/prepare_dataset.py")
        print(f"    2. .venv/Scripts/python.exe scripts/extract_latents.py")
        print(f"    3. .venv/Scripts/python.exe autoencoder/train.py")
        print(f"    4. .venv/Scripts/python.exe diffusion/train.py")
        print(f"    5. .venv/Scripts/python.exe diffusion/evaluate.py")


if __name__ == "__main__":
    main()
