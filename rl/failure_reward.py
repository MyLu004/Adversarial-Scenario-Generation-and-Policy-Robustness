"""
rl/failure_reward.py
--------------------
Computes a scalar failure score ∈ [0,1] from a completed episode's trajectory.
Higher score = policy struggled more.

No CARLA imports — pure numpy/math.
"""

import sys
import json
import math
import numpy as np
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

RESULTS_JSON = REPO_ROOT / "data" / "injection_results.json"

# Component weights (must sum to 1.0)
W_COLLISION  = 0.5
W_PROXIMITY  = 0.3
W_COMFORT    = 0.1
W_PROGRESS   = 0.1

# Proximity threshold: 0 → 1 as min_npc_dist goes 10 → 0 metres
PROX_DIST_MAX = 10.0

# Estimated max distance a competent policy covers in MAX_TICKS ticks @ 20 Hz
# At ~8 m/s average, 200 ticks × 0.05 s/tick = 10 s → ~80 m
MAX_POSSIBLE_DIST = 80.0


def failure_score(trajectory: dict) -> float:
    """
    Compute a scalar failure score from one episode's trajectory dict.

    Expected keys (all optional with safe defaults):
        collision (bool)              : whether a collision occurred
        min_npc_distance (float)      : minimum distance to any NPC (metres)
        ego_positions (list[[x,y]])   : ego XY per tick
        ticks_completed (int)         : how many ticks ran
    """
    # ── Component 1: collision ────────────────────────────────────────────────
    c_collision = 1.0 if trajectory.get("collision", False) else 0.0

    # ── Component 2: proximity ────────────────────────────────────────────────
    min_d       = trajectory.get("min_npc_distance", -1.0)
    if min_d < 0:
        c_proximity = 0.0   # no NPCs in scene — no near-miss risk
    else:
        c_proximity = float(np.clip(1.0 - min_d / PROX_DIST_MAX, 0.0, 1.0))

    # ── Component 3: comfort (jerk magnitude) ─────────────────────────────────
    positions = trajectory.get("ego_positions", [])
    c_comfort = 0.0
    if len(positions) >= 3:
        pos = np.array(positions, dtype=np.float64)   # (T, 2)
        vel    = np.diff(pos, axis=0)                  # (T-1, 2) velocity proxy
        accel  = np.diff(vel, axis=0)                  # (T-2, 2) acceleration proxy
        jerk   = np.diff(accel, axis=0)                # (T-3, 2)
        jerk_mag = np.linalg.norm(jerk, axis=1)        # (T-3,)
        # Normalise: empirically ~10 m/s³ is uncomfortable; clamp to [0,1]
        c_comfort = float(np.clip(jerk_mag.mean() / 10.0, 0.0, 1.0))

    # ── Component 4: progress penalty ────────────────────────────────────────
    c_progress = 0.0
    if len(positions) >= 2:
        pos   = np.array(positions, dtype=np.float64)
        dists = np.linalg.norm(np.diff(pos, axis=0), axis=1)
        total_dist  = float(dists.sum())
        c_progress  = float(np.clip(1.0 - total_dist / MAX_POSSIBLE_DIST, 0.0, 1.0))

    score = (W_COLLISION * c_collision
             + W_PROXIMITY  * c_proximity
             + W_COMFORT    * c_comfort
             + W_PROGRESS   * c_progress)

    return float(np.clip(score, 0.0, 1.0))


def collect_episode_trajectories(results_json_path: str | Path = RESULTS_JSON) -> list:
    """
    Load injection_results.json, compute failure_score for each episode,
    and return the list with 'failure_score' added to each dict.
    """
    path = Path(results_json_path)
    if not path.exists():
        return []

    results = json.loads(path.read_text())
    for r in results:
        r["failure_score"] = failure_score(r)
    return results
