"""
scene_tokenizer.py
------------------
Converts Phase-1 annotation JSON files into fixed-size token tensors.

Main class: SceneTokenizer
  tokenize_frame(ann)   -> (tokens, mask)        single frame
  tokenize_run(run_dir) -> (tokens, masks, meta)  all frames in a run
  decode_frame(tokens, mask, ego_world_xy)        token tensor -> dict (debug)

Requires only numpy (no PyTorch dependency).
"""

import json
import math
import numpy as np
from pathlib import Path
from typing import Optional

from .schema import (
    TOKEN_DIM, MAX_TOKENS,
    MAX_VEHICLES, MAX_PEDESTRIANS, MAX_LIGHTS,
    VEHICLE_START, VEHICLE_END,
    PEDESTRIAN_START, PEDESTRIAN_END,
    LIGHT_START, LIGHT_END,
    MAX_RANGE_M, MAX_SPEED_MPS, MAX_LENGTH_M, MAX_WIDTH_M,
    X_NORM, Y_NORM, COS_YAW, SIN_YAW, SPEED_NORM,
    LENGTH_NORM, WIDTH_NORM,
    IS_EGO, IS_VEHICLE, IS_PEDESTRIAN, IS_LIGHT,
    OCCLUDED, LIGHT_STATE,
    LIGHT_STATE_MAP, FIELD_NAMES,
)


# ─────────────────────────────────────────────────────────────
#  Internal helpers
# ─────────────────────────────────────────────────────────────

def _dist2d(loc: dict, ref_xy: tuple) -> float:
    return math.sqrt((loc["x"] - ref_xy[0])**2 + (loc["y"] - ref_xy[1])**2)


def _yaw_to_sincos(yaw_deg: float):
    r = math.radians(yaw_deg)
    return math.cos(r), math.sin(r)


def _fill_vehicle(vec: np.ndarray, agent: dict, ego_xy: tuple, is_ego: bool):
    loc = agent["location"]
    vec[X_NORM]   = (loc["x"] - ego_xy[0]) / MAX_RANGE_M
    vec[Y_NORM]   = (loc["y"] - ego_xy[1]) / MAX_RANGE_M
    c, s          = _yaw_to_sincos(agent["rotation"]["yaw"])
    vec[COS_YAW]  = c
    vec[SIN_YAW]  = s
    vec[SPEED_NORM]  = min(agent["speed_mps"] / MAX_SPEED_MPS, 1.0)
    bb = agent["bbox_extent"]
    vec[LENGTH_NORM] = min(bb["x"] * 2.0 / MAX_LENGTH_M, 1.0)
    vec[WIDTH_NORM]  = min(bb["y"] * 2.0 / MAX_WIDTH_M,  1.0)
    vec[IS_EGO]      = 1.0 if is_ego else 0.0
    vec[IS_VEHICLE]  = 1.0
    vec[OCCLUDED]    = 1.0 if agent.get("occluded") else 0.0
    vec[LIGHT_STATE] = 0.0


def _fill_pedestrian(vec: np.ndarray, agent: dict, ego_xy: tuple):
    loc = agent["location"]
    vec[X_NORM]   = (loc["x"] - ego_xy[0]) / MAX_RANGE_M
    vec[Y_NORM]   = (loc["y"] - ego_xy[1]) / MAX_RANGE_M
    c, s          = _yaw_to_sincos(agent["rotation"]["yaw"])
    vec[COS_YAW]  = c
    vec[SIN_YAW]  = s
    vec[SPEED_NORM]   = min(agent["speed_mps"] / MAX_SPEED_MPS, 1.0)
    vec[LENGTH_NORM]  = 0.4 / MAX_LENGTH_M   # typical shoulder width
    vec[WIDTH_NORM]   = 0.4 / MAX_WIDTH_M
    vec[IS_PEDESTRIAN] = 1.0
    vec[OCCLUDED]     = 1.0 if agent.get("occluded") else 0.0
    vec[LIGHT_STATE]  = 0.0


def _fill_light(vec: np.ndarray, light: dict, ego_xy: tuple):
    loc = light["location"]
    vec[X_NORM]      = (loc["x"] - ego_xy[0]) / MAX_RANGE_M
    vec[Y_NORM]      = (loc["y"] - ego_xy[1]) / MAX_RANGE_M
    vec[IS_LIGHT]    = 1.0
    vec[LIGHT_STATE] = LIGHT_STATE_MAP.get(light.get("state", "Unknown"), 0.0)
    # cos/sin yaw, speed, bbox all stay 0 for lights


# ─────────────────────────────────────────────────────────────
#  SceneTokenizer
# ─────────────────────────────────────────────────────────────

class SceneTokenizer:
    """
    Converts annotation dicts (from Phase-1 data collection) into
    fixed-size numpy arrays suitable for feeding into the autoencoder
    and diffusion model.

    Output shapes per frame:
        tokens : (MAX_TOKENS, TOKEN_DIM)   float32
        mask   : (MAX_TOKENS,)             bool
            True  = real token
            False = padding (ignore in attention / loss)
    """

    def tokenize_frame(
        self,
        ann: dict,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Tokenize one annotation dict loaded from annotations/XXXXXX.json.
        Returns (tokens, mask).
        """
        tokens = np.zeros((MAX_TOKENS, TOKEN_DIM), dtype=np.float32)
        mask   = np.zeros(MAX_TOKENS,              dtype=bool)

        # ── Locate ego ───────────────────────────────────────────
        ego_id  = ann["ego_id"]
        ego_xy  = None
        ego_rec = None
        for v in ann.get("vehicles", []):
            if v["id"] == ego_id:
                ego_xy  = (v["location"]["x"], v["location"]["y"])
                ego_rec = v
                break

        if ego_xy is None:
            return tokens, mask   # no ego found — return empty

        # ── Slot 0: Ego ──────────────────────────────────────────
        _fill_vehicle(tokens[0], ego_rec, ego_xy, is_ego=True)
        mask[0] = True

        # ── Slots 1-19: NPC vehicles sorted by distance ──────────
        npcs = [v for v in ann.get("vehicles", []) if v["id"] != ego_id]
        npcs.sort(key=lambda v: _dist2d(v["location"], ego_xy))

        slot = VEHICLE_START + 1
        for v in npcs:
            if slot >= VEHICLE_END:
                break
            if _dist2d(v["location"], ego_xy) > MAX_RANGE_M:
                break   # already sorted, rest are farther
            _fill_vehicle(tokens[slot], v, ego_xy, is_ego=False)
            mask[slot] = True
            slot += 1

        # ── Slots 20-49: Pedestrians sorted by distance ──────────
        peds = list(ann.get("pedestrians", []))
        peds.sort(key=lambda p: _dist2d(p["location"], ego_xy))

        slot = PEDESTRIAN_START
        for p in peds:
            if slot >= PEDESTRIAN_END:
                break
            if _dist2d(p["location"], ego_xy) > MAX_RANGE_M:
                break
            _fill_pedestrian(tokens[slot], p, ego_xy)
            mask[slot] = True
            slot += 1

        # ── Slots 50-69: Traffic lights sorted by distance ───────
        lights = list(ann.get("traffic_lights", []))
        lights.sort(key=lambda l: _dist2d(l["location"], ego_xy))

        slot = LIGHT_START
        for l in lights:
            if slot >= LIGHT_END:
                break
            if _dist2d(l["location"], ego_xy) > MAX_RANGE_M:
                break
            _fill_light(tokens[slot], l, ego_xy)
            mask[slot] = True
            slot += 1

        return tokens, mask

    # ─────────────────────────────────────────────────────────
    def tokenize_run(
        self,
        run_dir: str | Path,
    ) -> tuple[np.ndarray, np.ndarray, list]:
        """
        Tokenize every frame in a run directory.

        Returns:
            tokens : (T, MAX_TOKENS, TOKEN_DIM)  float32
            masks  : (T, MAX_TOKENS)              bool
            meta   : list of dicts with per-frame metadata
                     (frame index, ego world xy, weather preset)
        """
        run_dir   = Path(run_dir)
        ann_files = sorted((run_dir / "annotations").glob("*.json"))

        if not ann_files:
            raise FileNotFoundError(f"No annotation JSONs in {run_dir}/annotations/")

        all_tokens, all_masks, all_meta = [], [], []

        for f in ann_files:
            ann = json.loads(f.read_text())
            tok, msk = self.tokenize_frame(ann)
            all_tokens.append(tok)
            all_masks.append(msk)

            # Store ego world position so tokens can be decoded back
            ego_xy = (0.0, 0.0)
            for v in ann.get("vehicles", []):
                if v["id"] == ann["ego_id"]:
                    ego_xy = (v["location"]["x"], v["location"]["y"])
                    break

            all_meta.append({
                "frame":   ann["frame"],
                "ego_x":   ego_xy[0],
                "ego_y":   ego_xy[1],
                "weather": ann.get("weather", {}).get("preset", "unknown"),
                "run":     run_dir.name,
            })

        tokens = np.stack(all_tokens, axis=0)   # (T, MAX_TOKENS, TOKEN_DIM)
        masks  = np.stack(all_masks,  axis=0)   # (T, MAX_TOKENS)
        return tokens, masks, all_meta

    # ─────────────────────────────────────────────────────────
    def decode_frame(
        self,
        tokens: np.ndarray,
        mask:   np.ndarray,
        ego_world_xy: tuple = (0.0, 0.0),
    ) -> dict:
        """
        Inverse of tokenize_frame — converts token tensor back to a
        human-readable dict.  Useful for debugging and visualization.

        ego_world_xy: absolute world position of ego (from meta).
        """
        agents = []
        for i in range(MAX_TOKENS):
            if not mask[i]:
                continue
            v = tokens[i]
            ax = v[X_NORM] * MAX_RANGE_M + ego_world_xy[0]
            ay = v[Y_NORM] * MAX_RANGE_M + ego_world_xy[1]
            yaw = math.degrees(math.atan2(v[SIN_YAW], v[COS_YAW]))

            if v[IS_LIGHT] > 0.5:
                state_val = v[LIGHT_STATE]
                if   state_val < -0.5: state = "Red"
                elif state_val >  0.5: state = "Green"
                else:                  state = "Yellow"
                agents.append({"slot": i, "type": "light",
                                "x": ax, "y": ay, "state": state})
            elif v[IS_PEDESTRIAN] > 0.5:
                agents.append({"slot": i, "type": "pedestrian",
                                "x": ax, "y": ay, "yaw": yaw,
                                "speed": v[SPEED_NORM] * MAX_SPEED_MPS,
                                "occluded": bool(v[OCCLUDED] > 0.5)})
            else:
                role = "ego" if v[IS_EGO] > 0.5 else "vehicle"
                agents.append({"slot": i, "type": role,
                                "x": ax, "y": ay, "yaw": yaw,
                                "speed": v[SPEED_NORM] * MAX_SPEED_MPS,
                                "length": v[LENGTH_NORM] * MAX_LENGTH_M,
                                "width":  v[WIDTH_NORM]  * MAX_WIDTH_M,
                                "occluded": bool(v[OCCLUDED] > 0.5)})
        return {"agents": agents, "n_tokens": int(mask.sum())}

    # ─────────────────────────────────────────────────────────
    def stats(self, tokens: np.ndarray, masks: np.ndarray) -> dict:
        """
        Compute per-field mean and std over a tokenized dataset.
        tokens: (T, MAX_TOKENS, TOKEN_DIM)
        masks:  (T, MAX_TOKENS)
        Returns dict {field_name: {"mean": float, "std": float}}.
        """
        flat_tokens = tokens.reshape(-1, TOKEN_DIM)   # (T*MAX_TOKENS, TOKEN_DIM)
        flat_mask   = masks.reshape(-1)               # (T*MAX_TOKENS,)
        valid = flat_tokens[flat_mask]                # (N_valid, TOKEN_DIM)

        result = {}
        for i, name in enumerate(FIELD_NAMES):
            result[name] = {
                "mean": float(valid[:, i].mean()),
                "std":  float(valid[:, i].std()),
                "min":  float(valid[:, i].min()),
                "max":  float(valid[:, i].max()),
            }
        return result
