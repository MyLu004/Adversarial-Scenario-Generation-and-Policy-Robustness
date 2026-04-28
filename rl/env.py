"""
rl/env.py
---------
Gymnasium environment wrapping CARLA for the ego RL driving agent.

Observation : (910,) float32  — flattened (70, 13) token tensor, z-score normalised
Action      : Box(3,) float32 — [steer ∈ [-1,1], throttle ∈ [0,1], brake ∈ [0,1]]
Reward      : +speed_progress - 100*collision - 0.1*max(0, 2-min_npc_dist)
Termination : collision | ego leaves road
Truncation  : after 200 ticks
"""

import sys
import math
import time
import numpy as np
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import torch
import gymnasium as gym
from gymnasium import spaces

from autoencoder.model import SceneAutoencoder, CONTINUOUS_FIELDS, BINARY_FIELDS
from tokenizer.schema import (
    TOKEN_DIM, MAX_TOKENS, MAX_RANGE_M,
    X_NORM, Y_NORM, COS_YAW, SIN_YAW, SPEED_NORM,
    LENGTH_NORM, WIDTH_NORM, IS_EGO, IS_VEHICLE, IS_PEDESTRIAN, IS_LIGHT,
    OCCLUDED, LIGHT_STATE,
)
from scripts.inject_scenario import (
    load_autoencoder, decode_tokens_to_scene,
    spawn_npc_vehicles, spawn_pedestrians_scene,
    set_traffic_light_states, find_junction_spawn,
    STATS_PATH, CARLA_TIMEOUT, FIXED_DELTA, SETTLE_TICKS,
)

OBS_DIM      = MAX_TOKENS * TOKEN_DIM   # 70 * 13 = 910
MAX_TICKS    = 200
NPC_NEAR_MISS_DIST = 2.0                # metres — proximity penalty threshold
NEAR_MISS_SCALE    = 0.1


class CARLADriveEnv(gym.Env):
    """
    Single-agent CARLA driving environment.

    Each reset() samples a random generated latent, decodes it through the
    autoencoder, injects the scene into CARLA, and places the ego vehicle.
    step() applies a continuous 3-DoF action to the ego and ticks the world.

    Constructor args
    ----------------
    host        : CARLA server host (default "localhost")
    port        : CARLA server port (default 2000)
    map_name    : CARLA map to load (default "Town03")
    latents_path: path to .npy latent file to sample from
    device      : torch device for autoencoder inference
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        host:         str  = "localhost",
        port:         int  = 2000,
        map_name:     str  = "Town03",
        latents_path: str  = str(REPO_ROOT / "data" / "latents" / "generated.npy"),
        device:       str  = "cpu",
    ):
        super().__init__()

        self.host         = host
        self.port         = port
        self.map_name     = map_name
        self.device       = torch.device(device)
        self.latents_path = Path(latents_path)

        self.observation_space = spaces.Box(
            low=-10.0, high=10.0, shape=(OBS_DIM,), dtype=np.float32)
        self.action_space = spaces.Box(
            low=np.array([-1.0, 0.0, 0.0], dtype=np.float32),
            high=np.array([ 1.0, 1.0, 1.0], dtype=np.float32),
        )

        # Load autoencoder once — reused every reset()
        print(f"[CARLADriveEnv] Loading autoencoder ...")
        self.ae = load_autoencoder(self.device)

        # Load latents
        self.latents = np.load(str(self.latents_path)).astype(np.float32)
        print(f"[CARLADriveEnv] Loaded {len(self.latents)} latents from {self.latents_path}")

        # Episode state (must be set before _carla_init so nothing is overwritten)
        self._ego             = None
        self._spawned_ids     = []
        self._ctrl_ids        = []
        self._sensors         = []
        self._collision       = False
        self._tick            = 0
        self._junction_sp     = None   # set by _carla_init below
        self._modified_lights = []
        self._prev_ego_loc    = None

        # Connect to CARLA and pre-compute junction spawn
        self._carla_init()

    # ──────────────────────────────────────────────────────────────────────────
    #  CARLA connection
    # ──────────────────────────────────────────────────────────────────────────

    def _carla_init(self):
        import carla
        self._carla = carla
        print(f"[CARLADriveEnv] Connecting to CARLA at {self.host}:{self.port} ...")
        self._client = carla.Client(self.host, self.port)
        self._client.set_timeout(CARLA_TIMEOUT)

        world = self._client.get_world()
        current = world.get_map().name.split("/")[-1]
        if current != self.map_name:
            print(f"[CARLADriveEnv] Loading map {self.map_name} ...")
            world = self._client.load_world(self.map_name)
            time.sleep(3.0)

        self._world    = world
        self._cmap     = world.get_map()
        self._bp_lib   = world.get_blueprint_library()
        self._old_settings = world.get_settings()

        settings = world.get_settings()
        settings.synchronous_mode    = True
        settings.fixed_delta_seconds = FIXED_DELTA
        world.apply_settings(settings)

        # Pre-compute junction spawn (expensive — do once)
        spawn_pts = self._cmap.get_spawn_points()
        self._junction_sp = find_junction_spawn(self._cmap, spawn_pts)

        # Traffic Manager
        self._tm = self._client.get_trafficmanager(8000)
        self._tm.set_synchronous_mode(True)

        print("[CARLADriveEnv] CARLA ready.")

    # ──────────────────────────────────────────────────────────────────────────
    #  Observation builder
    # ──────────────────────────────────────────────────────────────────────────

    def _get_obs(self) -> np.ndarray:
        """Query current world state, build (70,13) token tensor, normalise, flatten."""
        # Rebuild token tensor from live world state around ego
        tokens = np.zeros((MAX_TOKENS, TOKEN_DIM), dtype=np.float32)
        ego_loc = self._ego.get_transform().location
        ego_xy  = (ego_loc.x, ego_loc.y)

        # Slot 0: ego
        ego_tf = self._ego.get_transform()
        ego_v  = self._ego.get_velocity()
        speed  = math.sqrt(ego_v.x**2 + ego_v.y**2 + ego_v.z**2)
        _fill_vehicle_obs(tokens[0], ego_tf, ego_xy, speed, is_ego=True)

        # Slots 1-19: nearby NPC vehicles
        all_actors = self._world.get_actors()
        vehicles   = [a for a in all_actors.filter("vehicle.*") if a.id != self._ego.id]
        vehicles.sort(key=lambda a: a.get_transform().location.distance(ego_loc))
        slot = 1
        for v in vehicles:
            if slot >= 20:
                break
            vt = v.get_transform()
            if vt.location.distance(ego_loc) > MAX_RANGE_M:
                break
            vv = v.get_velocity()
            _fill_vehicle_obs(tokens[slot], vt, ego_xy,
                              math.sqrt(vv.x**2 + vv.y**2 + vv.z**2), is_ego=False)
            slot += 1

        # Slots 20-49: pedestrians
        peds = list(all_actors.filter("walker.pedestrian.*"))
        peds.sort(key=lambda a: a.get_transform().location.distance(ego_loc))
        slot = 20
        for p in peds:
            if slot >= 50:
                break
            pt = p.get_transform()
            if pt.location.distance(ego_loc) > MAX_RANGE_M:
                break
            pv = p.get_velocity()
            _fill_ped_obs(tokens[slot], pt, ego_xy,
                          math.sqrt(pv.x**2 + pv.y**2 + pv.z**2))
            slot += 1

        # Slots 50-69: traffic lights
        lights = list(all_actors.filter("traffic.traffic_light*"))
        lights.sort(key=lambda a: a.get_transform().location.distance(ego_loc))
        slot = 50
        for l in lights:
            if slot >= 70:
                break
            lt = l.get_transform()
            if lt.location.distance(ego_loc) > MAX_RANGE_M:
                break
            _fill_light_obs(tokens[slot], lt, ego_xy, l.get_state())
            slot += 1

        # Z-score normalise continuous fields using AE norm buffers
        mean = self.ae.norm_mean.cpu().numpy()
        std  = self.ae.norm_std.cpu().numpy()
        tokens_norm = tokens.copy()
        for i in CONTINUOUS_FIELDS:
            tokens_norm[:, i] = (tokens[:, i] - mean[i]) / std[i]

        return tokens_norm.flatten().astype(np.float32)

    # ──────────────────────────────────────────────────────────────────────────
    #  Gym API
    # ──────────────────────────────────────────────────────────────────────────

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._cleanup_episode()

        # Sample and decode a random latent
        idx = self.np_random.integers(0, len(self.latents))
        z   = torch.from_numpy(self.latents[idx:idx+1]).to(self.device)  # (1,64)
        with torch.no_grad():
            raw = self.ae.decode(z)                                        # (1,70,13)
            tokens_out = raw.clone()
            cont  = torch.tensor(CONTINUOUS_FIELDS, device=self.device)
            b_idx = torch.tensor(BINARY_FIELDS,     device=self.device)
            tokens_out[:, :, cont]  = self.ae.denormalise(raw)[:, :, cont]
            tokens_out[:, :, b_idx] = torch.sigmoid(raw[:, :, b_idx])
        tokens_np = tokens_out[0].cpu().numpy()   # (70,13)

        scene = decode_tokens_to_scene(tokens_np)

        # Spawn ego
        spawn_pts = self._cmap.get_spawn_points()
        ego_sp    = self._junction_sp
        ego_yaw   = ego_sp.rotation.yaw
        if scene.get("ego"):
            ego_yaw = scene["ego"]["yaw_deg"]

        carla = self._carla
        ego_bp = self._bp_lib.filter("vehicle.tesla.model3")[0]
        ego_bp.set_attribute("role_name", "ego")
        self._ego = self._world.try_spawn_actor(
            ego_bp, carla.Transform(ego_sp.location, carla.Rotation(yaw=ego_yaw)))
        if self._ego is None:
            for sp in spawn_pts:
                self._ego = self._world.try_spawn_actor(
                    ego_bp, carla.Transform(sp.location, carla.Rotation(yaw=ego_yaw)))
                if self._ego:
                    break
        if self._ego is None:
            # Fallback: return zero obs and let training loop retry
            return np.zeros(OBS_DIM, dtype=np.float32), {"error": "ego_spawn_failed"}

        self._spawned_ids.append(self._ego.id)

        # Collision sensor
        col_bp = self._bp_lib.find("sensor.other.collision")
        col_s  = self._world.try_spawn_actor(
            col_bp, carla.Transform(), attach_to=self._ego)
        if col_s:
            col_s.listen(lambda _: setattr(self, "_collision", True))
            self._sensors.append(col_s)

        # NPCs
        npc_ids = spawn_npc_vehicles(
            self._world, self._cmap, self._bp_lib,
            self._ego.get_transform(), scene["vehicles"])
        self._spawned_ids.extend(npc_ids)

        # Pedestrians
        try:
            w_ids, wc_ids = spawn_pedestrians_scene(
                self._client, self._world, self._bp_lib,
                self._ego.get_transform(), self._cmap, scene["pedestrians"])
            self._spawned_ids.extend(w_ids)
            self._ctrl_ids.extend(wc_ids)
        except RuntimeError:
            pass

        # Traffic lights
        self._modified_lights = set_traffic_light_states(
            self._world, self._ego.get_transform(), scene["lights"])

        # Settle
        for _ in range(SETTLE_TICKS):
            try:
                self._world.tick()
            except RuntimeError:
                pass

        self._collision    = False
        self._tick         = 0
        self._prev_ego_loc = self._ego.get_transform().location

        obs = self._get_obs()
        return obs, {"scene_idx": int(idx)}

    def step(self, action: np.ndarray):
        carla = self._carla
        steer    = float(np.clip(action[0], -1.0,  1.0))
        throttle = float(np.clip(action[1],  0.0,  1.0))
        brake    = float(np.clip(action[2],  0.0,  1.0))

        ctrl = carla.VehicleControl(
            steer=steer, throttle=throttle, brake=brake,
            hand_brake=False, reverse=False)
        self._ego.apply_control(ctrl)

        try:
            self._world.tick()
        except RuntimeError:
            obs = np.zeros(OBS_DIM, dtype=np.float32)
            return obs, -100.0, True, False, {"tick_error": True}

        self._tick += 1

        # ── Reward ──────────────────────────────────────────────
        ego_loc   = self._ego.get_transform().location
        ego_v     = self._ego.get_velocity()
        speed     = math.sqrt(ego_v.x**2 + ego_v.y**2)

        # Forward progress: dot product of velocity with ego forward vector
        fwd       = self._ego.get_transform().get_forward_vector()
        progress  = ego_v.x * fwd.x + ego_v.y * fwd.y   # m/s forward

        reward = progress

        if self._collision:
            reward -= 100.0

        # Near-miss penalty
        all_actors = self._world.get_actors()
        min_dist   = float("inf")
        for a in list(all_actors.filter("vehicle.*")) + list(all_actors.filter("walker.*")):
            if a.id == self._ego.id:
                continue
            d = a.get_transform().location.distance(ego_loc)
            min_dist = min(min_dist, d)
        if min_dist < NPC_NEAR_MISS_DIST:
            reward -= NEAR_MISS_SCALE * (NPC_NEAR_MISS_DIST - min_dist)

        self._prev_ego_loc = ego_loc

        # ── Termination ─────────────────────────────────────────
        terminated = False
        if self._collision:
            terminated = True
        else:
            wp = self._cmap.get_waypoint(
                ego_loc, project_to_road=True,
                lane_type=carla.LaneType.Driving)
            if wp is None or ego_loc.distance(wp.transform.location) > 5.0:
                terminated = True   # off-road

        truncated = self._tick >= MAX_TICKS

        obs = self._get_obs()
        info = {
            "speed": speed,
            "collision": self._collision,
            "min_npc_dist": min_dist if min_dist < float("inf") else -1.0,
            "tick": self._tick,
        }
        return obs, float(reward), terminated, truncated, info

    def close(self):
        self._cleanup_episode()
        try:
            self._world.apply_settings(self._old_settings)
        except Exception:
            pass

    # ──────────────────────────────────────────────────────────────────────────
    #  Internal cleanup
    # ──────────────────────────────────────────────────────────────────────────

    def _cleanup_episode(self):
        for s in self._sensors:
            try:
                s.stop(); s.destroy()
            except Exception:
                pass
        self._sensors = []

        if self._ctrl_ids:
            try:
                self._client.apply_batch_sync(
                    [self._carla.command.DestroyActor(i) for i in self._ctrl_ids], False)
            except Exception:
                pass
        self._ctrl_ids = []

        if self._spawned_ids:
            try:
                self._client.apply_batch_sync(
                    [self._carla.command.DestroyActor(i) for i in self._spawned_ids], False)
            except Exception:
                pass
        self._spawned_ids = []

        for tl in self._modified_lights:
            try:
                tl.freeze(False)
            except Exception:
                pass
        self._modified_lights = []

        self._ego       = None
        self._collision = False
        self._tick      = 0


# ─────────────────────────────────────────────────────────────────────────────
#  Token-filling helpers (live CARLA state → token vector)
# ─────────────────────────────────────────────────────────────────────────────

def _fill_vehicle_obs(vec, transform, ego_xy, speed, is_ego):
    loc = transform.location
    vec[X_NORM]    = (loc.x - ego_xy[0]) / MAX_RANGE_M
    vec[Y_NORM]    = (loc.y - ego_xy[1]) / MAX_RANGE_M
    yaw_r          = math.radians(transform.rotation.yaw)
    vec[COS_YAW]   = math.cos(yaw_r)
    vec[SIN_YAW]   = math.sin(yaw_r)
    vec[SPEED_NORM] = min(speed / 30.0, 1.0)
    vec[LENGTH_NORM] = 0.0
    vec[WIDTH_NORM]  = 0.0
    vec[IS_EGO]      = 1.0 if is_ego else 0.0
    vec[IS_VEHICLE]  = 1.0


def _fill_ped_obs(vec, transform, ego_xy, speed):
    loc = transform.location
    vec[X_NORM]      = (loc.x - ego_xy[0]) / MAX_RANGE_M
    vec[Y_NORM]      = (loc.y - ego_xy[1]) / MAX_RANGE_M
    yaw_r            = math.radians(transform.rotation.yaw)
    vec[COS_YAW]     = math.cos(yaw_r)
    vec[SIN_YAW]     = math.sin(yaw_r)
    vec[SPEED_NORM]  = min(speed / 30.0, 1.0)
    vec[IS_PEDESTRIAN] = 1.0


def _fill_light_obs(vec, transform, ego_xy, state):
    import carla
    loc = transform.location
    vec[X_NORM]   = (loc.x - ego_xy[0]) / MAX_RANGE_M
    vec[Y_NORM]   = (loc.y - ego_xy[1]) / MAX_RANGE_M
    vec[IS_LIGHT] = 1.0
    if   state == carla.TrafficLightState.Red:    vec[LIGHT_STATE] = -1.0
    elif state == carla.TrafficLightState.Green:  vec[LIGHT_STATE] =  1.0
    else:                                          vec[LIGHT_STATE] =  0.0
