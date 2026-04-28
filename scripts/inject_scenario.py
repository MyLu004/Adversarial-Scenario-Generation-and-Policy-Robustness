"""
inject_scenario.py
------------------
Phase 3 bridge: decodes diffusion-generated latents through the autoencoder
and reconstructs each scene in CARLA for policy evaluation.

For each generated scene:
  1. Spawn ego vehicle at a road spawn point using the token's yaw heading
  2. Spawn NPC vehicles at token-decoded positions relative to ego
  3. Match and override nearest CARLA traffic lights to token states
  4. Spawn pedestrians at token-decoded positions
  5. Run N ticks (ego on autopilot — replace with RL policy for Phase 3 loop)
  6. Record collision events, min NPC distance, ticks completed
  7. Save per-scene outcomes to data/injection_results.json

Usage:
  .venv/Scripts/python.exe scripts/inject_scenario.py
  .venv/Scripts/python.exe scripts/inject_scenario.py --n-scenes 10 --ticks 150
  .venv/Scripts/python.exe scripts/inject_scenario.py --dry-run     # no CARLA needed
  .venv/Scripts/python.exe scripts/inject_scenario.py --map Town05 --scene-idx 7
"""

import sys
import json
import math
import time
import argparse
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch

from autoencoder.model import SceneAutoencoder, CONTINUOUS_FIELDS, BINARY_FIELDS
from tokenizer.schema import (
    TOKEN_DIM, MAX_TOKENS,
    VEHICLE_START, VEHICLE_END,
    PEDESTRIAN_START, PEDESTRIAN_END,
    LIGHT_START, LIGHT_END,
    MAX_RANGE_M, MAX_SPEED_MPS, MAX_LENGTH_M, MAX_WIDTH_M,
    X_NORM, Y_NORM, COS_YAW, SIN_YAW, SPEED_NORM,
    LENGTH_NORM, WIDTH_NORM,
    IS_EGO, IS_VEHICLE, IS_PEDESTRIAN, IS_LIGHT,
    OCCLUDED, LIGHT_STATE,
)

# ── Paths ──────────────────────────────────────────────────────────────────────
CKPT_AE        = REPO_ROOT / "checkpoints" / "autoencoder_best.pt"
STATS_PATH     = REPO_ROOT / "data" / "stats.json"
GENERATED_NPY  = REPO_ROOT / "data" / "latents" / "generated.npy"
RESULTS_JSON   = REPO_ROOT / "data" / "injection_results.json"

# ── CARLA defaults ─────────────────────────────────────────────────────────────
CARLA_HOST      = "localhost"
CARLA_PORT      = 2000
CARLA_TIMEOUT   = 30.0
FIXED_DELTA     = 0.05          # 20 Hz simulation
SETTLE_TICKS    = 20            # ticks before recording starts (let physics settle)
LIGHT_MATCH_RADIUS = 40.0       # max distance (m) to match a token light → CARLA light

# Token validity thresholds (post-sigmoid, so values are in [0,1])
TYPE_THRESHOLD  = 0.5
POS_BOUND       = 1.0           # |x_norm|, |y_norm| must be ≤ this


# ─────────────────────────────────────────────────────────────────────────────
#  Autoencoder loading
# ─────────────────────────────────────────────────────────────────────────────

def load_autoencoder(device: torch.device) -> SceneAutoencoder:
    ckpt      = torch.load(str(CKPT_AE), map_location=device)
    cfg       = ckpt.get("model_cfg", {})
    model     = SceneAutoencoder(
        stats_path   = STATS_PATH,
        d_model      = cfg.get("d_model",      32),
        n_heads      = 4,
        n_enc_layers = cfg.get("n_enc_layers", 2),
        n_dec_layers = cfg.get("n_dec_layers", 2),
        latent_dim   = cfg.get("latent_dim",   64),
        dropout      = 0.0,
    )
    state_key = "model_state_dict" if "model_state_dict" in ckpt else "model"
    model.load_state_dict(ckpt[state_key])
    model.to(device).eval()
    return model


# ─────────────────────────────────────────────────────────────────────────────
#  Token decoding
# ─────────────────────────────────────────────────────────────────────────────

def decode_tokens_to_scene(tokens: np.ndarray) -> dict:
    """
    Convert a (MAX_TOKENS, TOKEN_DIM) float32 array into a structured scene dict.

    Since generated tokens have no explicit mask, validity is inferred from
    the type flag values (after sigmoid in the autoencoder's reconstruct path).

    Returns:
        {
          "ego":        {"yaw_deg", "speed"},
          "vehicles":   [{"x_rel", "y_rel", "yaw_deg", "speed", "length", "width"}],
          "pedestrians":[{"x_rel", "y_rel", "yaw_deg", "speed"}],
          "lights":     [{"x_rel", "y_rel", "state"}],   # state: "Red"/"Yellow"/"Green"
        }
    """
    scene = {"ego": None, "vehicles": [], "pedestrians": [], "lights": []}

    for i in range(MAX_TOKENS):
        tok    = tokens[i]
        x_norm = float(tok[X_NORM])
        y_norm = float(tok[Y_NORM])

        # Skip if position is out of normalisation range (padding / garbage)
        if abs(x_norm) > POS_BOUND or abs(y_norm) > POS_BOUND:
            continue

        x_rel   = x_norm * MAX_RANGE_M
        y_rel   = y_norm * MAX_RANGE_M
        yaw_deg = math.degrees(math.atan2(float(tok[SIN_YAW]), float(tok[COS_YAW])))
        speed   = float(tok[SPEED_NORM]) * MAX_SPEED_MPS

        # Use slot range as the primary type; flag value as the validity check.
        # This prevents noisy generated flags from mis-categorising actors
        # (e.g. a ped slot with is_vehicle=0.6 being counted as an NPC vehicle).
        if i == 0:
            # Slot 0 is always ego
            if float(tok[IS_VEHICLE]) > TYPE_THRESHOLD:
                scene["ego"] = {"yaw_deg": yaw_deg, "speed": min(max(speed, 0.0), MAX_SPEED_MPS)}

        elif VEHICLE_START < i < VEHICLE_END:
            # Slots 1-19: NPC vehicles
            if float(tok[IS_VEHICLE]) > TYPE_THRESHOLD:
                length = float(tok[LENGTH_NORM]) * MAX_LENGTH_M
                width  = float(tok[WIDTH_NORM])  * MAX_WIDTH_M
                scene["vehicles"].append({
                    "x_rel":   x_rel,
                    "y_rel":   y_rel,
                    "yaw_deg": yaw_deg,
                    "speed":   min(max(speed, 0.0), MAX_SPEED_MPS),
                    "length":  max(length, 1.0),
                    "width":   max(width,  0.5),
                })

        elif PEDESTRIAN_START <= i < PEDESTRIAN_END:
            # Slots 20-49: pedestrians
            if float(tok[IS_PEDESTRIAN]) > TYPE_THRESHOLD:
                scene["pedestrians"].append({
                    "x_rel":   x_rel,
                    "y_rel":   y_rel,
                    "yaw_deg": yaw_deg,
                    "speed":   min(max(speed, 0.0), MAX_SPEED_MPS),
                })

        elif LIGHT_START <= i < LIGHT_END:
            # Slots 50-69: traffic lights
            if float(tok[IS_LIGHT]) > TYPE_THRESHOLD:
                state_val = float(tok[LIGHT_STATE])
                if   state_val < -0.5: state = "Red"
                elif state_val >  0.5: state = "Green"
                else:                  state = "Yellow"
                scene["lights"].append({"x_rel": x_rel, "y_rel": y_rel,
                                        "state": state})

    return scene


def print_scene_summary(idx: int, scene: dict):
    print(f"\n  Scene {idx:03d}:")
    ego = scene["ego"]
    if ego:
        print(f"    Ego    : yaw={ego['yaw_deg']:.1f}°  speed={ego['speed']:.1f}m/s")
    print(f"    NPC vehicles  : {len(scene['vehicles'])}")
    print(f"    Pedestrians   : {len(scene['pedestrians'])}")
    print(f"    Traffic lights: {len(scene['lights'])}")
    for lt in scene["lights"]:
        print(f"      light @ ({lt['x_rel']:+.1f}, {lt['y_rel']:+.1f})m  → {lt['state']}")


# ─────────────────────────────────────────────────────────────────────────────
#  CARLA helpers
# ─────────────────────────────────────────────────────────────────────────────

def get_road_z(carla_map, world_x: float, world_y: float,
               fallback_z: float = 0.5) -> float:
    """
    Project (world_x, world_y) onto the nearest driving lane and return its z.
    Falls back to fallback_z if no waypoint is found.
    """
    import carla
    wp = carla_map.get_waypoint(
        carla.Location(x=world_x, y=world_y, z=0.0),
        project_to_road=True,
        lane_type=carla.LaneType.Driving,
    )
    return (wp.transform.location.z + 0.5) if wp else fallback_z


def find_junction_spawn(carla_map, spawn_points, search_radius: float = 200.0):
    """
    Return the spawn point nearest to any junction, mirroring data collection.
    Falls back to spawn_points[0] if no junction is found.
    """
    import carla
    waypoints = carla_map.generate_waypoints(10.0)
    junction_locs = [wp.transform.location for wp in waypoints if wp.is_junction]

    if not junction_locs:
        return spawn_points[0]

    best_sp   = spawn_points[0]
    best_dist = float("inf")
    for sp in spawn_points:
        for jloc in junction_locs:
            d = sp.location.distance(jloc)
            if d < best_dist and d < search_radius:
                best_dist = d
                best_sp   = sp
    return best_sp


def spawn_npc_vehicles(world, carla_map, bp_lib, ego_transform, vehicles: list):
    """
    Spawn NPC vehicles from decoded scene positions.
    Returns list of spawned actor IDs.
    """
    import carla
    actor_ids = []

    # Prefer car blueprints (exclude bikes/motorcycles for physical stability)
    car_bps = [
        bp for bp in bp_lib.filter("vehicle.*")
        if int(bp.get_attribute("number_of_wheels").as_int()) == 4
    ]
    if not car_bps:
        car_bps = list(bp_lib.filter("vehicle.*"))

    ego_loc = ego_transform.location

    for v in vehicles:
        world_x = ego_loc.x + v["x_rel"]
        world_y = ego_loc.y + v["y_rel"]
        world_z = get_road_z(carla_map, world_x, world_y, fallback_z=ego_loc.z + 0.3)

        transform = carla.Transform(
            carla.Location(x=world_x, y=world_y, z=world_z),
            carla.Rotation(yaw=v["yaw_deg"]),
        )

        bp = car_bps[len(actor_ids) % len(car_bps)]
        bp.set_attribute("role_name", "npc_injected")

        actor = world.try_spawn_actor(bp, transform)
        if actor is None:
            print(f"  [spawn] NPC {len(actor_ids)+1} failed (collision or off-road) — skipped")
            continue

        # Set initial velocity matching the token speed
        if v["speed"] > 0.1:
            yaw_rad = math.radians(v["yaw_deg"])
            vel = carla.Vector3D(
                x=v["speed"] * math.cos(yaw_rad),
                y=v["speed"] * math.sin(yaw_rad),
                z=0.0,
            )
            actor.set_target_velocity(vel)

        actor_ids.append(actor.id)

    return actor_ids


def spawn_pedestrians_scene(client, world, bp_lib, ego_transform,
                             carla_map, pedestrians: list):
    """
    Spawn pedestrians from decoded scene positions with AI controllers.
    Returns (walker_ids, controller_ids).
    """
    import carla
    if not pedestrians:
        return [], []

    walker_bps = list(bp_lib.filter("walker.pedestrian.*"))
    if not walker_bps:
        return [], []

    ego_loc = ego_transform.location
    batch   = []

    for p in pedestrians:
        world_x = ego_loc.x + p["x_rel"]
        world_y = ego_loc.y + p["y_rel"]
        # Pedestrians can be on sidewalks; use road z + small offset
        world_z = get_road_z(carla_map, world_x, world_y, fallback_z=ego_loc.z + 0.1)

        transform = carla.Transform(
            carla.Location(x=world_x, y=world_y, z=world_z + 0.1),
            carla.Rotation(yaw=p["yaw_deg"]),
        )
        bp = walker_bps[len(batch) % len(walker_bps)]
        if bp.has_attribute("is_invincible"):
            bp.set_attribute("is_invincible", "false")

        batch.append(carla.command.SpawnActor(bp, transform))

    if not batch:
        return [], []

    # Spawn without ticking — the caller owns the tick schedule in sync mode.
    # apply_batch_sync(..., True) would trigger a tick here and can throw if any
    # walker lands at an invalid position and enters a broken physics state.
    results    = client.apply_batch_sync(batch, False)
    walker_ids = [r.actor_id for r in results if not r.error]

    if not walker_ids:
        return [], []

    # Query alive walkers without ticking (reads current registry state)
    alive_set  = {a.id for a in world.get_actors(walker_ids)}
    walker_ids = [wid for wid in walker_ids if wid in alive_set]

    if not walker_ids:
        return [], []

    # Attach AI controllers (no tick — caller ticks during SETTLE_TICKS)
    ctrl_bp    = bp_lib.find("controller.ai.walker")
    ctrl_batch = [
        carla.command.SpawnActor(ctrl_bp, carla.Transform(), wid)
        for wid in walker_ids
    ]
    try:
        ctrl_results = client.apply_batch_sync(ctrl_batch, False)
    except RuntimeError:
        return walker_ids, []
    ctrl_ids = [r.actor_id for r in ctrl_results if not r.error]

    # Start controllers — they activate on the next world.tick() by the caller
    controllers = world.get_actors(ctrl_ids)
    for ctrl, p in zip(controllers, pedestrians):
        try:
            ctrl.start()
            dest = world.get_random_location_from_navigation()
            if dest:
                ctrl.go_to_location(dest)
            ctrl.set_max_speed(min(max(p["speed"], 0.8), 3.0))
        except RuntimeError:
            continue   # walker died between alive check and controller start

    return walker_ids, ctrl_ids


def set_traffic_light_states(world, ego_transform, lights: list):
    """
    Match each decoded light token to the nearest CARLA traffic light within
    LIGHT_MATCH_RADIUS and freeze it to the decoded state.
    Returns list of modified light actors (for later unfreeze).
    """
    import carla
    all_lights = list(world.get_actors().filter("traffic.traffic_light"))
    if not all_lights or not lights:
        return []

    state_map = {
        "Red":    carla.TrafficLightState.Red,
        "Yellow": carla.TrafficLightState.Yellow,
        "Green":  carla.TrafficLightState.Green,
    }

    ego_loc   = ego_transform.location
    modified  = []

    for lt in lights:
        world_x = ego_loc.x + lt["x_rel"]
        world_y = ego_loc.y + lt["y_rel"]

        # Find nearest CARLA traffic light
        best      = None
        best_dist = float("inf")
        for tl in all_lights:
            loc = tl.get_transform().location
            d   = math.sqrt((loc.x - world_x) ** 2 + (loc.y - world_y) ** 2)
            if d < best_dist:
                best_dist = d
                best = tl

        if best is not None and best_dist < LIGHT_MATCH_RADIUS:
            carla_state = state_map.get(lt["state"], carla.TrafficLightState.Red)
            best.set_state(carla_state)
            best.freeze(True)
            modified.append(best)

    return modified


# ─────────────────────────────────────────────────────────────────────────────
#  Episode runner
# ─────────────────────────────────────────────────────────────────────────────

def run_episode(client, world, carla_map, bp_lib, scene: dict,
                ticks: int, scene_idx: int,
                cached_junction_sp=None) -> dict:
    """
    Inject one decoded scene into CARLA and run for `ticks` steps.

    Returns a result dict:
        scene_idx, spawned_npcs, spawned_peds, lights_set,
        collision, min_npc_distance, ticks_completed,
        ego_start_xy, ego_end_xy
    """
    import carla
    spawned_ids  = []
    ctrl_ids     = []
    sensors      = []
    modified_lights = []

    result = {
        "scene_idx":        scene_idx,
        "spawned_npcs":     0,
        "spawned_peds":     0,
        "lights_set":       0,
        "collision":        False,
        "min_npc_distance": float("inf"),
        "ticks_completed":  0,
        "ego_start_xy":     [0.0, 0.0],
        "ego_end_xy":       [0.0, 0.0],
    }

    try:
        spawn_points = carla_map.get_spawn_points()
        if not spawn_points:
            print(f"  [WARN] No spawn points on map — skipping scene {scene_idx}")
            return result

        # ── Choose ego spawn point near a junction ────────────────────────────
        # ── Pre-episode cleanup: remove any actors left by a previous crash ──────
        # A failed episode may leave injected NPCs in the world if the finally
        # block was interrupted. Destroy them now so spawn points are free.
        leftover = list(world.get_actors().filter("vehicle.*")) + \
                   list(world.get_actors().filter("walker.pedestrian.*"))
        leftover_ids = [a.id for a in leftover
                        if a.attributes.get("role_name") in ("npc_injected", "ego")]
        if leftover_ids:
            client.apply_batch_sync(
                [carla.command.DestroyActor(aid) for aid in leftover_ids], False)
            print(f"  [cleanup] removed {len(leftover_ids)} leftover actor(s)")
            # Do NOT tick here — ticking with broken leftover actors can crash
            # the CARLA server. The destructions are flushed by SETTLE_TICKS.
            # Ego spawn retries all spawn points, so blocking is handled.

        if cached_junction_sp is not None:
            ego_sp = cached_junction_sp
        else:
            print("  Finding junction spawn point ...", flush=True)
            ego_sp = find_junction_spawn(carla_map, spawn_points)
        print(f"  Ego spawn point: ({ego_sp.location.x:.1f}, {ego_sp.location.y:.1f})",
              flush=True)

        # Override yaw from token if ego field is present
        ego_yaw = ego_sp.rotation.yaw
        if scene.get("ego") and scene["ego"] is not None:
            ego_yaw = scene["ego"]["yaw_deg"]

        # ── Spawn ego — try preferred spawn point, then walk through all others ─
        ego_bp = bp_lib.filter("vehicle.tesla.model3")[0]
        ego_bp.set_attribute("role_name", "ego")
        ego = world.try_spawn_actor(
            ego_bp,
            carla.Transform(ego_sp.location, carla.Rotation(yaw=ego_yaw)),
        )
        if ego is None:
            for sp in spawn_points:
                ego = world.try_spawn_actor(
                    ego_bp,
                    carla.Transform(sp.location, carla.Rotation(yaw=ego_yaw)),
                )
                if ego:
                    break
        if ego is None:
            print(f"  [WARN] Could not spawn ego — all spawn points occupied, skipping scene {scene_idx}")
            return result
        spawned_ids.append(ego.id)

        result["ego_start_xy"] = [ego.get_transform().location.x,
                                   ego.get_transform().location.y]

        # ── Set ego on autopilot ──────────────────────────────────────────────
        # TODO Phase 3: replace with RL policy step() call here
        tm = client.get_trafficmanager(8000)
        tm.set_synchronous_mode(True)
        ego.set_autopilot(True, tm.get_port())
        print(f"  Autopilot set (TM port {tm.get_port()})", flush=True)

        # ── Attach collision sensor ───────────────────────────────────────────
        print("  Spawning collision sensor ...", flush=True)
        collision_events = []
        col_bp     = bp_lib.find("sensor.other.collision")
        col_sensor = world.try_spawn_actor(col_bp, carla.Transform(), attach_to=ego)
        if col_sensor is None:
            print("  [WARN] Collision sensor failed to spawn — continuing without it",
                  flush=True)
        else:
            col_sensor.listen(lambda e: collision_events.append(e.frame))
            sensors.append(col_sensor)
        print("  Collision sensor done", flush=True)

        # ── Spawn NPCs ────────────────────────────────────────────────────────
        print(f"  Spawning {len(scene['vehicles'])} NPC vehicle(s) ...", flush=True)
        npc_ids = spawn_npc_vehicles(
            world, carla_map, bp_lib, ego.get_transform(), scene["vehicles"])
        spawned_ids.extend(npc_ids)
        result["spawned_npcs"] = len(npc_ids)
        print(f"  {len(npc_ids)} NPC(s) spawned", flush=True)

        # ── Spawn pedestrians ─────────────────────────────────────────────────
        # Wrapped in try/except: a bad walker position can corrupt the physics
        # state and cause the next tick to throw. If that happens we skip peds
        # for this episode rather than aborting the whole run.
        print(f"  Spawning {len(scene['pedestrians'])} pedestrian(s) ...", flush=True)
        try:
            walker_ids, wctrl_ids = spawn_pedestrians_scene(
                client, world, bp_lib, ego.get_transform(), carla_map,
                scene["pedestrians"])
        except RuntimeError as e:
            print(f"  [WARN] Ped spawn failed ({e}) — running without pedestrians",
                  flush=True)
            walker_ids, wctrl_ids = [], []
        spawned_ids.extend(walker_ids)
        ctrl_ids.extend(wctrl_ids)
        result["spawned_peds"] = len(walker_ids)
        print(f"  {len(walker_ids)} pedestrian(s) spawned", flush=True)

        # ── Set traffic lights ────────────────────────────────────────────────
        print(f"  Setting {len(scene['lights'])} traffic light(s) ...", flush=True)
        modified_lights = set_traffic_light_states(
            world, ego.get_transform(), scene["lights"])
        result["lights_set"] = len(modified_lights)
        print(f"  {len(modified_lights)} light(s) set", flush=True)

        # ── Settle physics ────────────────────────────────────────────────────
        # Ticks here activate the AI walker controllers and let actors settle.
        # Individual tick errors (bad actor state) are skipped rather than
        # aborting — the episode still runs with whatever actors survived.
        print(f"  Settling ({SETTLE_TICKS} ticks) ...", end="", flush=True)
        for _ in range(SETTLE_TICKS):
            try:
                world.tick()
            except RuntimeError:
                pass
        print(" done")

        # ── Main episode loop ─────────────────────────────────────────────────
        min_dist    = float("inf")
        ticks_done  = 0
        PRINT_EVERY = max(ticks // 5, 1)   # print 5 progress updates per episode

        for tick in range(ticks):
            try:
                world.tick()
            except RuntimeError:
                break   # physics failure — end episode early
            ticks_done += 1

            ego_loc    = ego.get_transform().location
            all_actors = world.get_actors(spawned_ids)

            for actor in all_actors:
                if actor.id == ego.id:
                    continue
                loc  = actor.get_transform().location
                dist = math.sqrt(
                    (loc.x - ego_loc.x) ** 2 + (loc.y - ego_loc.y) ** 2
                )
                min_dist = min(min_dist, dist)

            if ticks_done % PRINT_EVERY == 0:
                col_flag = " [COLLISION]" if collision_events else ""
                print(f"  tick {ticks_done:3d}/{ticks}  min_dist={min_dist:.1f}m{col_flag}",
                      flush=True)

        result["ticks_completed"]  = ticks_done
        result["collision"]        = len(collision_events) > 0
        result["min_npc_distance"] = round(min_dist, 3) if min_dist < float("inf") else -1.0
        result["ego_end_xy"]       = [round(ego.get_transform().location.x, 2),
                                       round(ego.get_transform().location.y, 2)]

    finally:
        # ── Cleanup ───────────────────────────────────────────────────────────
        # Use False (no tick) for all batch destroys — a ticked destroy can
        # throw if any actor is in a broken physics state, which would exit
        # finally early and leave actors in the world for the next episode.
        for s in sensors:
            try:
                s.stop()
                s.destroy()
            except Exception:
                pass

        if ctrl_ids:
            try:
                client.apply_batch_sync(
                    [carla.command.DestroyActor(cid) for cid in ctrl_ids], False)
            except Exception:
                pass

        if spawned_ids:
            try:
                client.apply_batch_sync(
                    [carla.command.DestroyActor(aid) for aid in spawned_ids], False)
            except Exception:
                pass

        # Unfreeze traffic lights so the map stays normal after the episode
        for tl in modified_lights:
            try:
                tl.freeze(False)
            except Exception:
                pass

        if 'tm' in dir():
            try:
                tm.set_synchronous_mode(False)
            except Exception:
                pass

    return result


# ─────────────────────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Inject generated scenes into CARLA")
    parser.add_argument("--latents",    default=str(GENERATED_NPY),
                        help="Path to .npy file of latent vectors  (default: generated.npy)")
    parser.add_argument("--n-scenes",  type=int, default=None,
                        help="Number of scenes to inject  (default: all)")
    parser.add_argument("--scene-idx", type=int, default=None,
                        help="Inject a single specific scene index")
    parser.add_argument("--ticks",     type=int, default=100,
                        help="Sim ticks per episode  (default: 100)")
    parser.add_argument("--map",       default="Town03",
                        help="CARLA map to load  (default: Town03)")
    parser.add_argument("--host",      default=CARLA_HOST)
    parser.add_argument("--port",      type=int, default=CARLA_PORT)
    parser.add_argument("--out",       default=str(RESULTS_JSON),
                        help="Output JSON for results  (default: data/injection_results.json)")
    parser.add_argument("--dry-run",   action="store_true",
                        help="Decode scenes and print summary — no CARLA connection")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── Load autoencoder ──────────────────────────────────────────────────────
    print(f"\nLoading autoencoder from {CKPT_AE} ...")
    ae = load_autoencoder(device)
    print(f"  Autoencoder loaded  (latent_dim={ae.latent_dim})")

    # ── Load generated latents ────────────────────────────────────────────────
    print(f"Loading latents from {args.latents} ...")
    latents = np.load(args.latents).astype(np.float32)   # (N, 64)
    print(f"  Latents shape: {latents.shape}")

    # ── Decode latents → token tensors ────────────────────────────────────────
    print("Decoding latents through autoencoder ...")
    with torch.no_grad():
        z_tensor   = torch.from_numpy(latents).to(device)       # (N, 64)
        raw_tokens = ae.decode(z_tensor)                         # (N, 70, 13) raw

        # Reconstruct: denormalise continuous + sigmoid binary
        import torch.nn.functional as F
        tokens_out = raw_tokens.clone()
        cont = torch.tensor(CONTINUOUS_FIELDS, device=device)
        tokens_out[:, :, cont] = ae.denormalise(raw_tokens)[:, :, cont]
        b_idx = torch.tensor(BINARY_FIELDS, device=device)
        tokens_out[:, :, b_idx] = torch.sigmoid(raw_tokens[:, :, b_idx])

    tokens_np = tokens_out.cpu().numpy()   # (N, 70, 13)

    # ── Determine which scene indices to run ──────────────────────────────────
    if args.scene_idx is not None:
        indices = [args.scene_idx]
    elif args.n_scenes is not None:
        indices = list(range(min(args.n_scenes, len(latents))))
    else:
        indices = list(range(len(latents)))

    # ── Decode all requested scenes ───────────────────────────────────────────
    scenes = {}
    print(f"\nDecoding {len(indices)} scene(s) ...")
    for idx in indices:
        scenes[idx] = decode_tokens_to_scene(tokens_np[idx])

    # ── Dry-run: print summary and exit ───────────────────────────────────────
    if args.dry_run:
        print("\n── Dry-run scene summaries ──────────────────────────────────")
        for idx in indices:
            print_scene_summary(idx, scenes[idx])
        print(f"\n[Dry-run] {len(indices)} scene(s) decoded. No CARLA connection made.")
        return

    # ── Connect to CARLA ──────────────────────────────────────────────────────
    import carla
    print(f"\nConnecting to CARLA at {args.host}:{args.port} ...")
    client = carla.Client(args.host, args.port)
    client.set_timeout(CARLA_TIMEOUT)

    # Load map if needed
    world       = client.get_world()
    current_map = world.get_map().name.split("/")[-1]
    if current_map != args.map:
        print(f"  Loading map {args.map} ...")
        world = client.load_world(args.map)
        time.sleep(3.0)
    else:
        print(f"  Map already loaded: {current_map}")

    carla_map = world.get_map()
    bp_lib    = world.get_blueprint_library()

    # Enable sync mode
    old_settings = world.get_settings()
    settings = world.get_settings()
    settings.synchronous_mode    = True
    settings.fixed_delta_seconds = FIXED_DELTA
    world.apply_settings(settings)
    print(f"  Sync mode enabled  (dt={FIXED_DELTA}s)")

    # ── Pre-compute junction spawn (avoid calling generate_waypoints per episode) ─
    print("Pre-computing junction spawn point (generate_waypoints) ...", flush=True)
    _spawn_pts      = carla_map.get_spawn_points()
    junction_sp     = find_junction_spawn(carla_map, _spawn_pts) if _spawn_pts else None
    print(f"  Junction spawn ready: ({junction_sp.location.x:.1f}, "
          f"{junction_sp.location.y:.1f})", flush=True)

    # ── Run episodes ──────────────────────────────────────────────────────────
    all_results = []

    try:
        for run_num, idx in enumerate(indices):
            scene = scenes[idx]
            print(f"\n[{run_num+1}/{len(indices)}] Scene {idx:03d} | "
                  f"npcs={len(scene['vehicles'])}  "
                  f"peds={len(scene['pedestrians'])}  "
                  f"lights={len(scene['lights'])}")

            try:
                result = run_episode(
                    client, world, carla_map, bp_lib,
                    scene, ticks=args.ticks, scene_idx=idx,
                    cached_junction_sp=junction_sp,
                )
            except Exception as e:
                print(f"  [ERROR] Scene {idx} failed: {e} — skipping")
                continue

            all_results.append(result)

            col_str  = "COLLISION" if result["collision"] else "ok"
            dist_str = f"{result['min_npc_distance']:.1f}m" \
                       if result["min_npc_distance"] >= 0 else "n/a"
            print(f"  → {col_str}  min_dist={dist_str}  "
                  f"npcs_spawned={result['spawned_npcs']}  "
                  f"peds_spawned={result['spawned_peds']}")

    finally:
        world.apply_settings(old_settings)
        print("\nWorld settings restored.")

    # ── Save results ──────────────────────────────────────────────────────────
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(all_results, indent=2))

    # ── Summary ───────────────────────────────────────────────────────────────
    n_col = sum(1 for r in all_results if r["collision"])
    valid_dists = [r["min_npc_distance"] for r in all_results
                   if r["min_npc_distance"] >= 0]
    avg_dist = sum(valid_dists) / len(valid_dists) if valid_dists else 0.0

    print(f"\n{'='*50}")
    print(f"  Injection complete")
    print(f"  Scenes run       : {len(all_results)}")
    print(f"  Collisions       : {n_col}  ({100*n_col/max(len(all_results),1):.1f}%)")
    print(f"  Avg min dist     : {avg_dist:.1f}m")
    print(f"  Results saved    : {out_path}")
    print(f"{'='*50}\n")


if __name__ == "__main__":
    main()
