"""
collect_bev_dataset.py  -- Phase 1 rich dataset collector
----------------------------------------------------------
Collects per-frame BEV images and structured annotations including:
  - Vehicles  (position, rotation, velocity, bbox)
  - Pedestrians (position, rotation, velocity)
  - Traffic lights (position, state: Red / Yellow / Green)
  - Weather  (preset name + raw parameters)
  - Occlusion labels (geometric ray-circle check per agent)

Output per run:
    data/<map>_<weather>_seed<seed>/
        frames/          000000.png ... (BEV image)
        annotations/     000000.json ... (full scene state)
        scenario.json    run metadata

Supports multiple maps in one command:
    python scripts/collect_bev_dataset.py --maps Town03 Town05 Town10HD_Opt

Usage:
    python scripts/collect_bev_dataset.py
    python scripts/collect_bev_dataset.py --maps Town03 Town05 --frames 300 --npcs 8 --pedestrians 15
"""

import os
import sys
import json
import math
import time
import random
import argparse
from pathlib import Path

import cv2
import carla

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bev.config import BEVConfig
from bev.bev_renderer import BEVRenderer
from bev.rasterize_actors import is_occluded


# ─────────────────────────────────────────────
#  Map discovery & name resolution
# ─────────────────────────────────────────────

def get_available_maps(client) -> dict:
    """
    Query CARLA for installed maps.
    Returns {short_name: full_path}, e.g. {'Town03': '/Game/Carla/Maps/Town03/Town03'}.
    """
    raw = client.get_available_maps()          # list of full paths
    result = {}
    for path in sorted(raw):
        short = path.split("/")[-1]            # e.g. 'Town03', 'Town10HD_Opt'
        result[short] = path
    return result


def resolve_map_name(requested: str, available: dict) -> str | None:
    """
    Try to find the correct map name for a user-supplied string.
    Resolution order:
      1. Exact match                   'Town03'       ->'Town03'
      2. Zero-padded number            'Town3'        ->'Town03'
      3. Case-insensitive match        'town03'       ->'Town03'
      4. Prefix match (HD variant)     'Town10'       ->'Town10HD_Opt'
    Returns the resolved key from `available`, or None if not found.
    """
    # 1. Exact
    if requested in available:
        return requested

    # 2. Zero-pad: Town3 ->Town05, Town5 ->Town05
    import re
    m = re.match(r'^([A-Za-z]+)(\d+)(.*)$', requested)
    if m:
        padded = f"{m.group(1)}{int(m.group(2)):02d}{m.group(3)}"
        if padded in available:
            return padded

    # 3. Case-insensitive
    lower = requested.lower()
    for key in available:
        if key.lower() == lower:
            return key

    # 4. Prefix: 'Town10' matches 'Town10HD_Opt', 'Town10HD', etc.
    for key in available:
        if key.lower().startswith(lower):
            return key

    return None


def print_available_maps(available: dict):
    print("\nAvailable maps on this CARLA server:")
    for short, path in available.items():
        print(f"  {short:<30}  {path}")
    print()


# ─────────────────────────────────────────────
#  Weather presets available in CARLA
# ─────────────────────────────────────────────
WEATHER_PRESETS = {
    "ClearNoon":       carla.WeatherParameters.ClearNoon,
    "CloudyNoon":      carla.WeatherParameters.CloudyNoon,
    "WetNoon":         carla.WeatherParameters.WetNoon,
    "MidRainyNoon":    carla.WeatherParameters.MidRainyNoon,
    "HardRainNoon":    carla.WeatherParameters.HardRainNoon,
    "ClearSunset":     carla.WeatherParameters.ClearSunset,
    "SoftRainSunset":  carla.WeatherParameters.SoftRainSunset,
}


# ─────────────────────────────────────────────
#  Annotation helpers
# ─────────────────────────────────────────────

def vehicle_to_dict(a: carla.Actor) -> dict:
    tr  = a.get_transform()
    vel = a.get_velocity()
    bb  = a.bounding_box
    return {
        "id":       a.id,
        "type_id":  a.type_id,
        "role":     a.attributes.get("role_name", "npc"),
        "location": {"x": tr.location.x, "y": tr.location.y, "z": tr.location.z},
        "rotation": {"yaw": tr.rotation.yaw, "pitch": tr.rotation.pitch, "roll": tr.rotation.roll},
        "velocity": {"x": vel.x, "y": vel.y, "z": vel.z},
        "speed_mps": math.sqrt(vel.x**2 + vel.y**2 + vel.z**2),
        "bbox_extent": {"x": bb.extent.x, "y": bb.extent.y, "z": bb.extent.z},
    }


def pedestrian_to_dict(a: carla.Actor) -> dict:
    tr  = a.get_transform()
    vel = a.get_velocity()
    return {
        "id":       a.id,
        "type_id":  a.type_id,
        "location": {"x": tr.location.x, "y": tr.location.y, "z": tr.location.z},
        "rotation": {"yaw": tr.rotation.yaw},
        "velocity": {"x": vel.x, "y": vel.y, "z": vel.z},
        "speed_mps": math.sqrt(vel.x**2 + vel.y**2 + vel.z**2),
    }


def traffic_light_to_dict(tl: carla.Actor) -> dict:
    loc = tl.get_transform().location
    return {
        "id":       tl.id,
        "location": {"x": loc.x, "y": loc.y, "z": loc.z},
        "state":    str(tl.get_state()),   # "Red", "Yellow", "Green", "Off", "Unknown"
    }


def weather_to_dict(w: carla.WeatherParameters, preset_name: str) -> dict:
    return {
        "preset":           preset_name,
        "cloudiness":       w.cloudiness,
        "precipitation":    w.precipitation,
        "precipitation_deposits": w.precipitation_deposits,
        "wind_intensity":   w.wind_intensity,
        "fog_density":      w.fog_density,
        "wetness":          w.wetness,
        "sun_altitude_angle": w.sun_altitude_angle,
    }


# ─────────────────────────────────────────────
#  BEV origin auto-detection
# ─────────────────────────────────────────────

def find_nearest_junction(carla_map, ref_loc, search_radius: float = 200.0):
    """
    Return the world location of the nearest junction to ref_loc.
    Samples waypoints at 10m spacing (fast, called once per run).
    Falls back to ref_loc if no junction found within search_radius.
    """
    waypoints  = carla_map.generate_waypoints(10.0)
    best_loc   = None
    best_dist  = float("inf")
    for wp in waypoints:
        if not wp.is_junction:
            continue
        d = ref_loc.distance(wp.transform.location)
        if d < best_dist and d < search_radius:
            best_dist = d
            best_loc  = wp.transform.location
    if best_loc is None:
        print("  WARNING: no junction found within search radius --centering BEV on ego.")
        return ref_loc
    print(f"  Nearest junction: ({best_loc.x:.1f}, {best_loc.y:.1f})  dist={best_dist:.1f}m")
    return best_loc


def auto_bev_origin(center_loc, width: int, height: int, mpp: float):
    """
    Compute (origin_x, origin_y) so that center_loc maps to the
    centre pixel of a width×height BEV image at mpp metres-per-pixel.
    """
    origin_x = center_loc.x - (width  * mpp) / 2.0
    origin_y = center_loc.y - (height * mpp) / 2.0
    return origin_x, origin_y


# ─────────────────────────────────────────────
#  Pedestrian spawning helpers
# ─────────────────────────────────────────────

def spawn_pedestrians(client, world, bp_lib, n: int):
    """
    Spawn n pedestrians at random nav-mesh locations and start their AI controllers.
    Returns (walker_ids, controller_ids) --destroy both on cleanup.
    """
    walker_bp_list = list(bp_lib.filter("walker.pedestrian.*"))

    # 1. Collect nav-mesh spawn points
    spawn_transforms = []
    for _ in range(n * 3):          # try 3× in case some fail
        loc = world.get_random_location_from_navigation()
        if loc is not None:
            spawn_transforms.append(carla.Transform(location=loc))
        if len(spawn_transforms) >= n:
            break

    if not spawn_transforms:
        print("  WARNING: no navigation mesh spawn points found --0 pedestrians spawned.")
        return [], []

    # 2. Batch-spawn walkers
    batch = []
    for sp in spawn_transforms:
        bp = random.choice(walker_bp_list)
        if bp.has_attribute("is_invincible"):
            bp.set_attribute("is_invincible", "false")
        if bp.has_attribute("speed"):
            speeds = bp.get_attribute("speed").recommended_values
            bp.set_attribute("speed", speeds[1] if len(speeds) > 1 else "1.4")
        batch.append(carla.command.SpawnActor(bp, sp))

    results = client.apply_batch_sync(batch, True)
    walker_ids = [r.actor_id for r in results if not r.error]

    if not walker_ids:
        return [], []

    # 3. Batch-spawn AI controllers (parented to each walker)
    ctrl_bp = bp_lib.find("controller.ai.walker")
    batch   = [carla.command.SpawnActor(ctrl_bp, carla.Transform(), wid)
               for wid in walker_ids]
    results = client.apply_batch_sync(batch, True)
    ctrl_ids = [r.actor_id for r in results if not r.error]

    # 4. Tick so actors are ready, then start controllers
    world.tick()
    controllers = world.get_actors(ctrl_ids)
    for ctrl in controllers:
        ctrl.start()
        dest = world.get_random_location_from_navigation()
        if dest:
            ctrl.go_to_location(dest)
        ctrl.set_max_speed(0.8 + random.random() * 1.2)   # 0.8–2.0 m/s

    return walker_ids, ctrl_ids


def destroy_actors(client, actor_ids: list):
    if not actor_ids:
        return
    client.apply_batch_sync(
        [carla.command.DestroyActor(aid) for aid in actor_ids], True
    )


# ─────────────────────────────────────────────
#  Single-map collection run
# ─────────────────────────────────────────────

def collect_one_map(client, world, args, map_name: str, weather_name: str, seed: int):
    random.seed(seed)

    out_dir = Path(args.out_root) / f"{map_name}_{weather_name}_seed{seed}"
    (out_dir / "frames").mkdir(parents=True, exist_ok=True)
    (out_dir / "annotations").mkdir(parents=True, exist_ok=True)

    bp_lib      = world.get_blueprint_library()
    carla_map   = world.get_map()
    spawn_points = carla_map.get_spawn_points()

    # ── Weather ─────────────────────────────────────────────────────────────
    weather_params = WEATHER_PRESETS[weather_name]
    world.set_weather(weather_params)
    print(f"  Weather: {weather_name}")

    # ── Traffic Manager ──────────────────────────────────────────────────────
    tm = client.get_trafficmanager(8000)
    tm.set_synchronous_mode(True)
    tm.set_random_device_seed(seed)
    tm.set_global_distance_to_leading_vehicle(2.0)

    spawned_actor_ids = []

    try:
        # ── Spawn EGO ────────────────────────────────────────────────────────
        ego_bp = bp_lib.filter("vehicle.tesla.model3")[0]
        ego_bp.set_attribute("role_name", "ego")
        ego = world.try_spawn_actor(ego_bp, random.choice(spawn_points))
        if ego is None:
            ego = world.spawn_actor(ego_bp, spawn_points[0])
        ego.set_autopilot(True, tm.get_port())
        spawned_actor_ids.append(ego.id)
        print(f"  Ego spawned  id={ego.id}")

        # ── BEV config: auto-centered on nearest junction to ego ─────────────
        ego_loc      = ego.get_transform().location
        junction_loc = find_nearest_junction(carla_map, ego_loc)
        ox, oy       = auto_bev_origin(junction_loc, 512, 512, 0.5)
        cfg = BEVConfig(
            width=512, height=512,
            meters_per_px=0.5,
            origin_x=ox, origin_y=oy,
            road_thickness=2, actor_thickness=2,
        )
        renderer = BEVRenderer(world, cfg)
        renderer.build_static()
        print(f"  BEV origin auto-set ->({ox:.1f}, {oy:.1f})  "
              f"covering {512*0.5:.0f}m × {512*0.5:.0f}m")

        # ── Spawn NPC vehicles ───────────────────────────────────────────────
        npc_spawned = 0
        random.shuffle(spawn_points)
        for sp in spawn_points:
            if npc_spawned >= args.npcs:
                break
            bp = random.choice(list(bp_lib.filter("vehicle.*")))
            bp.set_attribute("role_name", "npc")
            npc = world.try_spawn_actor(bp, sp)
            if npc:
                npc.set_autopilot(True, tm.get_port())
                spawned_actor_ids.append(npc.id)
                npc_spawned += 1
        print(f"  NPC vehicles spawned: {npc_spawned}")

        # ── Spawn pedestrians ────────────────────────────────────────────────
        walker_ids, ctrl_ids = spawn_pedestrians(client, world, bp_lib, args.pedestrians)
        spawned_actor_ids.extend(walker_ids)
        spawned_actor_ids.extend(ctrl_ids)
        print(f"  Pedestrians spawned: {len(walker_ids)}")

        # ── Settle physics ───────────────────────────────────────────────────
        for _ in range(10):
            world.tick()

        # ── Save scenario metadata ───────────────────────────────────────────
        scenario = {
            "map":      carla_map.name,
            "weather":  weather_to_dict(weather_params, weather_name),
            "fps":      args.fps,
            "frames":   args.frames,
            "seed":     seed,
            "npcs":     npc_spawned,
            "pedestrians": len(walker_ids),
            "bev": {
                "width":        cfg.width,
                "height":       cfg.height,
                "meters_per_px": cfg.meters_per_px,
                "origin_x":     cfg.origin_x,
                "origin_y":     cfg.origin_y,
            },
        }
        with open(out_dir / "scenario.json", "w") as f:
            json.dump(scenario, f, indent=2)

        # ── Main loop ─────────────────────────────────────────────────────────
        print(f"  Recording {args.frames} frames ...")
        for i in range(args.frames):
            world.tick()

            # ── BEV image ──────────────────────────────────────────────────
            bev = renderer.render(ego_vehicle=ego)
            cv2.imwrite(str(out_dir / "frames" / f"{i:06d}.png"), bev)

            # ── Collect actor states ───────────────────────────────────────
            all_vehicles    = list(world.get_actors().filter("vehicle.*"))
            all_pedestrians = list(world.get_actors().filter("walker.pedestrian.*"))
            all_lights      = list(world.get_actors().filter("traffic.traffic_light"))

            ego_loc = ego.get_transform().location

            # Occluder list: all vehicles except ego, use half-length as radius
            occluders = []
            for v in all_vehicles:
                if v.id == ego.id:
                    continue
                bb = v.bounding_box
                r  = max(bb.extent.x, bb.extent.y)
                occluders.append((v.get_transform().location, r))

            def occlusion_label(actor):
                return is_occluded(ego_loc, actor.get_transform().location, occluders)

            vehicles_ann = []
            for v in all_vehicles:
                d = vehicle_to_dict(v)
                d["occluded"] = False if v.id == ego.id else occlusion_label(v)
                vehicles_ann.append(d)

            pedestrians_ann = []
            for p in all_pedestrians:
                d = pedestrian_to_dict(p)
                d["occluded"] = occlusion_label(p)
                pedestrians_ann.append(d)

            ann = {
                "frame":          i,
                "ego_id":         ego.id,
                "weather":        weather_to_dict(weather_params, weather_name),
                "vehicles":       vehicles_ann,
                "pedestrians":    pedestrians_ann,
                "traffic_lights": [traffic_light_to_dict(tl) for tl in all_lights],
            }
            with open(out_dir / "annotations" / f"{i:06d}.json", "w") as f:
                json.dump(ann, f)

            if i % 50 == 0:
                n_ped_vis = sum(1 for p in all_pedestrians
                                if not is_occluded(ego_loc, p.get_transform().location, occluders))
                print(f"    frame {i:04d}  "
                      f"vehicles={len(all_vehicles)}  "
                      f"pedestrians={len(all_pedestrians)} ({n_ped_vis} visible)  "
                      f"lights={len(all_lights)}")

        print(f"  Done ->{out_dir}")

    finally:
        # Destroy all spawned actors (pedestrian controllers first, then walkers)
        destroy_actors(client, ctrl_ids if 'ctrl_ids' in dir() else [])
        destroy_actors(client, [aid for aid in spawned_actor_ids
                                 if aid not in (ctrl_ids if 'ctrl_ids' in dir() else [])])
        try:
            tm.set_synchronous_mode(False)
        except Exception as e:
            print(f"  WARNING: TM sync-mode reset failed (CARLA busy): {e}")


# ─────────────────────────────────────────────
#  Main entry
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Phase 1 rich BEV dataset collector")
    parser.add_argument("--maps",        nargs="+",
                        default=["Town03", "Town05"],
                        help="Map names to collect from. Fuzzy-matched against installed maps.")
    parser.add_argument("--list-maps",   action="store_true",
                        help="Print all maps installed on the CARLA server and exit.")
    parser.add_argument("--weathers",    nargs="+",
                        default=list(WEATHER_PRESETS.keys()),
                        help="Weather presets to use (one chosen randomly per run)")
    parser.add_argument("--frames",      type=int, default=200)
    parser.add_argument("--fps",         type=int, default=10)
    parser.add_argument("--npcs",        type=int, default=10,
                        help="Number of NPC vehicles per run")
    parser.add_argument("--pedestrians", type=int, default=20,
                        help="Number of pedestrians per run")
    parser.add_argument("--seed",        type=int, default=42)
    parser.add_argument("--out-root",    dest="out_root", default="data")
    parser.add_argument("--host",        default="localhost")
    parser.add_argument("--port",        type=int, default=2000)
    args = parser.parse_args()

    client = carla.Client(args.host, args.port)
    client.set_timeout(120.0)

    # ── Discover installed maps ──────────────────────────────────────────────
    available = get_available_maps(client)

    if args.list_maps:
        print_available_maps(available)
        sys.exit(0)

    # ── Resolve & validate requested map names ───────────────────────────────
    resolved_maps = []
    for requested in args.maps:
        resolved = resolve_map_name(requested, available)
        if resolved is None:
            print(f"  [SKIP] '{requested}' not found on this server.  "
                  f"Run --list-maps to see what is installed.")
        else:
            if resolved != requested:
                print(f"  [INFO] '{requested}' resolved to '{resolved}'")
            resolved_maps.append(resolved)

    if not resolved_maps:
        print("\nNo valid maps to collect. Run with --list-maps to see installed maps.")
        sys.exit(1)

    print(f"\nCollecting from maps: {resolved_maps}\n")

    for map_name in resolved_maps:
        weather_name = random.choice(args.weathers)
        print(f"\n{'='*60}")
        print(f"Map: {map_name}  |  Weather: {weather_name}  |  Seed: {args.seed}")
        print(f"{'='*60}")

        # Load map (load_world blocks until ready; extra sleep for stability)
        world = client.get_world()
        current = world.get_map().name.split("/")[-1]
        if current != map_name:
            print(f"  Loading {map_name} ...")
            world = client.load_world(map_name)
            # Larger maps (Town04, Town10HD) need more settling time
            load_wait = 10.0 if any(x in map_name for x in ["Town04", "Town10", "HD"]) else 5.0
            print(f"  Waiting {load_wait:.0f}s for map to settle ...")
            time.sleep(load_wait)

        # Sync mode --old_settings captured before apply so finally can restore
        old_settings = world.get_settings()
        settings = world.get_settings()
        settings.synchronous_mode    = True
        settings.fixed_delta_seconds = 1.0 / args.fps
        try:
            world.apply_settings(settings)
        except Exception as e:
            print(f"  ERROR applying sync settings: {e}")
            continue

        try:
            collect_one_map(client, world, args, map_name, weather_name, args.seed)
        finally:
            try:
                world.apply_settings(old_settings)
                print(f"  World settings restored for {map_name}.")
            except Exception as e:
                print(f"  WARNING: could not restore world settings: {e}")

    print("\nAll maps collected.")


if __name__ == "__main__":
    main()
