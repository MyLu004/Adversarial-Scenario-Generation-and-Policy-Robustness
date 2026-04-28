"""
intersection_setup.py
---------------------
Sets up a simple 4-way intersection in CARLA with:
  - 1 ego vehicle approaching the intersection
  - N NPC vehicles at other approach lanes (controlled by Traffic Manager)
  - Top-down spectator camera locked over the intersection
  - Synchronous mode for deterministic stepping
  - Per-frame trajectory logging to CSV

Usage:
    python scripts/intersection_setup.py [--map Town03] [--npcs 3] [--frames 300]

Tested with CARLA 0.9.16.
"""

import carla
import random
import time
import csv
import math
import sys
import argparse
from pathlib import Path


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def connect(host: str = "localhost", port: int = 2000, timeout: float = 10.0):
    client = carla.Client(host, port)
    client.set_timeout(timeout)
    world = client.get_world()
    print(f"Connected to CARLA. Map: {world.get_map().name}")
    return client, world


def load_map(client, map_name: str):
    """Load map if not already loaded."""
    world = client.get_world()
    current = world.get_map().name.split("/")[-1]
    if current != map_name:
        print(f"Loading map {map_name} (was {current})...")
        world = client.load_world(map_name)
        # Give the server a moment to finish loading
        time.sleep(2.0)
        print(f"Map loaded: {world.get_map().name}")
    else:
        print(f"Map {map_name} already loaded.")
    return world


def enable_sync(world, delta: float = 0.05):
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = delta
    world.apply_settings(settings)
    print(f"Synchronous mode ON  (delta={delta}s  →  {1/delta:.0f} Hz)")
    return world.get_settings()   # NOT the old settings — caller saves those


def find_intersection_waypoints(carla_map, min_road_id_gap: int = 2):
    """
    Find waypoints that are INSIDE a junction AND on different roads,
    so we can spread NPC spawns across multiple approach lanes.
    Returns a list of (junction_id, waypoint) tuples.
    """
    waypoints = carla_map.generate_waypoints(3.0)
    junction_wps = [wp for wp in waypoints if wp.is_junction]

    if not junction_wps:
        return []

    # Group by junction id and pick the junction with the most entries
    from collections import defaultdict
    by_junction = defaultdict(list)
    for wp in junction_wps:
        by_junction[wp.get_junction().id].append(wp)

    best_jid = max(by_junction, key=lambda k: len(by_junction[k]))
    return by_junction[best_jid]


def get_approach_waypoints(carla_map, junction_wps, approach_dist: float = 20.0):
    """
    Walk BACKWARDS from each junction waypoint to get the approach
    (the lane leading into the junction).  Returns one waypoint per unique
    road so we can spawn vehicles there without overlap.
    """
    seen_roads = set()
    approaches = []
    for wp in junction_wps:
        prev_list = wp.previous(approach_dist)
        if not prev_list:
            continue
        approach_wp = prev_list[0]
        if approach_wp.road_id in seen_roads:
            continue
        seen_roads.add(approach_wp.road_id)
        approaches.append(approach_wp)
    return approaches


def spawn_vehicle(world, bp_lib, transform, role: str = "npc", color: str = None):
    """Try to spawn a Tesla Model3 (or fall back) at transform."""
    for name in ("vehicle.tesla.model3", "vehicle.audi.tt", "vehicle.*"):
        matches = bp_lib.filter(name)
        if matches:
            bp = random.choice(list(matches))
            break

    bp.set_attribute("role_name", role)
    if color and bp.has_attribute("color"):
        bp.set_attribute("color", color)

    actor = world.try_spawn_actor(bp, transform)
    return actor


def set_spectator_topdown(world, location: carla.Location, z: float = 60.0):
    spectator = world.get_spectator()
    spectator.set_transform(carla.Transform(
        carla.Location(x=location.x, y=location.y, z=location.z + z),
        carla.Rotation(pitch=-90, yaw=0, roll=0)
    ))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="CARLA simple intersection setup")
    parser.add_argument("--map",    default="Town03",  help="CARLA map name (default: Town03)")
    parser.add_argument("--npcs",   type=int, default=3, help="Number of NPC vehicles (default: 3)")
    parser.add_argument("--frames", type=int, default=300, help="Simulation frames to run (default: 300)")
    parser.add_argument("--host",   default="localhost")
    parser.add_argument("--port",   type=int, default=2000)
    parser.add_argument("--out",    default="intersection_trajectory.csv")
    args = parser.parse_args()

    actors = []          # all spawned actors — destroyed in finally
    csv_file = None
    old_settings = None

    try:
        # ── Connect & load map ──────────────────────────────────────────────
        client, world = connect(args.host, args.port)
        world = load_map(client, args.map)

        old_settings = world.get_settings()
        enable_sync(world)

        carla_map = world.get_map()
        bp_lib   = world.get_blueprint_library()

        # ── Traffic Manager (controls NPC autopilot) ────────────────────────
        tm = client.get_trafficmanager(8000)
        tm.set_synchronous_mode(True)
        tm.set_global_distance_to_leading_vehicle(2.0)
        tm.global_percentage_speed_difference(0)   # drive at speed limit

        # ── Find intersection approach waypoints ────────────────────────────
        junction_wps = find_intersection_waypoints(carla_map)
        if not junction_wps:
            print("ERROR: No junctions found on map. Try Town03 or Town05.")
            sys.exit(1)

        approaches = get_approach_waypoints(carla_map, junction_wps, approach_dist=20.0)
        print(f"Found {len(approaches)} approach lanes at the busiest junction.")

        if len(approaches) < 2:
            print("WARNING: Fewer than 2 approach lanes found; NPC count reduced.")
            args.npcs = max(0, len(approaches) - 1)

        # Shuffle so ego gets a random approach each run
        random.shuffle(approaches)

        # ── Spawn EGO vehicle ───────────────────────────────────────────────
        ego_wp = approaches[0]
        ego_transform = ego_wp.transform
        # Lift slightly off ground to avoid collision with road mesh
        ego_transform.location.z += 0.3

        ego = spawn_vehicle(world, bp_lib, ego_transform, role="ego", color="255,0,0")
        if ego is None:
            print("ERROR: Could not spawn ego vehicle at approach waypoint.")
            sys.exit(1)
        actors.append(ego)
        print(f"Ego spawned  id={ego.id}  at {ego_transform.location}")

        # ── Spawn NPC vehicles ──────────────────────────────────────────────
        npcs = []
        for i in range(min(args.npcs, len(approaches) - 1)):
            wp = approaches[i + 1]
            t  = wp.transform
            t.location.z += 0.3
            npc = spawn_vehicle(world, bp_lib, t, role=f"npc_{i}")
            if npc is None:
                print(f"  NPC {i}: spawn failed (collision?), skipping.")
                continue
            npc.set_autopilot(True, tm.get_port())
            actors.append(npc)
            npcs.append(npc)
            print(f"  NPC {i} spawned  id={npc.id}  at {t.location}")

        print(f"Spawned {len(npcs)} NPC(s).")

        # ── Position spectator over intersection ────────────────────────────
        junction_center = junction_wps[0].transform.location
        world.tick()   # one tick so actors are visible
        set_spectator_topdown(world, junction_center, z=60.0)
        print(f"Spectator over junction at {junction_center}")

        # ── Set ego control: drive straight into intersection ───────────────
        ego_control = carla.VehicleControl(throttle=0.4, steer=0.0, brake=0.0)

        # ── CSV logger ──────────────────────────────────────────────────────
        out_path = Path(args.out)
        csv_file = out_path.open("w", newline="")
        writer   = csv.writer(csv_file)
        writer.writerow([
            "frame", "ego_x", "ego_y", "ego_z", "ego_yaw",
            "speed_mps", "throttle", "steer", "brake",
            "num_npcs_alive"
        ])

        # ── Simulation loop ─────────────────────────────────────────────────
        print(f"\nRunning {args.frames} frames…  (Ctrl+C to stop early)\n")
        for frame in range(args.frames):
            ego.apply_control(ego_control)
            world.tick()

            # Keep spectator over junction (static camera)
            # Uncomment next line to follow the ego instead:
            # set_spectator_topdown(world, ego.get_location(), z=40.0)

            t   = ego.get_transform()
            v   = ego.get_velocity()
            spd = math.sqrt(v.x**2 + v.y**2 + v.z**2)

            writer.writerow([
                frame,
                round(t.location.x, 3),
                round(t.location.y, 3),
                round(t.location.z, 3),
                round(t.rotation.yaw, 2),
                round(spd, 3),
                ego_control.throttle,
                ego_control.steer,
                ego_control.brake,
                len([a for a in npcs if a.is_alive])
            ])

            if frame % 30 == 0:
                print(
                    f"  frame={frame:04d}  "
                    f"x={t.location.x:7.2f}  y={t.location.y:7.2f}  "
                    f"yaw={t.rotation.yaw:6.1f}  speed={spd:.2f} m/s"
                )

            time.sleep(0.01)   # keep UI responsive

        print(f"\nDone. Trajectory saved to: {out_path.resolve()}")

    except KeyboardInterrupt:
        print("\nInterrupted by user.")

    finally:
        print("Cleaning up actors…")
        for a in actors:
            if a is not None and a.is_alive:
                a.destroy()
        if csv_file is not None:
            csv_file.close()
        if old_settings is not None:
            world.apply_settings(old_settings)
            print("World settings restored.")


if __name__ == "__main__":
    main()
