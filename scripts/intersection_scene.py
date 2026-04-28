"""
intersection_scene.py
---------------------
Full adversarial intersection scene combining:
  1. BEV rendering (junction-centered, using bev/ module)
  2. AI waypoint-following trajectory for ego (replaces fixed throttle)
  3. Adversarial NPC behaviors: sudden_brake, lane_cut, run_red_light

Output layout:
    data/intersection_scene/
        frames/          BEV PNG per frame  (000000.png …)
        annotations/     JSON per frame     (000000.json …)
        scenario.json    run metadata

Usage:
    # from repo root (so bev/ imports resolve):
    python scripts/intersection_scene.py
    python scripts/intersection_scene.py --map Town05 --npcs 4 --frames 400
    python scripts/intersection_scene.py --behaviors sudden_brake run_red_light

Tested with CARLA 0.9.16.
"""

import os
import sys
import csv
import json
import math
import time
import random
import argparse
from pathlib import Path
from collections import defaultdict

import cv2
import carla

# bev/ module lives at repo root — add it to path when running from scripts/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bev.config import BEVConfig
from bev.bev_renderer import BEVRenderer


# ============================================================
#  1.  AI TRAJECTORY  —  Waypoint Follower
# ============================================================

class WaypointFollower:
    """
    Pure-pursuit style controller.
    At each step it:
      - finds the nearest map waypoint to the ego
      - projects 'lookahead' meters forward along the road
      - steers proportionally toward that waypoint
      - uses a simple P controller to hold target_speed

    Replace compute_control() with your diffusion-model output when ready.
    """

    def __init__(
        self,
        vehicle: carla.Actor,
        carla_map,
        target_speed_mps: float = 8.0,   # ~30 km/h
        lookahead_m: float = 6.0,
        steer_gain: float = 1.0 / 60.0,  # steer per degree of error
        speed_gain: float = 0.5,
    ):
        self.vehicle      = vehicle
        self.carla_map    = carla_map
        self.target_speed = target_speed_mps
        self.lookahead    = lookahead_m
        self.steer_gain   = steer_gain
        self.speed_gain   = speed_gain

    def compute_control(self) -> carla.VehicleControl:
        loc       = self.vehicle.get_location()
        ego_yaw   = self.vehicle.get_transform().rotation.yaw

        # Snap to nearest road waypoint, then look ahead
        wp = self.carla_map.get_waypoint(loc, project_to_road=True,
                                         lane_type=carla.LaneType.Driving)
        next_wps = wp.next(self.lookahead)
        if not next_wps:
            # End of road — stop gracefully
            return carla.VehicleControl(throttle=0.0, brake=1.0)

        target = next_wps[0].transform.location
        dx     = target.x - loc.x
        dy     = target.y - loc.y

        # Target heading in CARLA's CW-from-East convention
        target_yaw   = math.degrees(math.atan2(dy, dx))
        steer_error  = target_yaw - ego_yaw
        # Normalise to [-180, 180]
        steer_error  = (steer_error + 180.0) % 360.0 - 180.0
        steer        = float(max(-1.0, min(1.0, steer_error * self.steer_gain)))

        # Speed P-controller
        vel   = self.vehicle.get_velocity()
        speed = math.sqrt(vel.x**2 + vel.y**2 + vel.z**2)
        speed_error = self.target_speed - speed
        throttle = float(max(0.0, min(1.0, speed_error * self.speed_gain)))
        brake    = float(max(0.0, min(1.0, -speed_error * self.speed_gain * 0.5)))

        return carla.VehicleControl(throttle=throttle, steer=steer, brake=brake)


# ============================================================
#  2.  ADVERSARIAL NPC BEHAVIORS
# ============================================================

BEHAVIOR_SUDDEN_BRAKE   = "sudden_brake"
BEHAVIOR_LANE_CUT       = "lane_cut"
BEHAVIOR_RUN_RED_LIGHT  = "run_red_light"
BEHAVIOR_NORMAL         = "normal"

ALL_BEHAVIORS = [BEHAVIOR_SUDDEN_BRAKE, BEHAVIOR_LANE_CUT,
                 BEHAVIOR_RUN_RED_LIGHT, BEHAVIOR_NORMAL]


class AdversarialNPC:
    """
    Wraps a spawned NPC vehicle and applies one adversarial behavior.

    sudden_brake   — at a random frame, cut throttle and slam brakes for
                     a few seconds, then resume autopilot
    lane_cut       — force a lane change toward ego once at a chosen frame
    run_red_light  — 100 % red-light ignore via Traffic Manager
    normal         — pure autopilot, no adversarial behavior
    """

    def __init__(
        self,
        vehicle: carla.Actor,
        behavior: str,
        tm: carla.TrafficManager,
        trigger_frame: int = None,
    ):
        self.vehicle        = vehicle
        self.behavior       = behavior
        self.tm             = tm
        self._brake_active  = False
        self._brake_end     = 0
        self._lc_done       = False

        # Randomise trigger frame if not given
        self.trigger_frame = trigger_frame if trigger_frame is not None \
                             else random.randint(40, 150)

        # Configure TM-side adversarial settings immediately
        if behavior == BEHAVIOR_RUN_RED_LIGHT:
            tm.ignore_lights_percentage(vehicle, 100.0)
            tm.ignore_signs_percentage(vehicle, 100.0)

        if behavior == BEHAVIOR_LANE_CUT:
            # Follow closely — makes the lane-cut feel dangerous
            tm.distance_to_leading_vehicle(vehicle, 1.0)

    def step(self, frame: int):
        """Call once per simulation tick."""
        if not self.vehicle.is_alive:
            return

        if self.behavior == BEHAVIOR_SUDDEN_BRAKE:
            if frame == self.trigger_frame:
                # Override autopilot with hard brake
                self.vehicle.set_autopilot(False, self.tm.get_port())
                self.vehicle.apply_control(
                    carla.VehicleControl(throttle=0.0, brake=1.0, hand_brake=False)
                )
                self._brake_active = True
                self._brake_end    = frame + 40   # hold for 40 frames (~2 s at 20 Hz)

            elif self._brake_active and frame < self._brake_end:
                self.vehicle.apply_control(
                    carla.VehicleControl(throttle=0.0, brake=1.0)
                )

            elif self._brake_active and frame >= self._brake_end:
                # Hand control back to TM
                self._brake_active = False
                self.vehicle.set_autopilot(True, self.tm.get_port())

        elif self.behavior == BEHAVIOR_LANE_CUT and not self._lc_done:
            if frame == self.trigger_frame:
                # direction=False → cut left; change to True for right
                self.tm.force_lane_change(self.vehicle, False)
                self._lc_done = True


# ============================================================
#  3.  BEV WRITER  —  saves frame + annotation per tick
# ============================================================

class BEVWriter:
    """Saves one BEV PNG and one annotation JSON per call to write()."""

    def __init__(self, out_dir: Path, renderer: BEVRenderer):
        self.frames_dir  = out_dir / "frames"
        self.ann_dir     = out_dir / "annotations"
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.ann_dir.mkdir(parents=True, exist_ok=True)
        self.renderer    = renderer

    def write(self, frame: int, world, ego: carla.Actor, adversarial_npcs):
        # -- BEV image --
        img = self.renderer.render(ego_vehicle=ego)
        cv2.imwrite(str(self.frames_dir / f"{frame:06d}.png"), img)

        # -- Annotation --
        vehicles = list(world.get_actors().filter("vehicle.*"))

        def actor_dict(a):
            tr  = a.get_transform()
            vel = a.get_velocity()
            bb  = a.bounding_box
            role = a.attributes.get("role_name", "npc")
            behavior = "normal"
            for npc in adversarial_npcs:
                if npc.vehicle.id == a.id:
                    behavior = npc.behavior
                    break
            return {
                "id":       a.id,
                "type_id":  a.type_id,
                "role":     role,
                "behavior": behavior,
                "location": {"x": tr.location.x, "y": tr.location.y, "z": tr.location.z},
                "rotation": {"yaw": tr.rotation.yaw},
                "velocity": {"x": vel.x, "y": vel.y, "z": vel.z},
                "bbox_extent": {"x": bb.extent.x, "y": bb.extent.y},
            }

        ann = {
            "frame":    frame,
            "ego_id":   ego.id,
            "vehicles": [actor_dict(a) for a in vehicles],
        }
        with open(self.ann_dir / f"{frame:06d}.json", "w") as f:
            json.dump(ann, f)


# ============================================================
#  UTILITIES  (map search, spawning)
# ============================================================

def find_best_junction(carla_map):
    """Return list of waypoints for the most-populated junction."""
    waypoints = carla_map.generate_waypoints(3.0)
    by_jid    = defaultdict(list)
    for wp in waypoints:
        if wp.is_junction:
            by_jid[wp.get_junction().id].append(wp)
    if not by_jid:
        return []
    best = max(by_jid, key=lambda k: len(by_jid[k]))
    return by_jid[best]


def approach_waypoints(junction_wps, approach_dist: float = 22.0):
    """Walk back from junction edge to get clean approach spawn points."""
    seen, approaches = set(), []
    for wp in junction_wps:
        prev_list = wp.previous(approach_dist)
        if not prev_list:
            continue
        ap = prev_list[0]
        if ap.road_id not in seen:
            seen.add(ap.road_id)
            approaches.append(ap)
    return approaches


def spawn_vehicle(world, bp_lib, transform, role="npc"):
    for pattern in ("vehicle.tesla.model3", "vehicle.audi.tt", "vehicle.*"):
        matches = list(bp_lib.filter(pattern))
        if matches:
            bp = random.choice(matches)
            break
    bp.set_attribute("role_name", role)
    transform.location.z += 0.3
    return world.try_spawn_actor(bp, transform)


def set_spectator(world, loc: carla.Location, z: float = 65.0):
    world.get_spectator().set_transform(carla.Transform(
        carla.Location(x=loc.x, y=loc.y, z=loc.z + z),
        carla.Rotation(pitch=-90, yaw=0, roll=0),
    ))


# ============================================================
#  MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--map",       default="Town03")
    parser.add_argument("--npcs",      type=int, default=3)
    parser.add_argument("--frames",    type=int, default=400)
    parser.add_argument("--out",       default="data/intersection_scene")
    parser.add_argument("--host",      default="localhost")
    parser.add_argument("--port",      type=int, default=2000)
    parser.add_argument("--behaviors", nargs="*",
                        default=[BEHAVIOR_SUDDEN_BRAKE,
                                 BEHAVIOR_LANE_CUT,
                                 BEHAVIOR_RUN_RED_LIGHT],
                        help=f"Behaviors to assign cyclically. Choices: {ALL_BEHAVIORS}")
    args = parser.parse_args()

    out_dir      = Path(args.out)
    actors       = []
    old_settings = None
    csv_file     = None

    try:
        # ── Connect ─────────────────────────────────────────────────────────
        client = carla.Client(args.host, args.port)
        client.set_timeout(15.0)
        world  = client.get_world()

        current_map = world.get_map().name.split("/")[-1]
        if current_map != args.map:
            print(f"Loading {args.map} …")
            world = client.load_world(args.map)
            time.sleep(2.0)
        print(f"Map: {world.get_map().name}")

        # ── Sync mode ───────────────────────────────────────────────────────
        old_settings = world.get_settings()
        settings = world.get_settings()
        settings.synchronous_mode    = True
        settings.fixed_delta_seconds = 0.05   # 20 Hz
        world.apply_settings(settings)

        tm = client.get_trafficmanager(8000)
        tm.set_synchronous_mode(True)
        tm.set_global_distance_to_leading_vehicle(2.5)

        carla_map = world.get_map()
        bp_lib    = world.get_blueprint_library()

        # ── Find intersection ────────────────────────────────────────────────
        junc_wps = find_best_junction(carla_map)
        if not junc_wps:
            print("ERROR: No junction found. Try --map Town03 or Town05")
            sys.exit(1)

        approaches = approach_waypoints(junc_wps, approach_dist=22.0)
        print(f"Junction: {len(approaches)} approach lanes found.")
        if len(approaches) < 2:
            print("WARNING: fewer than 2 approach lanes; reducing NPC count.")
            args.npcs = max(0, len(approaches) - 1)
        random.shuffle(approaches)

        # ── Junction center for BEV + spectator ────────────────────────────
        junc_center = junc_wps[0].transform.location

        # ── BEV config: centered on the junction ───────────────────────────
        span_m   = 128.0          # half of 512px × 0.5m/px = 128 m each side
        bev_cfg  = BEVConfig(
            width          = 512,
            height         = 512,
            meters_per_px  = 0.5,
            origin_x       = junc_center.x - span_m,
            origin_y       = junc_center.y - span_m,
            road_thickness = 2,
            actor_thickness= 2,
        )
        renderer = BEVRenderer(world, bev_cfg)
        renderer.build_static()
        print(f"BEV origin set to ({bev_cfg.origin_x:.1f}, {bev_cfg.origin_y:.1f})  "
              f"covering {span_m*2:.0f}m × {span_m*2:.0f}m around junction.")

        # ── Output dirs + scenario metadata ────────────────────────────────
        out_dir.mkdir(parents=True, exist_ok=True)
        writer = BEVWriter(out_dir, renderer)

        scenario = {
            "map":       world.get_map().name,
            "fps":       int(1 / settings.fixed_delta_seconds),
            "frames":    args.frames,
            "junction":  {"x": junc_center.x, "y": junc_center.y, "z": junc_center.z},
            "behaviors": args.behaviors,
            "bev":       {
                "width":         bev_cfg.width,
                "height":        bev_cfg.height,
                "meters_per_px": bev_cfg.meters_per_px,
                "origin_x":      bev_cfg.origin_x,
                "origin_y":      bev_cfg.origin_y,
            },
        }
        with open(out_dir / "scenario.json", "w") as f:
            json.dump(scenario, f, indent=2)

        # ── Spawn EGO ───────────────────────────────────────────────────────
        ego = spawn_vehicle(world, bp_lib, approaches[0].transform, role="ego")
        if ego is None:
            print("ERROR: Could not spawn ego vehicle.")
            sys.exit(1)
        actors.append(ego)
        print(f"Ego spawned  id={ego.id}  at {approaches[0].transform.location}")

        follower = WaypointFollower(
            vehicle          = ego,
            carla_map        = carla_map,
            target_speed_mps = 8.0,    # m/s  ≈ 29 km/h
            lookahead_m      = 6.0,
        )

        # ── Spawn ADVERSARIAL NPCs ──────────────────────────────────────────
        adversarial_npcs = []
        for i in range(min(args.npcs, len(approaches) - 1)):
            ap = approaches[i + 1]
            npc = spawn_vehicle(world, bp_lib, ap.transform, role=f"npc_{i}")
            if npc is None:
                print(f"  NPC {i}: spawn failed, skipping.")
                continue

            behavior = args.behaviors[i % len(args.behaviors)]
            npc.set_autopilot(True, tm.get_port())
            adv = AdversarialNPC(npc, behavior, tm)
            adversarial_npcs.append(adv)
            actors.append(npc)
            trigger_info = f"(trigger @ frame {adv.trigger_frame})" \
                           if behavior in (BEHAVIOR_SUDDEN_BRAKE, BEHAVIOR_LANE_CUT) \
                           else ""
            print(f"  NPC {i}  id={npc.id}  behavior={behavior}  {trigger_info}")

        # ── Settle physics (a few ticks before recording) ───────────────────
        set_spectator(world, junc_center)
        for _ in range(10):
            world.tick()

        # ── CSV ego trajectory log ──────────────────────────────────────────
        csv_path = out_dir / "ego_trajectory.csv"
        csv_file = csv_path.open("w", newline="")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow([
            "frame", "x", "y", "z", "yaw",
            "speed_mps", "throttle", "steer", "brake"
        ])

        print(f"\nRecording {args.frames} frames → {out_dir}/\n")

        # ── MAIN LOOP ───────────────────────────────────────────────────────
        for frame in range(args.frames):

            # 1. AI control for ego
            ctrl = follower.compute_control()
            ego.apply_control(ctrl)

            # 2. Adversarial NPC step (may override autopilot for this tick)
            for adv in adversarial_npcs:
                adv.step(frame)

            # 3. Advance simulation
            world.tick()

            # 4. Write BEV frame + annotation
            writer.write(frame, world, ego, adversarial_npcs)

            # 5. CSV row
            t   = ego.get_transform()
            v   = ego.get_velocity()
            spd = math.sqrt(v.x**2 + v.y**2 + v.z**2)
            csv_writer.writerow([
                frame,
                round(t.location.x, 3), round(t.location.y, 3), round(t.location.z, 3),
                round(t.rotation.yaw, 2),
                round(spd, 3),
                round(ctrl.throttle, 3), round(ctrl.steer, 3), round(ctrl.brake, 3),
            ])

            # 6. Console heartbeat
            if frame % 50 == 0:
                alive_npcs = sum(1 for a in adversarial_npcs if a.vehicle.is_alive)
                print(
                    f"  frame={frame:04d}  "
                    f"x={t.location.x:7.2f}  y={t.location.y:7.2f}  "
                    f"yaw={t.rotation.yaw:6.1f}°  speed={spd:.2f} m/s  "
                    f"npcs_alive={alive_npcs}"
                )

            time.sleep(0.01)

        print(f"\nDone.  Output: {out_dir.resolve()}")

    except KeyboardInterrupt:
        print("\nInterrupted.")

    finally:
        print("Cleaning up …")
        for a in actors:
            if a is not None and a.is_alive:
                a.destroy()
        if csv_file:
            csv_file.close()
        if old_settings:
            world.apply_settings(old_settings)
        print("Done.")


if __name__ == "__main__":
    main()
