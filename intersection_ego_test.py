import carla
import random
import time
import csv
import math
import sys


def find_junction_spawn(world):
    """
    Find a spawn transform near a junction.
    We generate waypoints and look for one with is_junction=True.
    """
    carla_map = world.get_map()
    waypoints = carla_map.generate_waypoints(5.0)

    junction_wps = [wp for wp in waypoints if wp.is_junction]
    if not junction_wps:
        print("No junction waypoint found. Falling back to regular spawn point.")
        spawns = carla_map.get_spawn_points()
        return random.choice(spawns) if spawns else None

    chosen_wp = random.choice(junction_wps)
    return chosen_wp.transform


def set_topdown_spectator(world, vehicle, z=45.0):
    spectator = world.get_spectator()
    vehicle_transform = vehicle.get_transform()
    vehicle_loc = vehicle_transform.location

    spectator_transform = carla.Transform(
        vehicle_loc + carla.Location(z=z),
        carla.Rotation(pitch=-90, yaw=0, roll=0)
    )
    spectator.set_transform(spectator_transform)


def main():
    vehicle = None
    csv_file = None

    try:
        client = carla.Client("localhost", 2000)
        client.set_timeout(10.0)
        world = client.get_world()

        print("Connected to CARLA. Map:", world.get_map().name)

    except Exception as e:
        print("Failed to connect to CARLA:", e)
        sys.exit(1)

    old_settings = world.get_settings()

    try:
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 0.05
        world.apply_settings(settings)
        print("Synchronous mode enabled.")

        bp_lib = world.get_blueprint_library()

        vehicle_candidates = (
            bp_lib.filter("vehicle.tesla.model3")
            or bp_lib.filter("vehicle.audi.tt")
            or bp_lib.filter("vehicle.*")
        )
        vehicle_bp = vehicle_candidates[0]

        spawn_transform = find_junction_spawn(world)
        if spawn_transform is None:
            print("No valid spawn transform found.")
            return

        vehicle = world.try_spawn_actor(vehicle_bp, spawn_transform)
        if vehicle is None:
            print("try_spawn_actor failed. Trying regular spawn at first map spawn point.")
            spawns = world.get_map().get_spawn_points()
            if not spawns:
                print("No spawn points available.")
                return
            vehicle = world.spawn_actor(vehicle_bp, spawns[0])

        print("Spawned ego vehicle:", vehicle.id, vehicle.type_id)

        csv_file = open("ego_trajectory.csv", "w", newline="")
        writer = csv.writer(csv_file)
        writer.writerow(["frame", "x", "y", "z", "yaw", "speed_mps", "throttle", "steer", "brake"])

        for i in range(150):
            control = carla.VehicleControl(
                throttle=0.35,
                steer=0.0,
                brake=0.0
            )
            vehicle.apply_control(control)

            world.tick()
            set_topdown_spectator(world, vehicle)

            transform = vehicle.get_transform()
            velocity = vehicle.get_velocity()
            speed = math.sqrt(velocity.x**2 + velocity.y**2 + velocity.z**2)

            writer.writerow([
                i,
                transform.location.x,
                transform.location.y,
                transform.location.z,
                transform.rotation.yaw,
                speed,
                control.throttle,
                control.steer,
                control.brake
            ])

            print(
                f"frame={i:03d} "
                f"x={transform.location.x:.2f} "
                f"y={transform.location.y:.2f} "
                f"yaw={transform.rotation.yaw:.1f} "
                f"speed={speed:.2f} m/s"
            )

            time.sleep(0.01)

        print("Done. Trajectory saved to ego_trajectory.csv")

    finally:
        print("Cleaning up...")
        if csv_file is not None:
            csv_file.close()
        if vehicle is not None:
            vehicle.destroy()
        world.apply_settings(old_settings)
        print("Restored world settings.")


if __name__ == "__main__":
    main()  