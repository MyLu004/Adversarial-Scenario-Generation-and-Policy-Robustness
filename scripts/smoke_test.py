# smoke_test.py
import carla, random, time, sys

def main():
    try:

        #Connect to CARLA server
        client = carla.Client("localhost", 2000)
        client.set_timeout(10.0)
        world = client.get_world() # get world object from CARLA server


        #print if connected and show map name
        print("Connected to CARLA. Map:", world.get_map().name)
    except Exception as e: #raise error if connection fails
        print("Failed to connect to CARLA:", e)
        sys.exit(1)

    # Make synchronous mode for deterministic stepping
    settings = world.get_settings()
    old_settings = settings
    try:
        settings.synchronous_mode = True # enable synchronous mode

        # synchronous mode requires fixed_delta_seconds to control tick rate
        # only advance when call world.tick(), so we can control how fast the simulation runs
        settings.fixed_delta_seconds = 0.05  # 20 Hz
        world.apply_settings(settings)
        print("Synchronous mode enabled (fixed_delta_seconds=0.05)")

        bp_lib = world.get_blueprint_library()

        # get spawn points and a vehicle blueprint
        spawn_points = world.get_map().get_spawn_points()
        vehicle_bp = None
        # choose a common vehicle blueprint (fall back if not found)
        for name in ("vehicle.tesla.model3", "vehicle.audi.tt", "vehicle.tesla.cybertruck"):
            matches = bp_lib.filter(name)
            if matches:
                vehicle_bp = matches[0]
                break
        if vehicle_bp is None:
            vehicle_bp = bp_lib.filter("vehicle.*")[0]

        if not spawn_points:
            print("No spawn points available on this map.")
            return

        spawn_point = random.choice(spawn_points)

        #spawn ego vehicle at random spawn point
        vehicle = world.try_spawn_actor(vehicle_bp, spawn_point)
        if vehicle is None:
            # fallback: force spawn at first point
            vehicle = world.spawn_actor(vehicle_bp, spawn_points[0])
        print("Spawned vehicle id=", vehicle.id, "type=", vehicle.type_id)

        try:
            # Accelerate forward with throttle=0.5 and no steering
            for i in range(100):
                world.tick()
                v = vehicle.get_velocity()
                speed = (v.x**2 + v.y**2 + v.z**2)**0.5
                print(f"Step {i:03d} — speed m/s: {speed:.2f}")
                time.sleep(0.01)  # small sleep so prints are readable
        # clean up: destroy vehicle
        # prevent zombie actors if something goes wrong in the loop
        finally:
            print("Destroying vehicle...")
            vehicle.destroy()

    finally:
        # restore old settings
        world.apply_settings(old_settings)
        print("Restored world settings; synchronous mode disabled.")

if __name__ == "__main__":
    main()
