import os, random, time
import cv2
import carla

from bev.config import BEVConfig
from bev.bev_renderer import BEVRenderer

def main():
    client = carla.Client("localhost", 2000)
    client.set_timeout(10.0)
    world = client.get_world()

    # sync mode
    old = world.get_settings()
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.05
    world.apply_settings(settings)

    vehicle = None
    try:
        bp_lib = world.get_blueprint_library()
        spawn_points = world.get_map().get_spawn_points()
        vehicle_bp = bp_lib.filter("vehicle.tesla.model3")[0]
        vehicle = world.try_spawn_actor(vehicle_bp, random.choice(spawn_points))
        if vehicle is None:
            vehicle = world.spawn_actor(vehicle_bp, spawn_points[0])

        renderer = BEVRenderer(world, BEVConfig(
            width=512, height=512, meters_per_px=0.5,
            origin_x=-300, origin_y=-300
        ))
        renderer.build_static()

        os.makedirs("out_bev", exist_ok=True)

        for i in range(50):
            world.tick()
            bev = renderer.render(ego_vehicle=vehicle)
            cv2.imwrite(f"out_bev/bev_{i:03d}.png", bev)
            print("saved", i)

        print("Done. Check out_bev/")

    finally:
        if vehicle is not None:
            vehicle.destroy()
        world.apply_settings(old)

if __name__ == "__main__":
    main()
