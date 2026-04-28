import numpy as np
import cv2
from .geometry import world_to_bev

def rasterize_lane_centerlines(world, width, height, origin_x, origin_y, mpp, thickness=1):
    """
    Draw lane centerlines by sampling waypoints.
    Returns a BGR image (uint8).
    """
    img = np.zeros((height, width, 3), dtype=np.uint8)
    carla_map = world.get_map()

    # sample every 2m on all drivable lanes
    waypoints = carla_map.generate_waypoints(distance=2.0)
    for w in waypoints:
        loc = w.transform.location
        px, py = world_to_bev(loc.x, loc.y, origin_x, origin_y, mpp)
        if 0 <= px < width and 0 <= py < height:
            img[py, px] = (180, 180, 180)

    if thickness > 1:
        # thicken lines a bit
        kernel = np.ones((thickness, thickness), np.uint8)
        img = cv2.dilate(img, kernel, iterations=1)

    return img
