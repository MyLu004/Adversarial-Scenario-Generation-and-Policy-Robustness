import math
import numpy as np

def world_to_bev(x: float, y: float, origin_x: float, origin_y: float, mpp: float):
    """
    Convert CARLA world (meters) -> image pixel coords.
    Image coords: x right, y down.
    """
    px = int((x - origin_x) / mpp)
    py = int((y - origin_y) / mpp)
    return px, py

def yaw_deg_to_image_rad(yaw_deg: float):
    """
    CARLA yaw: degrees, CCW around +Z, with +X forward.
    Image: y axis is down, so we flip sign to match screen coordinates.
    """
    return -math.radians(yaw_deg)

def oriented_box_corners(cx_px, cy_px, length_m, width_m, yaw_rad, mpp):
    """
    Return 4 corners of an oriented rectangle in pixel coords.
    length_m: actor bbox length (x extent * 2)
    width_m:  actor bbox width  (y extent * 2)
    """
    # rectangle in meters around center
    rect = np.array([
        [-length_m/2, -width_m/2],
        [ length_m/2, -width_m/2],
        [ length_m/2,  width_m/2],
        [-length_m/2,  width_m/2],
    ], dtype=np.float32)

    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    R = np.array([[c, -s],
                  [s,  c]], dtype=np.float32)

    pts_m = rect @ R.T
    # meters -> pixels
    pts_px = np.empty_like(pts_m)
    pts_px[:, 0] = pts_m[:, 0] / mpp + cx_px
    pts_px[:, 1] = pts_m[:, 1] / mpp + cy_px
    return pts_px.astype(np.int32)
