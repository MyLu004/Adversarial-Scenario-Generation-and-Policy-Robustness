import cv2
import math
from .geometry import world_to_bev, yaw_deg_to_image_rad, oriented_box_corners

# Draw bounding boxes of all vehicles in the world onto the BEV image.
def draw_vehicle_boxes(img, world, origin_x, origin_y, mpp, thickness=2):
    """
    Draw all vehicle bounding boxes onto img (in-place).
    """
    width = img.shape[1]
    height = img.shape[0]

    vehicles = world.get_actors().filter("vehicle.*")
    # Draw each vehicle's bounding box if it's within the BEV image bounds (with some margin).
    for a in vehicles:
        tr = a.get_transform()
        loc = tr.location
        
        # Convert world coordinates to BEV image coordinates.
        cx, cy = world_to_bev(loc.x, loc.y, origin_x, origin_y, mpp)
        if not (-50 <= cx <= width+50 and -50 <= cy <= height+50):
            continue

        # Get the bounding box dimensions and orientation.
        bb = a.bounding_box
        length = bb.extent.x * 2.0
        width_m = bb.extent.y * 2.0
        yaw = yaw_deg_to_image_rad(tr.rotation.yaw)

        pts = oriented_box_corners(cx, cy, length, width_m, yaw, mpp)
        cv2.polylines(img, [pts], isClosed=True, color=(0, 255, 0), thickness=thickness)


# Draw the ego vehicle's bounding box in a different color to highlight it.
def draw_ego_highlight(img, ego_vehicle, origin_x, origin_y, mpp, thickness=3):
    """
    Draw ego vehicle box in a different color.
    """
    import cv2
    tr = ego_vehicle.get_transform()
    loc = tr.location
    cx, cy = world_to_bev(loc.x, loc.y, origin_x, origin_y, mpp)

    bb = ego_vehicle.bounding_box
    length = bb.extent.x * 2.0
    width_m = bb.extent.y * 2.0
    yaw = yaw_deg_to_image_rad(tr.rotation.yaw)

    pts = oriented_box_corners(cx, cy, length, width_m, yaw, mpp)
    cv2.polylines(img, [pts], isClosed=True, color=(0, 0, 255), thickness=thickness)


def draw_pedestrian_dots(img, world, origin_x, origin_y, mpp,
                         radius_m: float = 0.4, color=(0, 255, 255)):
    """
    Draw pedestrians as filled circles on the BEV image.
    Yellow (0,255,255) by default so they stand out from green vehicles.
    radius_m: approximate shoulder width in metres → converted to pixels.
    """
    width  = img.shape[1]
    height = img.shape[0]
    radius_px = max(2, int(radius_m / mpp))

    pedestrians = world.get_actors().filter("walker.pedestrian.*")
    for p in pedestrians:
        loc = p.get_transform().location
        cx, cy = world_to_bev(loc.x, loc.y, origin_x, origin_y, mpp)
        if not (0 <= cx < width and 0 <= cy < height):
            continue
        cv2.circle(img, (cx, cy), radius_px, color, -1)


def is_occluded(ego_loc, target_loc, occluder_locs_radii) -> bool:
    """
    Geometric ray-circle occlusion check (2-D, XY plane).
    Returns True if any occluder disk blocks the line-of-sight from ego to target.

    occluder_locs_radii: list of (carla.Location, radius_m) for every other actor.
    """
    dx   = target_loc.x - ego_loc.x
    dy   = target_loc.y - ego_loc.y
    dist = math.sqrt(dx * dx + dy * dy)
    if dist < 0.1:
        return False

    ux, uy = dx / dist, dy / dist          # unit ray direction

    for occ_loc, radius in occluder_locs_radii:
        ox = occ_loc.x - ego_loc.x
        oy = occ_loc.y - ego_loc.y

        t = ox * ux + oy * uy              # project occluder onto ray
        if t <= 0.5 or t >= dist - 0.5:   # not between ego and target
            continue

        perp = math.sqrt((ox - t * ux) ** 2 + (oy - t * uy) ** 2)
        if perp < radius:
            return True
    return False
