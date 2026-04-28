from dataclasses import dataclass

@dataclass
class BEVConfig:
    width: int = 512
    height: int = 512
    meters_per_px: float = 0.5   # 0.5m per pixel => 512px ~ 256m span
    # world origin that maps to image (0,0) in GLOBAL mode
    origin_x: float = -300.0
    origin_y: float = -300.0

    # drawing
    road_thickness: int = 1
    actor_thickness: int = 2
