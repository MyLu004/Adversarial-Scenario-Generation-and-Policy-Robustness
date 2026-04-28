import numpy as np
from .config import BEVConfig
from .rasterize_map import rasterize_lane_centerlines
from .rasterize_actors import draw_vehicle_boxes, draw_ego_highlight, draw_pedestrian_dots

class BEVRenderer:
    """
    Global BEV renderer:
    - static base map (lane centerlines) is cached
    - each tick overlays dynamic actors
    """
    def __init__(self, world, cfg: BEVConfig):
        self.world = world
        self.cfg = cfg
        self._base = None

    def build_static(self):
        self._base = rasterize_lane_centerlines(
            self.world,
            width=self.cfg.width,
            height=self.cfg.height,
            origin_x=self.cfg.origin_x,
            origin_y=self.cfg.origin_y,
            mpp=self.cfg.meters_per_px,
            thickness=self.cfg.road_thickness,
        )

    def render(self, ego_vehicle=None):
        if self._base is None:
            self.build_static()

        img = self._base.copy()
        draw_vehicle_boxes(
            img, self.world,
            origin_x=self.cfg.origin_x,
            origin_y=self.cfg.origin_y,
            mpp=self.cfg.meters_per_px,
            thickness=self.cfg.actor_thickness,
        )
        draw_pedestrian_dots(
            img, self.world,
            origin_x=self.cfg.origin_x,
            origin_y=self.cfg.origin_y,
            mpp=self.cfg.meters_per_px,
        )
        if ego_vehicle is not None:
            draw_ego_highlight(
                img, ego_vehicle,
                origin_x=self.cfg.origin_x,
                origin_y=self.cfg.origin_y,
                mpp=self.cfg.meters_per_px,
            )
        return img
