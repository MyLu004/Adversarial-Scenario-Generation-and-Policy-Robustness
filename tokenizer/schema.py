"""
schema.py  —  Token format specification for Scene Tokenizer
-------------------------------------------------------------
Every scene frame is encoded as a 2-D tensor of shape:
    (MAX_TOKENS, TOKEN_DIM)
with a paired boolean padding mask of shape (MAX_TOKENS,).

Token layout (MAX_TOKENS = 70):
    Slots  0       : ego vehicle         (always present)
    Slots  1 – 19  : NPC vehicles        (up to 19, sorted by distance to ego)
    Slots 20 – 49  : Pedestrians         (up to 30, sorted by distance to ego)
    Slots 50 – 69  : Traffic lights      (up to 20, sorted by distance to ego)

Token feature vector (TOKEN_DIM = 13):
    Index  Name            Range       Notes
    ─────────────────────────────────────────────────────────
    0      x_norm          [-1, 1]     (agent_x - ego_x) / MAX_RANGE_M
    1      y_norm          [-1, 1]     (agent_y - ego_y) / MAX_RANGE_M
    2      cos_yaw         [-1, 1]     cos of agent heading (yaw in CARLA degrees)
    3      sin_yaw         [-1, 1]     sin of agent heading
    4      speed_norm      [ 0, 1]     speed_mps / MAX_SPEED_MPS
    5      length_norm     [ 0, 1]     bbox_x*2 / MAX_LENGTH_M
    6      width_norm      [ 0, 1]     bbox_y*2 / MAX_WIDTH_M
    7      is_ego          {0, 1}      1 only for ego vehicle (slot 0)
    8      is_vehicle      {0, 1}      1 for all vehicles including ego
    9      is_pedestrian   {0, 1}      1 for pedestrians
    10     is_light        {0, 1}      1 for traffic lights
    11     occluded        {0, 1}      geometric occlusion flag (0 for lights)
    12     light_state     {-1, 0, 1}  Red=-1  Yellow/Off=0  Green=1
                                       (always 0 for non-light tokens)
"""

# ── Token dimensions ──────────────────────────────────────────
TOKEN_DIM = 13

# Field indices (use these names in code, not raw integers)
X_NORM        = 0
Y_NORM        = 1
COS_YAW       = 2
SIN_YAW       = 3
SPEED_NORM    = 4
LENGTH_NORM   = 5
WIDTH_NORM    = 6
IS_EGO        = 7
IS_VEHICLE    = 8
IS_PEDESTRIAN = 9
IS_LIGHT      = 10
OCCLUDED      = 11
LIGHT_STATE   = 12

FIELD_NAMES = [
    "x_norm", "y_norm", "cos_yaw", "sin_yaw",
    "speed_norm", "length_norm", "width_norm",
    "is_ego", "is_vehicle", "is_pedestrian", "is_light",
    "occluded", "light_state",
]

# ── Sequence layout ───────────────────────────────────────────
MAX_VEHICLES    = 20   # slot 0 = ego, slots 1-19 = NPCs
MAX_PEDESTRIANS = 30   # slots 20-49
MAX_LIGHTS      = 20   # slots 50-69
MAX_TOKENS      = MAX_VEHICLES + MAX_PEDESTRIANS + MAX_LIGHTS  # 70

VEHICLE_START    = 0
VEHICLE_END      = MAX_VEHICLES                               # 20
PEDESTRIAN_START = MAX_VEHICLES                               # 20
PEDESTRIAN_END   = MAX_VEHICLES + MAX_PEDESTRIANS             # 50
LIGHT_START      = MAX_VEHICLES + MAX_PEDESTRIANS             # 50
LIGHT_END        = MAX_TOKENS                                 # 70

# ── Normalization constants ───────────────────────────────────
MAX_RANGE_M   = 128.0   # agents farther than this are excluded
MAX_SPEED_MPS =  30.0   # ~108 km/h
MAX_LENGTH_M  =  10.0   # longest vehicle bbox (x-extent * 2)
MAX_WIDTH_M   =   5.0   # widest vehicle bbox (y-extent * 2)

# ── Traffic light state encodings ────────────────────────────
LIGHT_STATE_MAP = {
    "Red":     -1.0,
    "Yellow":   0.0,
    "Off":      0.0,
    "Unknown":  0.0,
    "Green":    1.0,
}
