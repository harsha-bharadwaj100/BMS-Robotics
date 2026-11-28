import math
import numpy as np
from src.op3_model import DEFAULT_LEG_SIGNS


def solve_leg_ik(
    x: float,
    y: float,
    z: float,
    yaw: float,
    l_thigh: float,
    l_shin: float,
    side: str = "l",
    signs: dict | None = None,
) -> dict[str, float]:
    """
    Analytical 6-DOF leg IK.
    Inputs:
      x, y, z : desired ankle position relative to hip center (pelvis frame, z < 0)
      yaw     : desired foot yaw angle (rad)
      side    : 'l' or 'r'
    Returns dict of actuator_name -> angle (rad).
    """
    s = (signs or DEFAULT_LEG_SIGNS)[side]

    # 1. Rotate target into hip-yaw frame
    c_yaw, s_yaw = math.cos(yaw), math.sin(yaw)
    x1 = c_yaw * x + s_yaw * y
    y1 = -s_yaw * x + c_yaw * y
    z1 = z

    # 2. Hip roll aligns leg plane with the lateral offset y1
    hip_roll = math.atan2(y1, -z1)
    r_yz = math.hypot(y1, z1)  # vertical distance inside the rolled leg plane

    # 3. 2-link planar IK (thigh + shin) with safe reach clamping
    d = math.hypot(x1, r_yz)
    d_min = abs(l_thigh - l_shin) + 1e-4
    d_max = (l_thigh + l_shin) - 1e-4
    d = max(d_min, min(d_max, d))

    # Law of cosines: knee = 0 when straight, > 0 when bent
    cos_knee = (d * d - l_thigh * l_thigh - l_shin * l_shin) / (2.0 * l_thigh * l_shin)
    cos_knee = max(-1.0, min(1.0, cos_knee))
    knee = math.acos(cos_knee)

    # Thigh angle relative to straight down
    cos_beta = (d * d + l_thigh * l_thigh - l_shin * l_shin) / (2.0 * d * l_thigh)
    cos_beta = max(-1.0, min(1.0, cos_beta))
    beta = math.acos(cos_beta)
    alpha = math.atan2(x1, r_yz)

    hip_pitch = alpha + beta
    ank_pitch = knee - hip_pitch  # keeps foot flat parallel to pelvis
    ank_roll = -hip_roll  # cancels hip roll so sole stays flat

    return {
        f"{side}_hip_yaw": s["hip_yaw"] * yaw,
        f"{side}_hip_roll": s["hip_roll"] * hip_roll,
        f"{side}_hip_pitch": s["hip_pitch"] * hip_pitch,
        f"{side}_knee": s["knee"] * knee,
        f"{side}_ank_pitch": s["ank_pitch"] * ank_pitch,
        f"{side}_ank_roll": s["ank_roll"] * ank_roll,
    }
