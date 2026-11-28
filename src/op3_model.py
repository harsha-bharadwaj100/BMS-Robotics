import math
import mujoco
import numpy as np

# Joint sign mapping: maps our standard convention (+pitch = leg forward, +knee = bend)
# to OP3's motor directions. Verify with `tests/inspect_op3.py` and `tests/test_ik.py`!
DEFAULT_LEG_SIGNS = {
    "l": {
        "hip_yaw": -1,
        "hip_roll": -1,
        "hip_pitch": -1,
        "knee": 1,
        "ank_pitch": 1,
        "ank_roll": 1,
    },
    "r": {
        "hip_yaw": -1,
        "hip_roll": -1,
        "hip_pitch": 1,
        "knee": -1,
        "ank_pitch": -1,
        "ank_roll": 1,
    },
}

ARM_SIGNS = {
    "l": {"sho_pitch": -1, "sho_roll": -1, "el": 1},
    "r": {"sho_pitch": 1, "sho_roll": 1, "el": -1},
}


class OP3ModelInfo:
    """Extracts actuator IDs, link lengths, and body state from a MuJoCo OP3 model."""

    def __init__(self, model: mujoco.MjModel):
        self.model = model
        self.act_id = {}
        for i in range(model.nu):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
            # Store both "l_knee_act" and "l_knee" so lookup always matches
            self.act_id[name] = i
            if name.endswith("_act"):
                self.act_id[name[:-4]] = i

        self.ctrl_low = model.actuator_ctrlrange[:, 0].copy()
        self.ctrl_high = model.actuator_ctrlrange[:, 1].copy()

        # Measure exact thigh & shin lengths directly from the model at zero pose
        tmp = mujoco.MjData(model)
        mujoco.mj_resetData(model, tmp)
        mujoco.mj_forward(model, tmp)

        p_hip = self._body_pos(tmp, "l_hip_pitch_link")
        p_knee = self._body_pos(tmp, "l_knee_link")
        p_ank = self._body_pos(tmp, "l_ank_pitch_link")

        self.l_thigh = float(np.linalg.norm(p_hip - p_knee))
        self.l_shin = float(np.linalg.norm(p_knee - p_ank))
        self.hip_y = abs(float(p_hip[1]))

        self.body_torso = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, "body_link"
        )
        self.body_l_foot = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, "l_ank_roll_link"
        )
        self.body_r_foot = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, "r_ank_roll_link"
        )

    def _body_pos(self, data: mujoco.MjData, name: str) -> np.ndarray:
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
        return data.xpos[bid].copy()

    def get_torso_rpy(self, data: mujoco.MjData) -> tuple[float, float, float]:
        """Returns (roll, pitch, yaw) of the torso in radians."""
        w, x, y, z = data.xquat[self.body_torso]
        roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
        sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
        pitch = math.asin(sinp)
        yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        return roll, pitch, yaw

    def get_torso_angvel(self, data: mujoco.MjData) -> np.ndarray:
        """Returns body-frame angular velocity [wx, wy, wz] of the root/torso."""
        return data.qvel[3:6].copy()

    def get_torso_body_vel(self, data: mujoco.MjData) -> tuple[float, float]:
        """Returns torso horizontal velocity (vx, vy) in the robot's forward/left frame."""
        _r, _p, yaw = self.get_torso_rpy(data)
        vx_w, vy_w = float(data.qvel[0]), float(data.qvel[1])
        c, s = math.cos(yaw), math.sin(yaw)
        return c * vx_w + s * vy_w, -s * vx_w + c * vy_w

    def get_torso_height(self, data: mujoco.MjData) -> float:
        return float(data.xpos[self.body_torso][2])

    def get_foot_heights(self, data: mujoco.MjData) -> tuple[float, float]:
        return float(data.xpos[self.body_l_foot][2]), float(
            data.xpos[self.body_r_foot][2]
        )
