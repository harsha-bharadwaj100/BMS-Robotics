import numpy as np
import mujoco
from src.config import ControlConfig
from src.op3_model import OP3ModelInfo, DEFAULT_LEG_SIGNS, ARM_SIGNS
from src.ik import solve_leg_ik


def smoothstep(u: float) -> float:
    """Smooth 0->1 ramp with zero start/end velocity."""
    u = max(0.0, min(1.0, u))
    return u * u * (3.0 - 2.0 * u)


class OP3Controller:
    def __init__(self, model: mujoco.MjModel, cfg: ControlConfig | None = None):
        self.cfg = cfg or ControlConfig()
        self.info = OP3ModelInfo(model)
        self.reset()

    def reset(self):
        self.t = 0.0
        self.prev_ctrl = np.zeros(self.info.model.nu, dtype=float)
        self.initialized = False

        # Smooth state variables for L1 foot lift
        self.com_shift_y = 0.0
        self.lift_l = 0.0
        self.lift_r = 0.0

    def step(
        self, model: mujoco.MjModel, data: mujoco.MjData, cmd: dict | None = None
    ) -> np.ndarray:
        """
        Called every 2 ms.
        cmd keys (optional): 'vx', 'vy', 'yaw_rate', 'lift_foot' ('left', 'right', or None)
        Returns actuator target array of length 20.
        """
        cmd = cmd or {}
        dt = self.cfg.dt
        self.t += dt

        roll, pitch, _yaw = self.info.get_torso_rpy(data)
        wx, wy, _wz = self.info.get_torso_angvel(data)

        # --- 1. Determine L1 weight-shift & foot-lift targets ---
        lift_cmd = cmd.get("lift_foot", None)  # "left", "right", or None

        if lift_cmd == "left":
            # Shift weight RIGHT (-y) first, then lift LEFT foot
            target_shift = -self.cfg.shift_y
            ready = abs(self.com_shift_y - target_shift) < 0.005
            target_lift_l = self.cfg.lift_height if ready else 0.0
            target_lift_r = 0.0
        elif lift_cmd == "right":
            # Shift weight LEFT (+y) first, then lift RIGHT foot
            target_shift = +self.cfg.shift_y
            ready = abs(self.com_shift_y - target_shift) < 0.005
            target_lift_l = 0.0
            target_lift_r = self.cfg.lift_height if ready else 0.0
        else:
            # Lower any lifted foot BEFORE centering weight back to 0
            target_lift_l = 0.0
            target_lift_r = 0.0
            feet_down = (self.lift_l < 0.002) and (self.lift_r < 0.002)
            target_shift = 0.0 if feet_down else self.com_shift_y

        # Smoothly slew shift and foot heights
        max_shift_step = (self.cfg.shift_y / self.cfg.shift_time) * dt
        max_lift_step = (self.cfg.lift_height / self.cfg.lift_time) * dt
        self.com_shift_y += np.clip(
            target_shift - self.com_shift_y, -max_shift_step, max_shift_step
        )
        self.lift_l += np.clip(
            target_lift_l - self.lift_l, -max_lift_step, max_lift_step
        )
        self.lift_r += np.clip(
            target_lift_r - self.lift_r, -max_lift_step, max_lift_step
        )

        # --- 2. Compute foot positions relative to each hip ---
        # Moving body by +com_shift_y means feet move by -com_shift_y in pelvis frame
        lx = self.cfg.foot_x_offset
        ly = -self.com_shift_y
        lz = -self.cfg.stand_height + self.lift_l

        rx = self.cfg.foot_x_offset
        ry = -self.com_shift_y
        rz = -self.cfg.stand_height + self.lift_r

        targets = {}
        targets.update(
            solve_leg_ik(lx, ly, lz, 0.0, self.info.l_thigh, self.info.l_shin, "l")
        )
        targets.update(
            solve_leg_ik(rx, ry, rz, 0.0, self.info.l_thigh, self.info.l_shin, "r")
        )

        # --- 3. Active balance feedback (ankles + arm momentum reaction) ---
        u_pitch = self.cfg.kp_ankle_pitch * pitch + self.cfg.kd_ankle_pitch * wy
        u_roll = self.cfg.kp_ankle_roll * roll + self.cfg.kd_ankle_roll * wx

        # Apply ankle correction only to feet on the ground
        if self.lift_l < 0.005:
            targets["l_ank_pitch"] -= DEFAULT_LEG_SIGNS["l"]["ank_pitch"] * u_pitch
            targets["l_ank_roll"] += DEFAULT_LEG_SIGNS["l"]["ank_roll"] * u_roll
        if self.lift_r < 0.005:
            targets["r_ank_pitch"] -= DEFAULT_LEG_SIGNS["r"]["ank_pitch"] * u_pitch
            targets["r_ank_roll"] += DEFAULT_LEG_SIGNS["r"]["ank_roll"] * u_roll

        # Swing arms to generate counter-torque during forward/backward pushes
        arm_pitch_delta = self.cfg.kp_arm_pitch * pitch + self.cfg.kd_arm_pitch * wy
        for side in ("l", "r"):
            s = ARM_SIGNS[side]
            targets[f"{side}_sho_pitch"] = s["sho_pitch"] * (
                self.cfg.nominal_sho_pitch - arm_pitch_delta
            )
            targets[f"{side}_sho_roll"] = s["sho_roll"] * self.cfg.nominal_sho_roll
            targets[f"{side}_el"] = s["el"] * self.cfg.nominal_elbow

        targets["head_pan"] = 0.0
        targets["head_tilt"] = 0.0

        # --- 4. Pack actuator vector + safety rate-limiting ---
        ctrl = np.zeros(self.info.model.nu, dtype=float)
        for name, val in targets.items():
            if name in self.info.act_id:
                ctrl[self.info.act_id[name]] = val

        ctrl = np.clip(ctrl, self.info.ctrl_low, self.info.ctrl_high)

        if not self.initialized:
            self.prev_ctrl = ctrl.copy()
            self.initialized = True
        else:
            max_dq = self.cfg.max_joint_vel * dt
            ctrl = self.prev_ctrl + np.clip(ctrl - self.prev_ctrl, -max_dq, max_dq)
            self.prev_ctrl = ctrl.copy()

        return ctrl
