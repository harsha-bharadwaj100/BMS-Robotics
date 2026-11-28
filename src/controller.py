import numpy as np
import mujoco
from src.config import ControlConfig
from src.op3_model import OP3ModelInfo, DEFAULT_LEG_SIGNS, ARM_SIGNS
from src.ik import solve_leg_ik
from src.gait import WalkGait


class OP3Controller:
    def __init__(self, model: mujoco.MjModel, cfg: ControlConfig | None = None):
        self.cfg = cfg or ControlConfig()
        self.info = OP3ModelInfo(model)
        self.gait = WalkGait(self.cfg)
        self.reset()

    def reset(self):
        self.t = 0.0
        self.prev_ctrl = np.zeros(self.info.model.nu, dtype=float)
        self.initialized = False

        # Level 1 state
        self.com_shift_y = 0.0
        self.lift_l = 0.0
        self.lift_r = 0.0

        # Level 2+ walking state
        self.gait.reset()

    def step(
        self, model: mujoco.MjModel, data: mujoco.MjData, cmd: dict | None = None
    ) -> np.ndarray:
        """
        Called every 2 ms.
        cmd keys: 'vx', 'vy', 'yaw_rate', 'lift_foot' ('left', 'right', or None)
        Returns actuator target array of length 20.
        """
        cmd = cmd or {}
        dt = self.cfg.dt
        self.t += dt

        roll, pitch, yaw = self.info.get_torso_rpy(data)
        wx, wy, _wz = self.info.get_torso_angvel(data)

        vx = float(cmd.get("vx", 0.0))
        vy = float(cmd.get("vy", 0.0))
        yaw_rate = float(cmd.get("yaw_rate", 0.0))
        lift_cmd = cmd.get("lift_foot", None)

        # --- 1. Choose mode: Walking (L2/L3/L4) vs Stand/Lift (L1) ---
        g = (
            self.gait.step(dt, vx, vy, yaw_rate, yaw)
            if lift_cmd is None
            else {"active": False}
        )
        walking = g["active"]

        if walking:
            lx = self.cfg.foot_x_offset + self.cfg.walk_x_bias + g["l_dx"]
            ly = -g["sway_y"] + g["l_dy"]
            lz = -self.cfg.stand_height + g["l_dz"]
            lyaw = g["l_yaw"]

            rx = self.cfg.foot_x_offset + self.cfg.walk_x_bias + g["r_dx"]
            ry = -g["sway_y"] + g["r_dy"]
            rz = -self.cfg.stand_height + g["r_dz"]
            ryaw = g["r_yaw"]

            cur_lift_l = g["l_dz"]
            cur_lift_r = g["r_dz"]
            arm_swing = g["arm_swing"]
        else:
            # Exact Level 1 weight-shift & foot-lift logic
            if lift_cmd == "left":
                target_shift = -self.cfg.shift_y
                ready = abs(self.com_shift_y - target_shift) < 0.005
                target_lift_l = self.cfg.lift_height if ready else 0.0
                target_lift_r = 0.0
            elif lift_cmd == "right":
                target_shift = +self.cfg.shift_y
                ready = abs(self.com_shift_y - target_shift) < 0.005
                target_lift_l = 0.0
                target_lift_r = self.cfg.lift_height if ready else 0.0
            else:
                target_lift_l = 0.0
                target_lift_r = 0.0
                feet_down = (self.lift_l < 0.002) and (self.lift_r < 0.002)
                target_shift = 0.0 if feet_down else self.com_shift_y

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

            lx, ly, lz, lyaw = (
                self.cfg.foot_x_offset,
                -self.com_shift_y,
                -self.cfg.stand_height + self.lift_l,
                0.0,
            )
            rx, ry, rz, ryaw = (
                self.cfg.foot_x_offset,
                -self.com_shift_y,
                -self.cfg.stand_height + self.lift_r,
                0.0,
            )
            cur_lift_l, cur_lift_r = self.lift_l, self.lift_r
            arm_swing = 0.0

        # --- 2. Analytical 6-DOF Leg IK ---
        targets = {}
        targets.update(
            solve_leg_ik(lx, ly, lz, lyaw, self.info.l_thigh, self.info.l_shin, "l")
        )
        targets.update(
            solve_leg_ik(rx, ry, rz, ryaw, self.info.l_thigh, self.info.l_shin, "r")
        )

        # --- 3. Active balance feedback (ankles + hips + arms) ---
        roll_scale = self.cfg.walk_roll_scale if walking else 1.0
        u_pitch = self.cfg.kp_ankle_pitch * pitch + self.cfg.kd_ankle_pitch * wy
        u_roll = roll_scale * (
            self.cfg.kp_ankle_roll * roll + self.cfg.kd_ankle_roll * wx
        )
        u_hip = self.cfg.kp_hip_pitch * pitch + self.cfg.kd_hip_pitch * wy

        if cur_lift_l < 0.005:
            targets["l_ank_pitch"] -= DEFAULT_LEG_SIGNS["l"]["ank_pitch"] * u_pitch
            targets["l_ank_roll"] += DEFAULT_LEG_SIGNS["l"]["ank_roll"] * u_roll
            targets["l_hip_pitch"] -= DEFAULT_LEG_SIGNS["l"]["hip_pitch"] * u_hip
        if cur_lift_r < 0.005:
            targets["r_ank_pitch"] -= DEFAULT_LEG_SIGNS["r"]["ank_pitch"] * u_pitch
            targets["r_ank_roll"] += DEFAULT_LEG_SIGNS["r"]["ank_roll"] * u_roll
            targets["r_hip_pitch"] -= DEFAULT_LEG_SIGNS["r"]["hip_pitch"] * u_hip

        # Arms: pitch counter-balance + opposite leg-swing cancellation
        arm_pitch_delta = self.cfg.kp_arm_pitch * pitch + self.cfg.kd_arm_pitch * wy
        targets["l_sho_pitch"] = ARM_SIGNS["l"]["sho_pitch"] * (
            self.cfg.nominal_sho_pitch - arm_pitch_delta + arm_swing
        )
        targets["r_sho_pitch"] = ARM_SIGNS["r"]["sho_pitch"] * (
            self.cfg.nominal_sho_pitch - arm_pitch_delta - arm_swing
        )
        for side in ("l", "r"):
            s = ARM_SIGNS[side]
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
