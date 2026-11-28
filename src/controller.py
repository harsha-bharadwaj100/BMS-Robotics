import math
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

        # Level 2/3/4b walking state
        self.gait.reset()

        # Level 4c standing push-recovery stepper (completely idle during L1/L2/L3/L4b)
        self.rec_active = False
        self.rec_phase = 0.0
        self.rec_dur = self.cfg.rec_step_time
        self.rec_swing = "r"
        self.rec_l_x = 0.0
        self.rec_r_x = 0.0
        self.rec_start_l_x = 0.0
        self.rec_start_r_x = 0.0
        self.rec_target_l_x = 0.0
        self.rec_target_r_x = 0.0

    def _start_recovery_step(
        self, vx_body: float, pitch: float, square_up: bool = False
    ):
        self.rec_active = True
        self.rec_phase = 0.0
        self.rec_start_l_x = self.rec_l_x
        self.rec_start_r_x = self.rec_r_x

        if square_up:
            self.rec_dur = self.cfg.rec_square_time
            self.rec_target_l_x = 0.0
            self.rec_target_r_x = 0.0
        else:
            self.rec_dur = self.cfg.rec_step_time
            sx_t = self.cfg.rec_max_fwd if vx_body > 0 else -self.cfg.rec_max_bwd
            sb_t = (
                -self.cfg.rec_stance_back
                if vx_body > 0
                else +self.cfg.rec_stance_back
            )
            if self.rec_swing == "r":
                self.rec_target_r_x = sx_t
                self.rec_target_l_x = sb_t
            else:
                self.rec_target_l_x = sx_t
                self.rec_target_r_x = sb_t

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
        vx_body, vy_body = self.info.get_torso_body_vel(data)

        # Deadbanded sideways tilt & roll speed (stays 0 during normal L2 walking)
        roll_ex = max(0.0, abs(roll) - self.cfg.roll_deadband) * np.sign(roll)
        wx_ex = max(0.0, abs(wx) - self.cfg.wx_deadband) * np.sign(wx)

        vx = float(cmd.get("vx", 0.0))
        vy = float(cmd.get("vy", 0.0))
        yaw_rate = float(cmd.get("yaw_rate", 0.0))
        lift_cmd = cmd.get("lift_foot", None)

        # --- 1. Choose mode: Walking vs Standing Recovery Step (L4c) vs Stand/Lift (L1) ---
        g = (
            self.gait.step(dt, vx, vy, yaw_rate, yaw, roll=roll, vy_body=vy_body)
            if (lift_cmd is None and not self.rec_active)
            else {"active": False}
        )
        walking = g["active"]

        # Trigger L4c recovery step only when standing still (past settle time) and hit by a >0.44 m/s impulse
        if (
            (not walking)
            and (lift_cmd is None)
            and (not self.rec_active)
            and (self.t > 1.0)
        ):
            if abs(vx_body) > self.cfg.rec_trigger_vx:
                self.rec_swing = "r"
                self._start_recovery_step(vx_body, pitch, square_up=False)

        if walking:
            lx = (
                self.cfg.foot_x_offset
                + g["x_bias_scale"] * self.cfg.walk_x_bias
                + g["l_dx"]
            )
            ly = -g["sway_y"] + g["l_dy"]
            lz = -self.cfg.stand_height + g["l_dz"]
            lyaw = g["l_yaw"]

            rx = (
                self.cfg.foot_x_offset
                + g["x_bias_scale"] * self.cfg.walk_x_bias
                + g["r_dx"]
            )
            ry = -g["sway_y"] + g["r_dy"]
            rz = -self.cfg.stand_height + g["r_dz"]
            ryaw = g["r_yaw"]

            # Sideways push-catch: widens only the outward foot when roll/wx exceeds deadband
            catch_dy = float(
                np.clip(
                    -self.cfg.kp_step_roll * roll_ex - self.cfg.kd_step_roll * wx_ex,
                    -0.04,
                    0.04,
                )
            )
            ly += max(0.0, catch_dy)
            ry += min(0.0, catch_dy)

            cur_lift_l = g["l_dz"]
            cur_lift_r = g["r_dz"]
            arm_swing = g["arm_swing"]

        elif self.rec_active:
            # Fast reactive recovery step for large standing pushes (L4c)
            self.rec_phase += dt / self.rec_dur
            s = min(1.0, self.rec_phase)
            prog = s * s * (3.0 - 2.0 * s)

            self.rec_l_x = (
                self.rec_start_l_x + (self.rec_target_l_x - self.rec_start_l_x) * prog
            )
            self.rec_r_x = (
                self.rec_start_r_x + (self.rec_target_r_x - self.rec_start_r_x) * prog
            )

            lift_arc = self.cfg.rec_lift_height * (math.sin(math.pi * s) ** 0.6)
            sway_dir = (
                +1.0 if self.rec_swing == "r" else -1.0
            )  # shift toward stance foot
            sway_y = sway_dir * self.cfg.rec_sway_y * (math.sin(math.pi * s) ** 0.5)

            cur_lift_l = lift_arc if self.rec_swing == "l" else 0.0
            cur_lift_r = lift_arc if self.rec_swing == "r" else 0.0

            lx = self.cfg.foot_x_offset + self.rec_l_x
            ly = -sway_y
            lz = -self.cfg.stand_height + cur_lift_l
            lyaw = 0.0

            rx = self.cfg.foot_x_offset + self.rec_r_x
            ry = -sway_y
            rz = -self.cfg.stand_height + cur_lift_r
            ryaw = 0.0
            arm_swing = 0.0

            if self.rec_phase >= 1.0:
                self.rec_l_x = self.rec_target_l_x
                self.rec_r_x = self.rec_target_r_x
                self.rec_swing = "l" if self.rec_swing == "r" else "r"
                if (
                    abs(vx_body) > self.cfg.rec_stop_vx
                    or abs(pitch) > self.cfg.rec_pitch_stop
                ):
                    self._start_recovery_step(vx_body, pitch, square_up=False)
                elif abs(self.rec_l_x) > 0.012 or abs(self.rec_r_x) > 0.012:
                    self._start_recovery_step(0.0, 0.0, square_up=True)
                else:
                    self.rec_active = False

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
        if self.rec_active:
            p_err = pitch + self.cfg.rec_kvx_lean * vx_body
            u_pitch = (
                self.cfg.rec_kp_ankle_pitch * p_err
                + self.cfg.rec_kd_ankle_pitch * wy
            )
            u_hip = (
                self.cfg.rec_kp_hip_pitch * p_err + self.cfg.rec_kd_hip_pitch * wy
            )
            arm_pitch_delta = (
                self.cfg.rec_kp_arm_pitch * p_err + self.cfg.rec_kd_arm_pitch * wy
            )
        else:
            u_pitch = self.cfg.kp_ankle_pitch * pitch + self.cfg.kd_ankle_pitch * wy
            u_hip = self.cfg.kp_hip_pitch * pitch + self.cfg.kd_hip_pitch * wy
            arm_pitch_delta = self.cfg.kp_arm_pitch * pitch + self.cfg.kd_arm_pitch * wy
        u_roll = roll_scale * (
            self.cfg.kp_ankle_roll * roll + self.cfg.kd_ankle_roll * wx
        )

        # Extra sideways push-recovery (gated by both deadbands)
        u_roll += (
            self.cfg.kp_ank_push_roll * roll_ex + self.cfg.kd_ank_push_roll * wx_ex
        )
        u_hip_roll = self.cfg.kp_hip_roll * roll_ex + self.cfg.kd_hip_roll * wx_ex
        u_arm_roll = self.cfg.kp_arm_roll * roll_ex + self.cfg.kd_arm_roll * wx_ex

        if cur_lift_l < 0.005:
            targets["l_ank_pitch"] -= DEFAULT_LEG_SIGNS["l"]["ank_pitch"] * u_pitch
            targets["l_ank_roll"] += DEFAULT_LEG_SIGNS["l"]["ank_roll"] * u_roll
            targets["l_hip_pitch"] -= DEFAULT_LEG_SIGNS["l"]["hip_pitch"] * u_hip
            targets["l_hip_roll"] -= u_hip_roll
        if cur_lift_r < 0.005:
            targets["r_ank_pitch"] -= DEFAULT_LEG_SIGNS["r"]["ank_pitch"] * u_pitch
            targets["r_ank_roll"] += DEFAULT_LEG_SIGNS["r"]["ank_roll"] * u_roll
            targets["r_hip_pitch"] -= DEFAULT_LEG_SIGNS["r"]["hip_pitch"] * u_hip
            targets["r_hip_roll"] -= u_hip_roll

        # Arms: pitch push balance + leg counter-swing + sideways push reaction
        targets["l_sho_pitch"] = ARM_SIGNS["l"]["sho_pitch"] * (
            self.cfg.nominal_sho_pitch - arm_pitch_delta + arm_swing
        )
        targets["r_sho_pitch"] = ARM_SIGNS["r"]["sho_pitch"] * (
            self.cfg.nominal_sho_pitch - arm_pitch_delta - arm_swing
        )
        targets["l_sho_roll"] = (
            ARM_SIGNS["l"]["sho_roll"] * self.cfg.nominal_sho_roll - u_arm_roll
        )
        targets["r_sho_roll"] = (
            ARM_SIGNS["r"]["sho_roll"] * self.cfg.nominal_sho_roll - u_arm_roll
        )
        for side in ("l", "r"):
            targets[f"{side}_el"] = ARM_SIGNS[side]["el"] * self.cfg.nominal_elbow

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
            vel_lim = (
                self.cfg.rec_max_joint_vel
                if self.rec_active
                else self.cfg.max_joint_vel
            )
            max_dq = vel_lim * dt
            ctrl = self.prev_ctrl + np.clip(ctrl - self.prev_ctrl, -max_dq, max_dq)
            self.prev_ctrl = ctrl.copy()

        return ctrl
