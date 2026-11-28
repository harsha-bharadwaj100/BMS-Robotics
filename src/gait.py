import math
import numpy as np
from src.config import ControlConfig


def _smoothstep(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return u * u * (3.0 - 2.0 * u)


def _wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class WalkGait:
    """Clean phase-based walking generator with turning and fast cadence."""

    def __init__(self, cfg: ControlConfig):
        self.cfg = cfg
        self.reset()

    def reset(self):
        self.phase = 0.0
        self.active = False
        self.blend = 0.0
        self.target_yaw = None
        self.vx_smooth = 0.0
        self.vy_smooth = 0.0
        self.yaw_rate_smooth = 0.0
        self.x_bias_scale = 1.0

    def _foot_profile(self, u: float, half_x: float, half_y: float, half_yaw: float):
        ds_half = 0.5 * self.cfg.double_support * 0.5
        sw_start = ds_half
        sw_end = 0.5 - ds_half
        sw_dur = sw_end - sw_start

        if sw_start <= u < sw_end:
            s = (u - sw_start) / sw_dur
            prog = _smoothstep(s)
            dx = -half_x + 2.0 * half_x * prog
            dy = -half_y + 2.0 * half_y * prog
            fyaw = -half_yaw + 2.0 * half_yaw * prog
            # Wider arch: zero velocity at takeoff/landing, ~2x higher early toe clearance
            lift_z = (
                self.cfg.walk_step_height * 0.5 * (1.0 - math.cos(2.0 * math.pi * s))
            )
            return dx, dy, lift_z, fyaw
        else:
            st_dur = 1.0 - sw_dur
            s = (u - sw_end) / st_dur if u >= sw_end else (u + 1.0 - sw_end) / st_dur
            dx = half_x - 2.0 * half_x * s
            dy = half_y - 2.0 * half_y * s
            fyaw = half_yaw - 2.0 * half_yaw * s
            return dx, dy, 0.0, fyaw

    def step(
        self,
        dt: float,
        vx: float,
        vy: float,
        yaw_rate: float,
        current_yaw: float,
        roll: float = 0.0,
        vy_body: float = 0.0,
    ) -> dict:
        if self.target_yaw is None:
            self.target_yaw = current_yaw

        wants_move = (abs(vx) > 1e-3) or (abs(vy) > 1e-3) or (abs(yaw_rate) > 1e-3)
        turning = abs(yaw_rate) > 1e-3

        if wants_move:
            self.active = True

        # Smooth commanded velocities
        alpha = min(1.0, dt / 0.25)
        self.vx_smooth += alpha * (vx - self.vx_smooth)
        self.vy_smooth += alpha * (vy - self.vy_smooth)
        self.yaw_rate_smooth += alpha * (yaw_rate - self.yaw_rate_smooth)

        # Drop forward lean bias smoothly when turning in place
        target_xb = 0.0 if (turning and abs(vx) < 0.02) else 1.0
        self.x_bias_scale += min(1.0, dt / 0.30) * (target_xb - self.x_bias_scale)

        # Smooth step cadence scaling: 0.42 s (0.10 m/s) -> 0.39 s (0.25 m/s)
        speed_frac = float(np.clip((abs(self.vx_smooth) - 0.10) / 0.15, 0.0, 1.0))
        cur_step_time = self.cfg.step_time + speed_frac * (
            self.cfg.fast_step_time - self.cfg.step_time
        )
        cycle_time = 2.0 * cur_step_time

        if turning:
            self.target_yaw = current_yaw

        if self.active:
            prev_phase = self.phase
            self.phase = (self.phase + dt / cycle_time) % 1.0

            crossed_ds = (prev_phase > self.phase) or (prev_phase < 0.5 <= self.phase)
            if (not wants_move) and crossed_ds and self.blend < 0.08:
                self.active = False
                self.phase = 0.0
                self.blend = 0.0

        target_blend = 1.0 if wants_move else 0.0
        blend_rate = dt / 0.35
        self.blend += float(np.clip(target_blend - self.blend, -blend_rate, blend_rate))

        if not self.active:
            return {
                "active": False,
                "sway_y": 0.0,
                "x_bias_scale": 1.0,
                "l_dx": 0.0,
                "l_dy": 0.0,
                "l_dz": 0.0,
                "l_yaw": 0.0,
                "r_dx": 0.0,
                "r_dy": 0.0,
                "r_dz": 0.0,
                "r_yaw": 0.0,
                "arm_swing": 0.0,
            }

        sway_y = (
            self.blend * self.cfg.walk_sway_y * math.sin(2.0 * math.pi * self.phase)
        )

        stance_frac = 1.0 - 0.5 * (1.0 - self.cfg.double_support)
        raw_half_x = (
            self.blend
            * stance_frac
            * cur_step_time
            * self.vx_smooth
            * self.cfg.walk_stride_gain
        )
        half_x = float(
            np.clip(raw_half_x, -self.cfg.max_half_stride_x, self.cfg.max_half_stride_x)
        )
        half_y = self.blend * stance_frac * cur_step_time * self.vy_smooth

        if turning:
            yaw_step = float(
                np.clip(
                    self.cfg.turn_yaw_gain * self.yaw_rate_smooth * cur_step_time,
                    -self.cfg.max_yaw_step,
                    self.cfg.max_yaw_step,
                )
            )
        else:
            yaw_err = _wrap_angle(self.target_yaw - current_yaw)
            yaw_step = float(
                np.clip(
                    self.cfg.kp_yaw * yaw_err,
                    -self.cfg.max_yaw_step,
                    self.cfg.max_yaw_step,
                )
            )
        half_yaw = 0.5 * self.blend * yaw_step

        r_dx, r_dy, r_dz, r_yaw = self._foot_profile(
            self.phase, half_x, half_y, half_yaw
        )
        l_dx, l_dy, l_dz, l_yaw = self._foot_profile(
            (self.phase + 0.5) % 1.0, half_x, half_y, half_yaw
        )

        arm_swing = (
            self.blend * self.cfg.walk_arm_swing * math.sin(2.0 * math.pi * self.phase)
        )

        return {
            "active": True,
            "sway_y": sway_y,
            "x_bias_scale": self.x_bias_scale,
            "l_dx": l_dx,
            "l_dy": l_dy,
            "l_dz": self.blend * l_dz,
            "l_yaw": l_yaw,
            "r_dx": r_dx,
            "r_dy": r_dy,
            "r_dz": self.blend * r_dz,
            "r_yaw": r_yaw,
            "arm_swing": arm_swing,
        }
