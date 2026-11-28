import math
import numpy as np
from src.config import ControlConfig


def _smoothstep(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return u * u * (3.0 - 2.0 * u)


def _wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class WalkGait:
    """Phase-based walking generator with double support, smooth foot lift, and clean stop."""

    def __init__(self, cfg: ControlConfig):
        self.cfg = cfg
        self.reset()

    def reset(self):
        self.phase = (
            0.0  # Normalized full cycle in [0, 1): 0..0.5 = R swing, 0.5..1 = L swing
        )
        self.active = False  # True while walking or finishing a step to stop
        self.blend = 0.0  # Smooth 0->1 fade-in/fade-out of walking sway & stride
        self.target_yaw = None  # Heading lock (initialized on first step)
        self.vx_smooth = 0.0
        self.vy_smooth = 0.0
        self.yaw_rate_smooth = 0.0

    def _foot_profile(self, u: float, half_x: float, half_y: float, half_yaw: float):
        """
        Given foot-local cycle phase u in [0, 1):
          - Swing happens in the middle of [0, 0.5)
          - Stance happens across the rest of the cycle (zero relative slip in double support)
        Returns (dx, dy, lift_z, foot_yaw, is_swing).
        """
        ds_half = (
            0.5 * self.cfg.double_support * 0.5
        )  # half of double-support in full-cycle units
        sw_start = ds_half
        sw_end = 0.5 - ds_half
        sw_dur = sw_end - sw_start

        if sw_start <= u < sw_end:
            s = (u - sw_start) / sw_dur
            prog = _smoothstep(s)
            dx = -half_x + 2.0 * half_x * prog
            dy = -half_y + 2.0 * half_y * prog
            fyaw = -half_yaw + 2.0 * half_yaw * prog
            # Raised-cosine arch: 0 height & 0 velocity at takeoff and landing
            lift_z = (
                self.cfg.walk_step_height * 0.5 * (1.0 - math.cos(2.0 * math.pi * s))
            )
            return dx, dy, lift_z, fyaw, True
        else:
            # Stance phase: linear sweep from +half to -half
            st_dur = 1.0 - sw_dur
            if u >= sw_end:
                s = (u - sw_end) / st_dur
            else:
                s = (u + 1.0 - sw_end) / st_dur
            dx = half_x - 2.0 * half_x * s
            dy = half_y - 2.0 * half_y * s
            fyaw = half_yaw - 2.0 * half_yaw * s
            return dx, dy, 0.0, fyaw, False

    def step(
        self, dt: float, vx: float, vy: float, yaw_rate: float, current_yaw: float
    ) -> dict:
        if self.target_yaw is None:
            self.target_yaw = current_yaw

        wants_move = (abs(vx) > 1e-3) or (abs(vy) > 1e-3) or (abs(yaw_rate) > 1e-3)

        if wants_move:
            self.active = True
            self.target_yaw = _wrap_angle(self.target_yaw + yaw_rate * dt)

        # Smooth commanded velocities so acceleration/deceleration never jerks the torso
        alpha = min(1.0, dt / 0.25)
        self.vx_smooth += alpha * (vx - self.vx_smooth)
        self.vy_smooth += alpha * (vy - self.vy_smooth)
        self.yaw_rate_smooth += alpha * (yaw_rate - self.yaw_rate_smooth)

        # Advance gait cycle while active
        if self.active:
            cycle_time = 2.0 * self.cfg.step_time
            prev_phase = self.phase
            self.phase = (self.phase + dt / cycle_time) % 1.0

            # Stop cleanly only when both feet are on the ground (phase crosses 0.0 or 0.5)
            crossed_ds = (prev_phase > self.phase) or (prev_phase < 0.5 <= self.phase)
            if (not wants_move) and crossed_ds and self.blend < 0.08:
                self.active = False
                self.phase = 0.0
                self.blend = 0.0

        # Smoothly ramp walking amplitude up on start, down on stop
        target_blend = 1.0 if wants_move else 0.0
        blend_rate = dt / 0.35
        self.blend += np.clip(target_blend - self.blend, -blend_rate, blend_rate)

        if not self.active:
            return {
                "active": False,
                "sway_y": 0.0,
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

        # Lateral CoM sway: +y puts weight on LEFT foot (R swings), -y puts weight on RIGHT foot (L swings)
        sway_y = (
            self.blend * self.cfg.walk_sway_y * math.sin(2.0 * math.pi * self.phase)
        )

        # Compute stride half-amplitudes so stance foot speed matches vx/vy (no sliding)
        stance_frac = 1.0 - 0.5 * (1.0 - self.cfg.double_support)
        half_x = (
            self.blend
            * stance_frac
            * self.cfg.step_time
            * self.vx_smooth
            * self.cfg.walk_stride_gain
        )
        half_y = self.blend * stance_frac * self.cfg.step_time * self.vy_smooth

        # Heading (yaw) correction to eliminate sideways drift
        yaw_err = _wrap_angle(self.target_yaw - current_yaw)
        yaw_step = np.clip(
            self.cfg.kp_yaw * yaw_err + self.yaw_rate_smooth * self.cfg.step_time,
            -self.cfg.max_yaw_step,
            self.cfg.max_yaw_step,
        )
        half_yaw = 0.5 * self.blend * yaw_step

        # Right foot swings during phase in [0, 0.5); Left foot swings during [0.5, 1.0)
        r_dx, r_dy, r_dz, r_yaw, _ = self._foot_profile(
            self.phase, half_x, half_y, half_yaw
        )
        l_dx, l_dy, l_dz, l_yaw, _ = self._foot_profile(
            (self.phase + 0.5) % 1.0, half_x, half_y, half_yaw
        )

        # Counter-phase arm swing: positive when right foot swings forward -> left arm swings forward
        arm_swing = (
            self.blend * self.cfg.walk_arm_swing * math.sin(2.0 * math.pi * self.phase)
        )

        return {
            "active": True,
            "sway_y": sway_y,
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
