from dataclasses import dataclass


@dataclass
class ControlConfig:
    dt: float = 0.002  # 500 Hz control loop

    # Standing pose (pelvis-to-ankle offsets, meters)
    stand_height: float = 0.195  # Slightly lower crouch = much more stable
    foot_y_offset: float = 0.054  # Matches measured hip_y
    foot_x_offset: float = -0.016  # Shifts body weight slightly forward off the heels

    # Level 1: Single-foot lift
    shift_y: float = (
        0.056  # Shifts CoM directly over stance foot  # Shift body weight over stance foot before lifting
    )
    lift_height: float = 0.045  # Target 4.5 cm (clears 3 cm requirement safely)
    shift_time: float = 0.60  # Smooth weight transfer duration (s)
    lift_time: float = 0.40  # Smooth foot raise/lower duration (s)

    # Active balance feedback (IMU pitch/roll -> ankle + hip + arms)
    kp_ankle_pitch: float = 0.80
    kd_ankle_pitch: float = 0.10
    kp_ankle_roll: float = 0.55
    kd_ankle_roll: float = 0.07

    # Whole-body push counter-torque (uses torso pitch + arm swing)
    kp_hip_pitch: float = 1.20
    kd_hip_pitch: float = 0.18
    kp_arm_pitch: float = 3.50
    kd_arm_pitch: float = 0.45
    nominal_sho_pitch: float = 0.25
    nominal_sho_roll: float = 0.35
    nominal_elbow: float = -0.50

    # Safety limits (prevents violent motor spikes)
    max_joint_vel: float = 16.0  # rad/s rate limit on actuator targets
    fall_tilt_limit: float = 0.90  # rad (~51 deg) safe-stop threshold

    # Level 2: Walking gait parameters
    step_time: float = 0.42  # Duration of one step (s) -> ~2.4 steps/s
    double_support: float = 0.32  # Fraction of each step where both feet touch ground
    walk_sway_y: float = 0.036  # Sideways weight-shift amplitude during walking (m)
    walk_step_height: float = (
        0.026  # Foot lift height during swing (m) -> clears floor cleanly
    )
    walk_x_bias: float = -0.008  # Extra forward lean bias while walking (m)
    walk_stride_gain: float = 1.28  # Scales stride to compensate for tiny ground slip
    walk_arm_swing: float = 0.35  # Opposite arm swing amplitude (rad)
    kp_yaw: float = 0.45  # Heading correction gain (keeps drift < 0.3 m)
    max_yaw_step: float = 0.12  # Max turn angle per step (rad)
    walk_roll_scale: float = (
        0.45  # Softens ankle roll PD during walking so it doesn't fight sway
    )
