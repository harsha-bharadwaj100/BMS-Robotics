from dataclasses import dataclass


@dataclass
class ControlConfig:
    dt: float = 0.002  # 500 Hz control loop

    # Standing pose (pelvis-to-ankle offsets, meters)
    stand_height: float = 0.205  # Hip-to-ankle vertical distance (slight crouch)
    foot_y_offset: float = (
        0.054  # Matches measured hip_y  # Half-stance width (matches OP3 hip spacing)
    )
    foot_x_offset: float = 0.005  # Slight forward bias for better heel margin

    # Level 1: Single-foot lift
    shift_y: float = (
        0.056  # Shifts CoM directly over stance foot  # Shift body weight over stance foot before lifting
    )
    lift_height: float = 0.045  # Target 4.5 cm (clears 3 cm requirement safely)
    shift_time: float = 0.60  # Smooth weight transfer duration (s)
    lift_time: float = 0.40  # Smooth foot raise/lower duration (s)

    # Active balance feedback (IMU pitch/roll -> ankle + hip + arms)
    kp_ankle_pitch: float = 0.45
    kd_ankle_pitch: float = 0.06
    kp_ankle_roll: float = 0.40
    kd_ankle_roll: float = 0.05

    # Whole-body push counter-torque (uses torso pitch + arm swing)
    kp_arm_pitch: float = 2.20
    kd_arm_pitch: float = 0.25
    nominal_sho_pitch: float = 0.25
    nominal_sho_roll: float = 0.35
    nominal_elbow: float = -0.50

    # Safety limits (prevents violent motor spikes)
    max_joint_vel: float = 8.0  # rad/s rate limit on actuator targets
    fall_tilt_limit: float = 0.90  # rad (~51 deg) safe-stop threshold
