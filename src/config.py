from dataclasses import dataclass


@dataclass
class ControlConfig:
    dt: float = 0.002  # 500 Hz control loop

    # Standing pose (pelvis-to-ankle offsets, meters)
    stand_height: float = 0.195  # Slightly lower crouch = much more stable
    foot_y_offset: float = 0.054  # Matches measured hip_y
    foot_x_offset: float = -0.016  # Shifts body weight slightly forward off the heels

    # Level 1: Single-foot lift
    shift_y: float = 0.056  # Shifts CoM directly over stance foot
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
    double_support: float = 0.25  # Fraction of each step where both feet touch ground
    walk_sway_y: float = 0.032  # Sideways weight-shift amplitude during walking (m)
    walk_step_height: float = (
        0.035  # Foot lift height during swing (m) -> clears floor cleanly
    )
    walk_x_bias: float = -0.008  # Extra forward lean bias while walking (m)
    walk_stride_gain: float = 1.20  # Scales stride to compensate for tiny ground slip
    walk_arm_swing: float = 0.35  # Opposite arm swing amplitude (rad)
    kp_yaw: float = 0.45  # Heading correction gain (keeps drift < 0.3 m)
    max_yaw_step: float = 0.12  # Max turn angle per step (rad)
    walk_roll_scale: float = (
        0.80  # Keeps stance ankle roll firm enough to limit sway tilt
    )

    # Level 3: Turning, sideways push stabilization, and fast walking
    fast_step_time: float = 0.39  # Step duration at vx = 0.25 m/s (~12.6 s for 3 m)
    max_half_stride_x: float = 0.052  # Fast-walk half-stride cap inside leg reach limit
    turn_yaw_gain: float = 1.10  # Scales in-place turn step angle

    # Sideways push recovery (deadbands keep L2 completely clean)
    roll_deadband: float = 0.09  # ~5.2 deg: ignores normal walking sway
    wx_deadband: float = 0.75  # rad/s: ignores normal sway speed
    kp_ank_push_roll: float = 0.60  # Extra ankle stiffness during a real push
    kd_ank_push_roll: float = 0.12
    kp_hip_roll: float = 0.50
    kd_hip_roll: float = 0.10
    kp_arm_roll: float = 1.80
    kd_arm_roll: float = 0.35
    kp_step_roll: float = 0.14  # Widens outward foot to catch a sideways push
    kd_step_roll: float = 0.03

    # Level 4c: Standing push-recovery stepping (triggers only past L1's 0.4 m/s push)
    rec_trigger_vx: float = (
        0.36  # m/s: L1 peaks at 0.344 m/s; L4c (0.7 m/s) triggers immediately
    )
    rec_stop_vx: float = 0.22  # Keep taking catch steps until speed drops below this
    rec_pitch_stop: float = 0.20  # rad: continue stepping if torso pitch remains large
    rec_step_time: float = 0.22  # Fast lunge step duration (s)
    rec_square_time: float = 0.28  # Calm square-up step duration (s)
    rec_lift_height: float = 0.044  # Recovery foot clearance (m)
    rec_sway_y: float = 0.038  # Lateral shift toward stance foot during lunge
    rec_max_fwd: float = 0.095  # Max forward lunge (m)
    rec_max_bwd: float = 0.065  # Max backward lunge (m, inside rear reach limit)
    rec_stance_back: float = 0.010  # Stance foot yield during recovery step (m)
    rec_kvx_lean: float = 0.27  # Velocity counter-lean factor (rad per m/s)
    rec_kp_ankle_pitch: float = 1.20
    rec_kd_ankle_pitch: float = 0.14
    rec_kp_hip_pitch: float = 2.00
    rec_kd_hip_pitch: float = 0.25
    rec_kp_arm_pitch: float = 5.00
    rec_kd_arm_pitch: float = 0.60
    rec_max_joint_vel: float = 30.0  # Emergency step joint rate limit (rad/s)
