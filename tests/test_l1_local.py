import csv
import sys
import numpy as np
import mujoco
import matplotlib.pyplot as plt
from src.controller import OP3Controller
from src.config import ControlConfig

MODEL_PATH = "mujoco_menagerie/robotis_op3/scene.xml"


def run_l1(seed: int = 1, save_outputs: bool = True) -> bool:
    rng = np.random.default_rng(seed)
    model = mujoco.MjModel.from_xml_path(MODEL_PATH)
    data = mujoco.MjData(model)
    model.opt.timestep = 0.002

    cfg = ControlConfig()
    ctrl = OP3Controller(model, cfg)
    total_mass = float(np.sum(model.body_mass))
    torso_id = ctrl.info.body_torso

    # Randomized push timings around 4 s (forward) and 8 s (backward)
    t_push_fwd = 4.0 + rng.uniform(-0.3, 0.3)
    t_push_bwd = 8.0 + rng.uniform(-0.3, 0.3)
    push_dur = 0.1
    push_force = total_mass * 0.4 / push_dur  # impulse = m * 0.4 m/s

    # Measure baseline foot height on ground
    mujoco.mj_forward(model, data)
    base_lz, base_rz = ctrl.info.get_foot_heights(data)

    rows = []
    fell = False
    l_hold_ok = 0.0
    r_hold_ok = 0.0

    steps = int(36.0 / cfg.dt)
    for k in range(steps):
        t = k * cfg.dt

        # L1 command schedule: stand/pushes (0-14s), lift left (14-22s), lift right (24-32s)
        if 14.0 <= t < 22.0:
            cmd = {"lift_foot": "left"}
        elif 24.0 <= t < 32.0:
            cmd = {"lift_foot": "right"}
        else:
            cmd = {"lift_foot": None}

        # Apply push impulse to torso
        data.xfrc_applied[:] = 0.0
        if t_push_fwd <= t < t_push_fwd + push_dur:
            data.xfrc_applied[torso_id, 0] = +push_force
        elif t_push_bwd <= t < t_push_bwd + push_dur:
            data.xfrc_applied[torso_id, 0] = -push_force

        data.ctrl[:] = ctrl.step(model, data, cmd)
        mujoco.mj_step(model, data)
        if k == int(1.0 / cfg.dt):
            base_lz, base_rz = ctrl.info.get_foot_heights(data)

        h = ctrl.info.get_torso_height(data)
        roll, pitch, _ = ctrl.info.get_torso_rpy(data)
        lz, rz = ctrl.info.get_foot_heights(data)
        l_clear = lz - base_lz
        r_clear = rz - base_rz

        if h < 0.196:
            fell = True
        if 14.0 <= t < 22.0 and l_clear >= 0.03:
            l_hold_ok += cfg.dt
        if 24.0 <= t < 32.0 and r_clear >= 0.03:
            r_hold_ok += cfg.dt

        if k % 5 == 0:  # log at 100 Hz
            rows.append(
                [
                    t,
                    h,
                    np.degrees(roll),
                    np.degrees(pitch),
                    l_clear * 100,
                    r_clear * 100,
                ]
            )

    passed = (not fell) and (l_hold_ok >= 5.0) and (r_hold_ok >= 5.0)
    print(
        f"[Seed {seed}] {'PASSED' if passed else 'FAILED'} | "
        f"fell={fell} | L_hold={l_hold_ok:.2f}s | R_hold={r_hold_ok:.2f}s"
    )

    if save_outputs:
        csv_path = f"results/logs/l1_seed_{seed}.csv"
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(
                ["t_s", "torso_h_m", "roll_deg", "pitch_deg", "l_foot_cm", "r_foot_cm"]
            )
            w.writerows(rows)

        arr = np.array(rows)
        fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
        axes[0].plot(arr[:, 0], arr[:, 1], label="Torso Height")
        axes[0].axhline(0.196, color="r", linestyle="--", label="Fall Limit (0.196 m)")
        axes[0].set_ylabel("Height (m)")
        axes[0].legend(loc="lower right")
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(arr[:, 0], arr[:, 2], label="Roll")
        axes[1].plot(arr[:, 0], arr[:, 3], label="Pitch")
        axes[1].set_ylabel("Tilt (deg)")
        axes[1].legend(loc="upper right")
        axes[1].grid(True, alpha=0.3)

        axes[2].plot(arr[:, 0], arr[:, 4], label="Left Foot")
        axes[2].plot(arr[:, 0], arr[:, 5], label="Right Foot")
        axes[2].axhline(3.0, color="g", linestyle="--", label="3 cm Target")
        axes[2].set_ylabel("Foot Lift (cm)")
        axes[2].set_xlabel("Time (s)")
        axes[2].legend(loc="upper right")
        axes[2].grid(True, alpha=0.3)

        fig.suptitle(
            f"Level 1 Telemetry (Seed {seed}) — {'PASSED' if passed else 'FAILED'}"
        )
        fig.tight_layout()
        fig.savefig(f"results/plots/l1_seed_{seed}.png", dpi=150)
        plt.close(fig)

    return passed


if __name__ == "__main__":
    seeds = [int(s) for s in sys.argv[1:]] if len(sys.argv) > 1 else [1, 2, 3]
    results = [run_l1(s) for s in seeds]
    print(f"\nSummary: {sum(results)}/{len(results)} seeds passed.")
