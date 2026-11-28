import csv
import sys
import time
import numpy as np
import mujoco
import mujoco.viewer
import matplotlib.pyplot as plt
from src.controller import OP3Controller
from src.config import ControlConfig

MODEL_PATH = "mujoco_menagerie/robotis_op3/scene.xml"


def run_l2(seed: int = 1, view: bool = False, save_outputs: bool = True) -> bool:
    model = mujoco.MjModel.from_xml_path(MODEL_PATH)
    data = mujoco.MjData(model)
    model.opt.timestep = 0.002

    cfg = ControlConfig()
    ctrl = OP3Controller(model, cfg)
    torso_id = ctrl.info.body_torso

    mujoco.mj_forward(model, data)
    base_lz, base_rz = ctrl.info.get_foot_heights(data)
    start_x, start_y = float(data.xpos[torso_id][0]), float(data.xpos[torso_id][1])

    rows = []
    fell = False
    hopped = False
    air_steps = 0
    max_air_steps = 0
    reached_3m_time = None
    stop_timer = 0.0
    max_drift = 0.0

    # Step counter (counts clean lifts above 1.2 cm)
    l_in_air = False
    r_in_air = False
    l_steps = 0
    r_steps = 0

    viewer = mujoco.viewer.launch_passive(model, data) if view else None
    max_time = 47.0
    steps = int(max_time / cfg.dt)

    try:
        for k in range(steps):
            if viewer is not None and not viewer.is_running():
                break

            t0 = time.perf_counter()
            t = k * cfg.dt

            x = float(data.xpos[torso_id][0]) - start_x
            y = float(data.xpos[torso_id][1]) - start_y

            # Settle for 1.0 s, then walk at 0.10 m/s until 3.0 m, then stop for 5.0 s
            if t < 1.0:
                cmd = {"vx": 0.0}
            elif reached_3m_time is None:
                cmd = {"vx": 0.10}
                if x >= 3.0:
                    reached_3m_time = t - 1.0
            else:
                cmd = {"vx": 0.0}
                stop_timer += cfg.dt

            data.ctrl[:] = ctrl.step(model, data, cmd)
            mujoco.mj_step(model, data)

            if k == int(0.9 / cfg.dt):
                base_lz, base_rz = ctrl.info.get_foot_heights(data)
                start_x, start_y = float(data.xpos[torso_id][0]), float(
                    data.xpos[torso_id][1]
                )

            h = ctrl.info.get_torso_height(data)
            lz, rz = ctrl.info.get_foot_heights(data)
            l_clear = lz - base_lz
            r_clear = rz - base_rz

            if h < 0.196:
                fell = True
            max_drift = max(max_drift, abs(y))

            # Count real footsteps & check for hopping (both feet > 1.5 cm off floor)
            if t >= 1.0 and not fell:
                if l_clear > 0.012 and not l_in_air:
                    l_in_air = True
                    l_steps += 1
                elif l_clear < 0.005:
                    l_in_air = False

                if r_clear > 0.012 and not r_in_air:
                    r_in_air = True
                    r_steps += 1
                elif r_clear < 0.005:
                    r_in_air = False

                # Check real MuJoCo floor contact (body 0 = floor)
                l_touch = False
                r_touch = False
                for ci in range(data.ncon):
                    c = data.contact[ci]
                    b1, b2 = model.geom_bodyid[c.geom1], model.geom_bodyid[c.geom2]
                    if (b1 == 0 and b2 == ctrl.info.body_l_foot) or (
                        b2 == 0 and b1 == ctrl.info.body_l_foot
                    ):
                        l_touch = True
                    if (b1 == 0 and b2 == ctrl.info.body_r_foot) or (
                        b2 == 0 and b1 == ctrl.info.body_r_foot
                    ):
                        r_touch = True

                if (not l_touch) and (not r_touch):
                    air_steps += 1
                    max_air_steps = max(max_air_steps, air_steps)
                    if (
                        air_steps >= 10
                    ):  # >= 20 ms with both feet completely off the floor
                        hopped = True
                else:
                    air_steps = 0

            if k % 5 == 0:
                rows.append([t, x, y, h, l_clear * 100, r_clear * 100])

            if viewer is not None and k % 5 == 0:
                viewer.sync()
                rem = 5 * cfg.dt - (time.perf_counter() - t0)
                if rem > 0:
                    time.sleep(rem)

            if reached_3m_time is not None and stop_timer >= 5.0:
                break
    finally:
        if viewer is not None:
            viewer.close()

    passed = (
        (not fell)
        and (not hopped)
        and (reached_3m_time is not None)
        and (reached_3m_time <= 40.0)
        and (max_drift <= 0.30)
        and (l_steps >= 5)
        and (r_steps >= 5)
        and (stop_timer >= 5.0)
    )

    t_str = f"{reached_3m_time:.1f}s" if reached_3m_time is not None else "DNF"
    final_x = rows[-1][1] if rows else 0.0
    print(
        f"[L2 Seed {seed}] {'PASSED' if passed else 'FAILED'} | "
        f"x={final_x:.2f}m ({t_str}) | max_drift={max_drift:.3f}m | "
        f"steps=L:{l_steps}/R:{r_steps} | fell={fell} | hopped={hopped} | max_air={max_air_steps*2}ms"
    )

    if save_outputs and rows:
        csv_path = f"results/logs/l2_seed_{seed}.csv"
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(
                ["t_s", "x_m", "y_drift_m", "torso_h_m", "l_foot_cm", "r_foot_cm"]
            )
            w.writerows(rows)

        arr = np.array(rows)
        fig, axes = plt.subplots(4, 1, figsize=(9, 8.5), sharex=True)
        axes[0].plot(arr[:, 0], arr[:, 1], label="Forward Distance X")
        axes[0].axhline(3.0, color="g", linestyle="--", label="3.0 m Target")
        axes[0].set_ylabel("X (m)")
        axes[0].legend(loc="lower right")
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(arr[:, 0], arr[:, 2], label="Sideways Drift Y")
        axes[1].axhline(+0.3, color="r", linestyle="--", label="±0.3 m Limit")
        axes[1].axhline(-0.3, color="r", linestyle="--")
        axes[1].set_ylabel("Y Drift (m)")
        axes[1].legend(loc="upper right")
        axes[1].grid(True, alpha=0.3)

        axes[2].plot(arr[:, 0], arr[:, 3], label="Torso Height")
        axes[2].axhline(0.196, color="r", linestyle="--", label="Fall Limit (0.196 m)")
        axes[2].set_ylabel("Height (m)")
        axes[2].legend(loc="lower right")
        axes[2].grid(True, alpha=0.3)

        axes[3].plot(arr[:, 0], arr[:, 4], label="Left Foot")
        axes[3].plot(arr[:, 0], arr[:, 5], label="Right Foot")
        axes[3].set_ylabel("Foot Lift (cm)")
        axes[3].set_xlabel("Time (s)")
        axes[3].legend(loc="upper right")
        axes[3].grid(True, alpha=0.3)

        fig.suptitle(
            f"Level 2 Walking Telemetry (Seed {seed}) — {'PASSED' if passed else 'FAILED'}"
        )
        fig.tight_layout()
        fig.savefig(f"results/plots/l2_seed_{seed}.png", dpi=150)
        plt.close(fig)

    return passed


if __name__ == "__main__":
    view_flag = "--view" in sys.argv
    args = [a for a in sys.argv[1:] if a != "--view"]
    seeds = [int(a) for a in args] if args else [1]
    res = [run_l2(s, view=view_flag) for s in seeds]
    print(f"\nSummary: {sum(res)}/{len(res)} seeds passed.")
