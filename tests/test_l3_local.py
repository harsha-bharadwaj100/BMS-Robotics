import math
import sys
import time
import numpy as np
import mujoco
import mujoco.viewer
import matplotlib.pyplot as plt
from src.controller import OP3Controller
from src.config import ControlConfig

MODEL_PATH = "mujoco_menagerie/robotis_op3/scene.xml"


def _sync_viewer(viewer, model, data, torso_id: int, t0: float, dt: float):
    viewer.cam.lookat[0] = float(data.xpos[torso_id][0])
    viewer.cam.lookat[1] = float(data.xpos[torso_id][1])
    viewer.cam.lookat[2] = 0.25
    viewer.sync()
    rem = 5 * dt - (time.perf_counter() - t0)
    if rem > 0:
        time.sleep(rem)


def _hold_viewer(viewer, model, data, ctrl: OP3Controller, cfg: ControlConfig):
    """Keep OP3 actively standing in the viewer until the user closes the window."""
    data.xfrc_applied[:] = 0.0
    torso_id = ctrl.info.body_torso
    k = 0
    while viewer.is_running():
        t0 = time.perf_counter()
        data.ctrl[:] = ctrl.step(model, data, {"vx": 0.0})
        mujoco.mj_step(model, data)
        if k % 5 == 0:
            _sync_viewer(viewer, model, data, torso_id, t0, cfg.dt)
        k += 1


def _make_sim():
    model = mujoco.MjModel.from_xml_path(MODEL_PATH)
    data = mujoco.MjData(model)
    model.opt.timestep = 0.002
    cfg = ControlConfig()
    ctrl = OP3Controller(model, cfg)
    mujoco.mj_forward(model, data)
    return model, data, cfg, ctrl


def run_l3a(view: bool = False) -> bool:
    """L3a: Forward 2 m -> turn 90 deg left on spot -> forward 1 m -> stop (<= 90 s, <= 0.3 m error)."""
    model, data, cfg, ctrl = _make_sim()
    torso_id = ctrl.info.body_torso
    start_x, start_y = float(data.xpos[torso_id][0]), float(data.xpos[torso_id][1])
    target = np.array([2.0, 1.0])

    stage = "SETTLE"  # SETTLE -> FWD1 -> TURN -> FWD2 -> STOP
    stage_t = 0.0
    fell = False
    path = []

    viewer = mujoco.viewer.launch_passive(model, data) if view else None
    max_t = 90.0

    try:
        for k in range(int(max_t / cfg.dt)):
            if viewer is not None and not viewer.is_running():
                break
            t0 = time.perf_counter()
            t = k * cfg.dt

            x = float(data.xpos[torso_id][0]) - start_x
            y = float(data.xpos[torso_id][1]) - start_y
            _r, _p, yaw = ctrl.info.get_torso_rpy(data)

            if stage == "SETTLE":
                cmd = {"vx": 0.0}
                if t >= 1.0:
                    start_x, start_y = float(data.xpos[torso_id][0]), float(
                        data.xpos[torso_id][1]
                    )
                    stage = "FWD1"
            elif stage == "FWD1":
                cmd = {"vx": 0.10}
                if x >= 2.0:
                    stage = "TURN"
            elif stage == "TURN":
                cmd = {"vx": 0.0, "yaw_rate": 0.50}
                if yaw >= math.pi / 2 - 0.04:
                    stage = "FWD2"
            elif stage == "FWD2":
                cmd = {"vx": 0.10}
                if y >= 1.0:
                    stage = "STOP"
                    stage_t = 0.0
            else:
                cmd = {"vx": 0.0}
                stage_t += cfg.dt

            data.ctrl[:] = ctrl.step(model, data, cmd)
            mujoco.mj_step(model, data)

            h = ctrl.info.get_torso_height(data)
            if h < 0.196:
                fell = True
            if k % 10 == 0:
                path.append([t, x, y, math.degrees(yaw), h])

            if viewer is not None and k % 5 == 0:
                _sync_viewer(viewer, model, data, torso_id, t0, cfg.dt)

            if stage == "STOP" and stage_t >= 3.0:
                break
        if viewer is not None and viewer.is_running():
            _hold_viewer(viewer, model, data, ctrl, cfg)
    finally:
        if viewer is not None:
            viewer.close()

    final_xy = np.array([path[-1][1], path[-1][2]])
    err = float(np.linalg.norm(final_xy - target))
    total_t = path[-1][0]
    passed = (not fell) and (stage == "STOP") and (total_t <= 90.0) and (err <= 0.30)
    print(
        f"[L3a Course] {'PASSED' if passed else 'FAILED'} | end=({final_xy[0]:.2f}, {final_xy[1]:.2f}) | err={err:.3f}m | t={total_t:.1f}s | fell={fell}"
    )

    arr = np.array(path)
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.plot(arr[:, 1], arr[:, 2], label="OP3 Path", linewidth=2)
    ax.plot([0, 2, 2], [0, 0, 1], "k--", alpha=0.5, label="Ideal Course")
    circle = plt.Circle(
        (2.0, 1.0),
        0.30,
        color="g",
        fill=False,
        linestyle="--",
        label="0.3 m Target Zone",
    )
    ax.add_patch(circle)
    ax.scatter([2.0], [1.0], color="g", zorder=5)
    ax.scatter(
        [final_xy[0]],
        [final_xy[1]],
        color="r",
        zorder=5,
        label=f"Stop ({err:.2f} m err)",
    )
    ax.set_aspect("equal")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_title(f"L3a Command Course — {'PASSED' if passed else 'FAILED'}")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig("results/plots/l3a_course.png", dpi=150)
    plt.close(fig)
    return passed


def run_l3b(seed: int = 1, view: bool = False) -> bool:
    """L3b: Walk 3 m within 60 s taking sideways push dv = 0.2 m/s every 4 s."""
    rng = np.random.default_rng(seed)
    model, data, cfg, ctrl = _make_sim()
    torso_id = ctrl.info.body_torso
    total_mass = float(np.sum(model.body_mass))
    push_force = total_mass * 0.2 / 0.1
    start_x = float(data.xpos[torso_id][0])

    # Pre-generate push schedule every 4 s with random ±Y direction
    push_times = np.arange(4.0, 60.0, 4.0) + rng.uniform(-0.2, 0.2, size=14)
    push_dirs = rng.choice([-1.0, 1.0], size=len(push_times))

    fell = False
    reached_t = None
    rows = []

    viewer = mujoco.viewer.launch_passive(model, data) if view else None
    try:
        for k in range(int(61.0 / cfg.dt)):
            if viewer is not None and not viewer.is_running():
                break
            t0 = time.perf_counter()
            t = k * cfg.dt

            if k == int(0.9 / cfg.dt):
                start_x = float(data.xpos[torso_id][0])
            x = float(data.xpos[torso_id][0]) - start_x
            y = float(data.xpos[torso_id][1])

            cmd = {"vx": 0.0} if t < 1.0 else {"vx": 0.10}
            if t >= 1.0 and x >= 3.0 and reached_t is None:
                reached_t = t - 1.0

            data.xfrc_applied[:] = 0.0
            for pt, pdir in zip(push_times, push_dirs):
                if pt <= t < pt + 0.1:
                    data.xfrc_applied[torso_id, 1] = pdir * push_force
                    break

            data.ctrl[:] = ctrl.step(model, data, cmd)
            mujoco.mj_step(model, data)

            h = ctrl.info.get_torso_height(data)
            if h < 0.196:
                fell = True
            if k % 10 == 0:
                rows.append([t, x, y, h])

            if viewer is not None and k % 5 == 0:
                _sync_viewer(viewer, model, data, torso_id, t0, cfg.dt)

            if reached_t is not None or fell:
                if fell and k > int(2.0 / cfg.dt):
                    break
                if reached_t is not None:
                    break
        if viewer is not None and viewer.is_running():
            _hold_viewer(viewer, model, data, ctrl, cfg)
    finally:
        if viewer is not None:
            viewer.close()

    passed = (not fell) and (reached_t is not None) and (reached_t <= 60.0)
    t_str = f"{reached_t:.1f}s" if reached_t is not None else "DNF"
    print(
        f"[L3b SidePush s={seed}] {'PASSED' if passed else 'FAILED'} | x={rows[-1][1]:.2f}m ({t_str}) | fell={fell}"
    )
    return passed


def run_l3c(view: bool = False) -> bool:
    """L3c: Commanded at 0.25 m/s, walk 3 m within 20 s (avg >= 0.15 m/s)."""
    model, data, cfg, ctrl = _make_sim()
    torso_id = ctrl.info.body_torso
    start_x = float(data.xpos[torso_id][0])

    fell = False
    reached_t = None
    last_x = 0.0

    viewer = mujoco.viewer.launch_passive(model, data) if view else None
    try:
        for k in range(int(22.0 / cfg.dt)):
            if viewer is not None and not viewer.is_running():
                break
            t0 = time.perf_counter()
            t = k * cfg.dt

            if k == int(0.9 / cfg.dt):
                start_x = float(data.xpos[torso_id][0])
            x = float(data.xpos[torso_id][0]) - start_x
            last_x = x

            cmd = {"vx": 0.0} if t < 1.0 else {"vx": 0.25}
            if t >= 1.0 and x >= 3.0 and reached_t is None:
                reached_t = t - 1.0

            data.ctrl[:] = ctrl.step(model, data, cmd)
            mujoco.mj_step(model, data)

            if ctrl.info.get_torso_height(data) < 0.196:
                fell = True
                break

            if viewer is not None and k % 5 == 0:
                _sync_viewer(viewer, model, data, torso_id, t0, cfg.dt)

            if reached_t is not None:
                break
        if viewer is not None and viewer.is_running():
            _hold_viewer(viewer, model, data, ctrl, cfg)
    finally:
        if viewer is not None:
            viewer.close()

    passed = (not fell) and (reached_t is not None) and (reached_t <= 20.0)
    avg_v = (3.0 / reached_t) if reached_t else (last_x / 20.0)
    t_str = f"{reached_t:.1f}s" if reached_t is not None else "DNF"
    print(
        f"[L3c FastWalk] {'PASSED' if passed else 'FAILED'} | x={last_x:.2f}m ({t_str}, avg={avg_v:.3f} m/s) | fell={fell}"
    )
    return passed


if __name__ == "__main__":
    view_flag = "--view" in sys.argv
    args = [a.lower() for a in sys.argv[1:] if a != "--view"]
    which = args if args else ["a", "b", "c"]

    results = []
    if "a" in which:
        results.append(run_l3a(view=view_flag))
    if "b" in which:
        for s in ([1] if view_flag else [1, 2, 3]):
            results.append(run_l3b(seed=s, view=view_flag))
    if "c" in which:
        results.append(run_l3c(view=view_flag))
    print(f"\nL3 Summary: {sum(results)}/{len(results)} tests passed.")
