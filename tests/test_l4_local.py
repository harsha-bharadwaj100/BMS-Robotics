import math
import sys
import time
from pathlib import Path
import numpy as np
import mujoco
import mujoco.viewer
import matplotlib.pyplot as plt
from src.controller import OP3Controller
from src.config import ControlConfig

MODEL_PATH = Path("mujoco_menagerie/robotis_op3/scene.xml")


def _load_scene_with_extra_geoms(extra_xml: str):
    """Loads OP3 scene with injected terrain geoms without modifying mujoco_menagerie."""
    base_xml = MODEL_PATH.read_text(encoding="utf-8")
    modified = base_xml.replace("</worldbody>", f"{extra_xml}\n  </worldbody>")
    tmp_path = MODEL_PATH.parent / "_tmp_l4_scene.xml"
    try:
        tmp_path.write_text(modified, encoding="utf-8")
        model = mujoco.MjModel.from_xml_path(str(tmp_path))
    finally:
        tmp_path.unlink(missing_ok=True)
    data = mujoco.MjData(model)
    model.opt.timestep = 0.002
    cfg = ControlConfig()
    ctrl = OP3Controller(model, cfg)
    mujoco.mj_forward(model, data)
    return model, data, cfg, ctrl


def _sync_viewer(viewer, data, torso_id: int, t0: float, dt: float):
    viewer.cam.lookat[0] = float(data.xpos[torso_id][0])
    viewer.cam.lookat[1] = float(data.xpos[torso_id][1])
    viewer.cam.lookat[2] = float(data.xpos[torso_id][2])
    viewer.sync()
    rem = 5 * dt - (time.perf_counter() - t0)
    if rem > 0:
        time.sleep(rem)


def _hold_viewer(viewer, model, data, ctrl: OP3Controller, cfg: ControlConfig):
    data.xfrc_applied[:] = 0.0
    torso_id = ctrl.info.body_torso
    k = 0
    while viewer.is_running():
        t0 = time.perf_counter()
        data.ctrl[:] = ctrl.step(model, data, {"vx": 0.0})
        mujoco.mj_step(model, data)
        if k % 5 == 0:
            _sync_viewer(viewer, data, torso_id, t0, cfg.dt)
        k += 1


def run_l4a(seed: int = 1, view: bool = False) -> bool:
    """L4a: Walk 3 m over rough ground with bumps up to 1.5 cm within 60 s."""
    rng = np.random.default_rng(seed)
    geoms = []
    # Dense field of randomized bumps (0.4 cm to 1.5 cm tall) from x = 0.25 m to 3.40 m
    for i in range(95):
        bx = rng.uniform(0.25, 3.40)
        by = rng.uniform(-0.55, 0.55)
        rx = rng.uniform(0.05, 0.13)
        ry = rng.uniform(0.06, 0.15)
        hz = rng.uniform(0.004, 0.015)  # centered at z=0 -> top sits at +hz (up to 1.5 cm)
        geoms.append(
            f'    <geom name="bump_{i}" type="box" pos="{bx:.3f} {by:.3f} 0.000" '
            f'size="{rx:.3f} {ry:.3f} {hz:.4f}" rgba="0.55 0.45 0.35 1" friction="1.0 0.005 0.0001"/>'
        )
    model, data, cfg, ctrl = _load_scene_with_extra_geoms("\n".join(geoms))
    torso_id = ctrl.info.body_torso
    start_x = float(data.xpos[torso_id][0])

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

            data.ctrl[:] = ctrl.step(model, data, cmd)
            mujoco.mj_step(model, data)

            h = ctrl.info.get_torso_height(data)
            if h < 0.196:
                fell = True
            if k % 10 == 0:
                rows.append([t, x, y, h])

            if viewer is not None and k % 5 == 0:
                _sync_viewer(viewer, data, torso_id, t0, cfg.dt)

            if fell or reached_t is not None:
                break
        if viewer is not None and viewer.is_running():
            _hold_viewer(viewer, model, data, ctrl, cfg)
    finally:
        if viewer is not None:
            viewer.close()

    passed = (not fell) and (reached_t is not None) and (reached_t <= 60.0)
    t_str = f"{reached_t:.1f}s" if reached_t is not None else "DNF"
    print(f"[L4a Rough s={seed}] {'PASSED' if passed else 'FAILED'} | x={rows[-1][1]:.2f}m ({t_str}) | fell={fell}")

    if seed == 1 and rows:
        arr = np.array(rows)
        fig, axes = plt.subplots(2, 1, figsize=(8.5, 5.5), sharex=True)
        axes[0].plot(arr[:, 0], arr[:, 1], label="Forward X")
        axes[0].axhline(3.0, color="g", linestyle="--", label="3.0 m Target")
        axes[0].set_ylabel("X (m)")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        axes[1].plot(arr[:, 0], arr[:, 3], label="Torso Height")
        axes[1].axhline(0.196, color="r", linestyle="--", label="Fall Limit")
        axes[1].set_ylabel("Height (m)")
        axes[1].set_xlabel("Time (s)")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        fig.suptitle(f"L4a Rough Ground (1.5 cm bumps, Seed 1) — {'PASSED' if passed else 'FAILED'}")
        fig.tight_layout()
        fig.savefig("results/plots/l4a_rough.png", dpi=150)
        plt.close(fig)

    return passed


def run_l4b(view: bool = False) -> bool:
    """L4b: Walk 2 m up a 5-degree slope within 60 s."""
    # Flush 5-deg uphill ramp starting cleanly at x = 0.25 m, z = 0.0 m
    ramp_xml = (
        '    <geom name="slope_5deg" type="box" pos="2.24675 0 0.12450" '
        'size="2.00 2.00 0.05" quat="0.999048 0 -0.043619 0" '
        'rgba="0.35 0.55 0.45 1" friction="1.0 0.005 0.0001"/>'
    )
    model, data, cfg, ctrl = _load_scene_with_extra_geoms(ramp_xml)
    torso_id = ctrl.info.body_torso
    tan5 = math.tan(math.radians(5.0))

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

            x = float(data.xpos[torso_id][0])
            z = float(data.xpos[torso_id][2])
            ground_z = max(0.0, (x - 0.25) * tan5)
            h_rel = z - ground_z
            dist_on_slope = max(0.0, (x - 0.25) / math.cos(math.radians(5.0)))

            cmd = {"vx": 0.0} if t < 1.0 else {"vx": 0.10}
            if t >= 1.0 and dist_on_slope >= 2.0 and reached_t is None:
                reached_t = t - 1.0

            data.ctrl[:] = ctrl.step(model, data, cmd)
            mujoco.mj_step(model, data)

            if h_rel < 0.196:
                fell = True
            if k % 10 == 0:
                rows.append([t, dist_on_slope, z, h_rel])

            if viewer is not None and k % 5 == 0:
                _sync_viewer(viewer, data, torso_id, t0, cfg.dt)

            if fell or reached_t is not None:
                break
        if viewer is not None and viewer.is_running():
            _hold_viewer(viewer, model, data, ctrl, cfg)
    finally:
        if viewer is not None:
            viewer.close()

    passed = (not fell) and (reached_t is not None) and (reached_t <= 60.0)
    t_str = f"{reached_t:.1f}s" if reached_t is not None else "DNF"
    print(f"[L4b 5-deg Slope] {'PASSED' if passed else 'FAILED'} | slope_dist={rows[-1][1]:.2f}m ({t_str}) | fell={fell}")

    if rows:
        arr = np.array(rows)
        fig, axes = plt.subplots(2, 1, figsize=(8.5, 5.5), sharex=True)
        axes[0].plot(arr[:, 0], arr[:, 1], label="Distance Up 5° Slope")
        axes[0].axhline(2.0, color="g", linestyle="--", label="2.0 m Target")
        axes[0].set_ylabel("Slope Dist (m)")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        axes[1].plot(arr[:, 0], arr[:, 3], label="Height Above Ground")
        axes[1].axhline(0.196, color="r", linestyle="--", label="Fall Limit")
        axes[1].set_ylabel("Rel Height (m)")
        axes[1].set_xlabel("Time (s)")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        fig.suptitle(f"L4b 5° Uphill Slope — {'PASSED' if passed else 'FAILED'}")
        fig.tight_layout()
        fig.savefig("results/plots/l4b_slope.png", dpi=150)
        plt.close(fig)

    return passed


def run_l4c(seed: int = 1, view: bool = False) -> bool:
    """L4c: While standing, survive forward and backward push of dv = 0.7 m/s."""
    rng = np.random.default_rng(seed)
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    model.opt.timestep = 0.002
    cfg = ControlConfig()
    ctrl = OP3Controller(model, cfg)
    torso_id = ctrl.info.body_torso
    total_mass = float(np.sum(model.body_mass))
    push_force = total_mass * 0.7 / 0.1

    t_fwd = 4.0 + rng.uniform(-0.3, 0.3)
    t_bwd = 9.0 + rng.uniform(-0.3, 0.3)
    fell = False

    viewer = mujoco.viewer.launch_passive(model, data) if view else None
    try:
        for k in range(int(16.0 / cfg.dt)):
            if viewer is not None and not viewer.is_running():
                break
            t0 = time.perf_counter()
            t = k * cfg.dt

            data.xfrc_applied[:] = 0.0
            if t_fwd <= t < t_fwd + 0.1:
                data.xfrc_applied[torso_id, 0] = +push_force
            elif t_bwd <= t < t_bwd + 0.1:
                data.xfrc_applied[torso_id, 0] = -push_force

            data.ctrl[:] = ctrl.step(model, data, {"vx": 0.0})
            mujoco.mj_step(model, data)

            if ctrl.info.get_torso_height(data) < 0.196:
                fell = True
                break

            if viewer is not None and k % 5 == 0:
                _sync_viewer(viewer, data, torso_id, t0, cfg.dt)
        if viewer is not None and viewer.is_running():
            _hold_viewer(viewer, model, data, ctrl, cfg)
    finally:
        if viewer is not None:
            viewer.close()

    passed = not fell
    print(f"[L4c Push 0.7m/s s={seed}] {'PASSED' if passed else 'FAILED'} | fell={fell}")
    return passed


if __name__ == "__main__":
    view_flag = "--view" in sys.argv
    args = [a.lower() for a in sys.argv[1:] if a != "--view"]
    which = args if args else ["a", "b", "c"]

    results = []
    if "a" in which:
        for s in ([1] if view_flag else [1, 2, 3]):
            results.append(run_l4a(seed=s, view=view_flag))
    if "b" in which:
        results.append(run_l4b(view=view_flag))
    if "c" in which:
        for s in ([1] if view_flag else [1, 2, 3]):
            results.append(run_l4c(seed=s, view=view_flag))
    print(f"\nL4 Summary: {sum(results)}/{len(results)} tests passed.")