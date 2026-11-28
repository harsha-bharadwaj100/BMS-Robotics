import tkinter as tk
from tkinter import ttk
import numpy as np
import mujoco
import mujoco.viewer
from src.config import ControlConfig
from src.controller import OP3Controller

MODEL_PATH = "mujoco_menagerie/robotis_op3/scene.xml"


def main():
    model = mujoco.MjModel.from_xml_path(MODEL_PATH)
    data = mujoco.MjData(model)
    model.opt.timestep = 0.002

    cfg = ControlConfig()
    ctrl = OP3Controller(model, cfg)
    total_mass = float(np.sum(model.body_mass))
    torso_id = ctrl.info.body_torso

    mujoco.mj_forward(model, data)
    base_lz, base_rz = ctrl.info.get_foot_heights(data)

    # Interactive state
    state = {
        "lift_foot": None,
        "push_steps": 0,
        "push_force": 0.0,
        "paused": False,
        "auto_l1": False,
        "sim_t": 0.0,
    }

    viewer = mujoco.viewer.launch_passive(model, data)

    root = tk.Tk()
    root.title("OP3 Live Tuner (Level 1)")
    root.geometry("420x640")

    # Live status readout
    status_var = tk.StringVar(value="Ready")
    tk.Label(
        root, textvariable=status_var, font=("Consolas", 10), justify="left", anchor="w"
    ).pack(fill="x", padx=12, pady=8)

    def reset_sim():
        mujoco.mj_resetData(model, data)
        data.xfrc_applied[:] = 0.0
        ctrl.reset()
        state["lift_foot"] = None
        state["push_steps"] = 0
        state["auto_l1"] = False
        state["sim_t"] = 0.0

    def apply_push(dv: float):
        state["push_steps"] = 50  # 0.1 s at 500 Hz
        state["push_force"] = total_mass * dv / 0.1

    def set_lift(side):
        state["auto_l1"] = False
        state["lift_foot"] = side

    def start_auto_l1():
        reset_sim()
        state["auto_l1"] = True

    def print_config():
        print("\n--- Copy these values into src/config.py ---")
        for k in [
            "stand_height",
            "foot_x_offset",
            "shift_y",
            "lift_height",
            "kp_ankle_pitch",
            "kd_ankle_pitch",
            "kp_ankle_roll",
            "kd_ankle_roll",
            "kp_arm_pitch",
            "kd_arm_pitch",
        ]:
            print(f"    {k}: float = {getattr(cfg, k):.4f}")
        print("--------------------------------------------\n")

    # Action buttons
    btn_frame = ttk.Frame(root)
    btn_frame.pack(fill="x", padx=12, pady=4)
    ttk.Button(btn_frame, text="Reset", command=reset_sim).grid(
        row=0, column=0, padx=3, pady=3, sticky="ew"
    )
    ttk.Button(btn_frame, text="Run Auto L1", command=start_auto_l1).grid(
        row=0, column=1, padx=3, pady=3, sticky="ew"
    )
    ttk.Button(btn_frame, text="Print Config", command=print_config).grid(
        row=0, column=2, padx=3, pady=3, sticky="ew"
    )

    ttk.Button(
        btn_frame, text="Push Fwd (+0.4)", command=lambda: apply_push(+0.4)
    ).grid(row=1, column=0, padx=3, pady=3, sticky="ew")
    ttk.Button(
        btn_frame, text="Push Bwd (-0.4)", command=lambda: apply_push(-0.4)
    ).grid(row=1, column=1, padx=3, pady=3, sticky="ew")
    ttk.Button(btn_frame, text="Feet Down", command=lambda: set_lift(None)).grid(
        row=1, column=2, padx=3, pady=3, sticky="ew"
    )

    ttk.Button(btn_frame, text="Lift Left", command=lambda: set_lift("left")).grid(
        row=2, column=0, padx=3, pady=3, sticky="ew"
    )
    ttk.Button(btn_frame, text="Lift Right", command=lambda: set_lift("right")).grid(
        row=2, column=1, padx=3, pady=3, sticky="ew"
    )
    ttk.Button(
        btn_frame,
        text="Pause/Play",
        command=lambda: state.__setitem__("paused", not state["paused"]),
    ).grid(row=2, column=2, padx=3, pady=3, sticky="ew")
    for c in range(3):
        btn_frame.columnconfigure(c, weight=1)

    # Live parameter sliders
    sliders = [
        ("stand_height", 0.16, 0.215, 0.002),
        ("foot_x_offset", -0.04, 0.04, 0.002),
        ("shift_y", 0.02, 0.08, 0.002),
        ("lift_height", 0.01, 0.07, 0.002),
        ("kp_ankle_pitch", 0.0, 2.0, 0.05),
        ("kd_ankle_pitch", 0.0, 0.4, 0.01),
        ("kp_ankle_roll", 0.0, 2.0, 0.05),
        ("kd_ankle_roll", 0.0, 0.4, 0.01),
        ("kp_arm_pitch", 0.0, 5.0, 0.1),
        ("kd_arm_pitch", 0.0, 1.0, 0.05),
    ]

    slider_frame = ttk.Frame(root)
    slider_frame.pack(fill="both", expand=True, padx=12, pady=6)

    for attr, lo, hi, res in sliders:
        row = ttk.Frame(slider_frame)
        row.pack(fill="x", pady=2)
        val_var = tk.DoubleVar(value=getattr(cfg, attr))
        lbl = ttk.Label(
            row,
            text=f"{attr:15s}: {val_var.get():+.3f}",
            width=24,
            font=("Consolas", 9),
        )
        lbl.pack(side="left")

        def make_cb(a, l):
            def cb(v):
                fv = float(v)
                setattr(cfg, a, fv)
                l.config(text=f"{a:15s}: {fv:+.3f}")

            return cb

        s = tk.Scale(
            row,
            from_=lo,
            to=hi,
            resolution=res,
            orient="horizontal",
            variable=val_var,
            showvalue=False,
            command=make_cb(attr, lbl),
        )
        s.pack(side="right", fill="x", expand=True)

    # Simulation loop: 5 physics steps (10 ms) per GUI tick
    def tick():
        if not viewer.is_running():
            root.destroy()
            return

        if not state["paused"]:
            for _ in range(5):
                t = state["sim_t"]
                data.xfrc_applied[:] = 0.0

                if state["auto_l1"]:
                    if 4.0 <= t < 4.1:
                        data.xfrc_applied[torso_id, 0] = +total_mass * 0.4 / 0.1
                    elif 8.0 <= t < 8.1:
                        data.xfrc_applied[torso_id, 0] = -total_mass * 0.4 / 0.1
                    if 14.0 <= t < 22.0:
                        cmd = {"lift_foot": "left"}
                    elif 24.0 <= t < 32.0:
                        cmd = {"lift_foot": "right"}
                    else:
                        cmd = {"lift_foot": None}
                else:
                    if state["push_steps"] > 0:
                        data.xfrc_applied[torso_id, 0] = state["push_force"]
                        state["push_steps"] -= 1
                    cmd = {"lift_foot": state["lift_foot"]}

                data.ctrl[:] = ctrl.step(model, data, cmd)
                mujoco.mj_step(model, data)
                state["sim_t"] += cfg.dt

            viewer.sync()

            h = ctrl.info.get_torso_height(data)
            roll, pitch, _ = ctrl.info.get_torso_rpy(data)
            lz, rz = ctrl.info.get_foot_heights(data)
            status_var.set(
                f"t = {state['sim_t']:5.2f} s | Height = {h:.3f} m (limit 0.196)\n"
                f"Pitch = {np.degrees(pitch):+5.1f}° | Roll = {np.degrees(roll):+5.1f}°\n"
                f"L Foot = {(lz - base_lz)*100:+4.1f} cm | R Foot = {(rz - base_rz)*100:+4.1f} cm"
            )

        root.after(10, tick)

    root.after(10, tick)
    root.mainloop()
    viewer.close()


if __name__ == "__main__":
    main()
