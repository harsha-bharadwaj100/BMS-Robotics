import mujoco
import numpy as np
from src.op3_model import OP3ModelInfo
from src.ik import solve_leg_ik

MODEL_PATH = "mujoco_menagerie/robotis_op3/scene.xml"


def main():
    model = mujoco.MjModel.from_xml_path(MODEL_PATH)
    data = mujoco.MjData(model)
    info = OP3ModelInfo(model)

    test_targets = [
        (0.00, 0.00, -0.205, 0.0),
        (0.03, 0.00, -0.195, 0.0),
        (-0.02, 0.02, -0.185, 0.0),
    ]

    for side in ("l", "r"):
        print(f"\nTesting {side.upper()} leg IK:")
        hip_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_hip_pitch_link"
        )
        ank_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_ank_pitch_link"
        )

        for tx, ty, tz, tyaw in test_targets:
            mujoco.mj_resetData(model, data)
            angles = solve_leg_ik(tx, ty, tz, tyaw, info.l_thigh, info.l_shin, side)

            for name, val in angles.items():
                jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
                qadr = model.jnt_qposadr[jid]
                data.qpos[qadr] = val

            mujoco.mj_kinematics(model, data)
            actual = data.xpos[ank_id] - data.xpos[hip_id]
            target = np.array([tx, ty, tz])
            err_mm = np.linalg.norm(actual - target) * 1000.0
            print(
                f"  target={np.round(target,3)} -> actual={np.round(actual,3)} | err={err_mm:.2f} mm"
            )


if __name__ == "__main__":
    main()
