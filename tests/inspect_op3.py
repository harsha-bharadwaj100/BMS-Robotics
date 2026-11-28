import mujoco
import numpy as np
from src.op3_model import OP3ModelInfo

MODEL_PATH = "mujoco_menagerie/robotis_op3/scene.xml"


def main():
    model = mujoco.MjModel.from_xml_path(MODEL_PATH)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    info = OP3ModelInfo(model)
    print(f"Actuators ({model.nu}):")
    for i in range(model.nu):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
        jid = model.actuator_trnid[i, 0]
        axis = np.round(model.jnt_axis[jid], 2)
        lo, hi = np.round(model.actuator_ctrlrange[i], 3)
        print(f"  [{i:2d}] {name:14s} | axis={axis} | range=[{lo:6.3f}, {hi:6.3f}]")

    print("\nMeasured Geometry:")
    print(f"  l_thigh      = {info.l_thigh:.4f} m")
    print(f"  l_shin       = {info.l_shin:.4f} m")
    print(f"  hip_y        = {info.hip_y:.4f} m")
    print(f"  torso_height = {info.get_torso_height(data):.4f} m")
    print(f"  foot_heights = {info.get_foot_heights(data)}")


if __name__ == "__main__":
    main()
