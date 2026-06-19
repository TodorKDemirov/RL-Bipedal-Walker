import time
import numpy as np
import mujoco
import mujoco.viewer


XML_PATH = "assets/biped_3d_rl.xml"


EXPECTED_JOINTS = [
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch",
    "left_knee_joint", "left_ankle_roll", "left_ankle_pitch",
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch",
    "right_knee_joint", "right_ankle_roll", "right_ankle_pitch",
]

EXPECTED_MOTORS = [
    "left_hip_yaw_motor", "left_hip_roll_motor", "left_hip_pitch_motor",
    "left_knee_motor", "left_ankle_roll_motor", "left_ankle_pitch_motor",
    "right_hip_yaw_motor", "right_hip_roll_motor", "right_hip_pitch_motor",
    "right_knee_motor", "right_ankle_roll_motor", "right_ankle_pitch_motor",
]


def check_name(model, obj_type, name):
    obj_id = mujoco.mj_name2id(model, obj_type, name)
    if obj_id == -1:
        print(f"❌ Missing: {name}")
        return False
    print(f"✅ Found: {name}")
    return True


def set_joint_qpos(model, data, joint_name, value):
    joint_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        joint_name,
    )

    if joint_id == -1:
        print(f"❌ Cannot set missing joint: {joint_name}")
        return

    qpos_id = model.jnt_qposadr[joint_id]
    data.qpos[qpos_id] = value


def main():
    print("Loading model...")
    model = mujoco.MjModel.from_xml_path("assets/biped_3joint_legs.xml")
    data = mujoco.MjData(model)

    print("\nModel info:")
    print("nq:", model.nq)
    print("nv:", model.nv)
    print("nu:", model.nu)
    print("nsensor:", model.nsensor)

    print("\nChecking joints:")
    all_ok = True
    for name in EXPECTED_JOINTS:
        all_ok &= check_name(
            model,
            mujoco.mjtObj.mjOBJ_JOINT,
            name,
        )

    print("\nChecking motors:")
    for name in EXPECTED_MOTORS:
        all_ok &= check_name(
            model,
            mujoco.mjtObj.mjOBJ_ACTUATOR,
            name,
        )

    if model.nu != 12:
        print(f"\n❌ Expected 12 motors, but model has {model.nu}")
        all_ok = False
    else:
        print("\n✅ Motor count is 12")

    print("\nSetting crouched starting pose...")

    mujoco.mj_resetData(model, data)

    data.qpos[0] = 0.0
    data.qpos[1] = 0.0
    data.qpos[2] = 0.72

    data.qpos[3] = 1.0
    data.qpos[4] = 0.0
    data.qpos[5] = 0.0
    data.qpos[6] = 0.0

    set_joint_qpos(model, data, "left_hip_pitch", -0.25)
    set_joint_qpos(model, data, "right_hip_pitch", -0.25)
    set_joint_qpos(model, data, "left_knee_joint", 0.45)
    set_joint_qpos(model, data, "right_knee_joint", 0.45)
    set_joint_qpos(model, data, "left_ankle_pitch", -0.20)
    set_joint_qpos(model, data, "right_ankle_pitch", -0.20)

    mujoco.mj_forward(model, data)

    print("\nChecking for bad values...")
    if np.any(np.isnan(data.qpos)) or np.any(np.isnan(data.qvel)):
        print("❌ NaN detected in qpos/qvel")
        all_ok = False
    else:
        print("✅ No NaNs in qpos/qvel")

    print("\nRunning zero-action simulation...")
    data.ctrl[:] = 0.0

    for i in range(1000):
        mujoco.mj_step(model, data)

        if np.any(np.isnan(data.qpos)) or np.any(np.isnan(data.qvel)):
            print(f"❌ NaN detected at step {i}")
            all_ok = False
            break

        if data.qpos[2] < 0.1:
            print(f"⚠️ Torso fell very low at step {i}")
            break

    print("\nFinal torso height:", data.qpos[2])
    print("Final torso position:", data.qpos[:3])
    print("Number of contacts:", data.ncon)

    if all_ok:
        print("\n✅ Basic model check passed.")
    else:
        print("\n❌ Some checks failed. Fix those before training.")

    print("\nOpening viewer. Close viewer to end.")
    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(model.opt.timestep)


if __name__ == "__main__":
    main()