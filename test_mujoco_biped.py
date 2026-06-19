import time
import numpy as np
import mujoco
import mujoco.viewer

MODEL_PATH = "assets/biped_3joint_legs.xml"

model = mujoco.MjModel.from_xml_path(MODEL_PATH)
data = mujoco.MjData(model)

with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        # torques for the motors
        #data.ctrl[:] = np.random.uniform(-0.6, 0.6, size=model.nu)
        #data.ctrl[:] = 0
        data.ctrl[:] = [0, 0, 0, 0, 0, 0]

        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(model.opt.timestep)