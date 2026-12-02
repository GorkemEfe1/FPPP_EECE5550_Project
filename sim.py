import time
import mujoco
import mujoco.viewer

model = mujoco.MjModel.from_xml_path("go1_torque/scene.xml")
data = mujoco.MjData(model)

mujoco.mj_resetDataKeyframe(model, data, 0)   # start in the standing pose
data.ctrl[:] = 0.
with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        mujoco.mj_step(model, data)   # advance physics ~2 ms
        viewer.sync()                 # redraw
        time.sleep(model.opt.timestep)