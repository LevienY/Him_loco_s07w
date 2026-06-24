import yaml
import torch
import mujoco
import mujoco.viewer
import time
import numpy as np
import os
from cmd_keyboard_new import get_cmd, add_mode_callback
from rsl_rl.modules.him_actor_critic import HIMActorCritic

# ------------------ work ------------------ #
# Resolve config path relative to this script so it works from any cwd
script_dir = os.path.dirname(os.path.abspath(__file__))
config_path = os.path.join(script_dir, "config.yaml")
with open(config_path, "r", encoding='utf-8') as f:
    cfg = yaml.safe_load(f)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

paths = cfg["paths"]
joint_names = cfg["joint_names"]
wheel_ids = cfg["wheel_ids"]

default_dof_pos = torch.tensor(cfg["default_dof_pos"], dtype=torch.float32, device=device)
crouch_dof_pos  = torch.tensor(cfg["crouch_dof_pos"] , dtype=torch.float32, device=device)

# control
p_gains = torch.tensor(cfg["p_gains"], dtype=torch.float32, device=device)
d_gains = torch.tensor(cfg["d_gains"], dtype=torch.float32, device=device)
actions_scale = cfg["actions_scale"]
vel_scale = cfg["vel_scale"]
yaw_kp = cfg["yaw_kp"]

scale_factors = cfg["scale_factors"]

# load scene
m = mujoco.MjModel.from_xml_path(paths["scene_xml"])
d = mujoco.MjData(m)

# def function
def get_sensor_data(name):
    id_ = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, name)
    if id_ == -1:
        raise ValueError(f"Sensor {name} not found")
    adr, dim = m.sensor_adr[id_], m.sensor_dim[id_]
    return torch.tensor(d.sensordata[adr:adr+dim], device=device, dtype=torch.float32)

def world2self(quat, v):
    q_w, q_vec = quat[0], quat[1:]
    # v_vec = torch.tensor(v, device=device, dtype=torch.float32)
    v_vec = v
    a = v_vec * (2.0 * q_w**2 - 1.0)
    b = torch.linalg.cross(q_vec, v_vec) * q_w * 2.0
    c = q_vec * torch.dot(q_vec, v_vec) * 2.0
    return a - b + c

def get_obs(actions, default_dof_pos, commands):
    sf = scale_factors
    commands_scale = torch.tensor([sf["scale_lin_vel"], sf["scale_lin_vel"], sf["scale_ang_vel"]], device=device)
    base_quat = get_sensor_data("imu_quat")
    projected_gravity = world2self(base_quat, torch.tensor([0., 0., -1.], device=device))
    imu_gyro = get_sensor_data("imu_gyro")

    # get dos pos & vel from sensor
    # dof pos of wheel -> zero
    dof_pos = torch.zeros(16, device=device)
    for i, n in enumerate(joint_names):
        dof_pos[i] = get_sensor_data(n + "_pos")[0]
    dof_pos[wheel_ids] = 0.0

    dof_vel = torch.zeros(16, device=device)
    for i, n in enumerate(joint_names):
        dof_vel[i] = get_sensor_data(n + "_vel")[0]

    cmds = torch.tensor(commands, device=device)
    return torch.cat([
        imu_gyro * sf["scale_ang_vel"],
        projected_gravity,
        cmds * commands_scale,
        (dof_pos - default_dof_pos) * sf["scale_dof_pos"],
        dof_vel * sf["scale_dof_vel"],
        actions
    ], dim=-1)
# ... 在 world2self 后面 ...

def get_base_velocity_body():
    """返回 base 在机体坐标系下的线速度(vx,vy,vz)和角速度(wx,wy,wz)"""
    base_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'base_link')
    vel_world = np.zeros(6, dtype=np.float64)
    mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, base_id, vel_world, 0)
    ang_vel_world = vel_world[0:3]   # 角速度（世界系）
    lin_vel_world = vel_world[3:6]   # 线速度（世界系）
    base_quat = get_sensor_data("imu_quat")
    lin_vel_body = world2self(base_quat, torch.tensor(lin_vel_world, device=device, dtype=torch.float32))
    ang_vel_body = world2self(base_quat, torch.tensor(ang_vel_world, device=device, dtype=torch.float32))
    return lin_vel_body, ang_vel_body

def main():
    global control_mode
    control_mode = 0 # 0 -> Damping  1 -> PD   2 -> RL

    # load policy
    # try:
    #     policy = torch.jit.load(paths["policy_path"])
    #     policy.eval().to(device)
    #     print("Success to load policy network")
    # except Exception as e:
    #     policy = None
    #     print("Fail to load policy network", e)
#\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\    
    # load policy
    try:

        policy_path = os.path.join(script_dir, paths["policy_path"])
        policy = HIMActorCritic(
            num_actor_obs=342,       # 57 * 6
            num_critic_obs=262,      # privileged obs dim，必须与 checkpoint 匹配
            num_one_step_obs=57,
            num_actions=16,
        )
        state_dict = torch.load(policy_path, map_location='cpu')
        # checkpoint 保存格式是 {'model_state_dict': ..., ...}
        if 'model_state_dict' in state_dict:
            state_dict = state_dict['model_state_dict']
        policy.load_state_dict(state_dict)
        policy.eval().to(device)
        print("Success to load policy network (state dict format)")
    except Exception as e:
        policy = None
        print("Fail to load policy network:", e)




    for i, name in enumerate(joint_names):
        jnt_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
        d.qpos[m.jnt_qposadr[jnt_id]] = crouch_dof_pos[i].item()
    for _ in range(200):
        mujoco.mj_step(m, d)
    print("Damping mode......")
    print("1 -> PD   2 -> RL")

    actions = torch.zeros(16, device=device)
    obs_buffer = torch.zeros((6, 57), device=device)

    # register mode change callback with central keyboard handler
    def _mode_cb(mode):
        global control_mode
        try:
            if mode == 1 and control_mode == 0:
                control_mode = 1
                print(" PD mode ......")
            elif mode == 2 and control_mode == 1 and policy is not None:
                control_mode = 2
                print(" RL mode ......")
        except Exception:
            pass

    add_mode_callback(_mode_cb)
    

    # running
    with mujoco.viewer.launch_passive(m, d) as viewer:
        while viewer.is_running():
            dof_pos = torch.cat([get_sensor_data(n+"_pos") for n in joint_names]).to(device)
            dof_vel = torch.cat([get_sensor_data(n+"_vel") for n in joint_names]).to(device)
            dof_err = default_dof_pos - dof_pos

            base_height = d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'base_link')][2]
            # print(f"\rh={base_height:+.3f}",f"\rdof={dof_pos[:]}", end='')
            # print(f"\rh={base_height:+.3f}")
            # rl control
            if control_mode == 2:
                kb_cmd = get_cmd()
                commands = kb_cmd
                base_height = d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'base_link')][2]
            else:
                commands = [0., 0., 0.]
            # pd control
            if control_mode == 1:
                act = torch.zeros(16, device=device)
                for i in range(16):
                    if i in wheel_ids:
                        act[i] = -d_gains[i]*dof_vel[i]
                    else:
                        act[i] = (1.2 * 1.25 * p_gains[i]*dof_err[i] - d_gains[i]*dof_vel[i])
                        # act[i] = (3.0 * p_gains[i]*dof_err[i] - d_gains[i]*dof_vel[i])
                d.ctrl[:] = torch.clip(act, -100, 100).cpu().numpy()

            elif control_mode == 2 and policy is not None:

                obs_now = get_obs(actions, default_dof_pos, commands)
                obs_now = torch.clip(obs_now, -100, 100)
                obs_buffer = torch.cat([obs_now.unsqueeze(0), obs_buffer[:-1]], dim=0)
                obs_seq = obs_buffer.flatten()
                # 诊断：同时获取 estimator 预测的速度
                with torch.no_grad():
                    est_vel, _ = policy.estimator(obs_seq.unsqueeze(0))
                est_vel = est_vel.squeeze(0)  # estimator 输出的速度 (已乘以 lin_vel scale)
                true_lin_vel, true_ang_vel = get_base_velocity_body()
                # est_vel 的量纲 = true_lin_vel * scale_lin_vel (2.0)
                actions = policy.act_inference(obs_seq.unsqueeze(0)).squeeze(0)
                actions_scaled = actions * actions_scale
                vel_ref = torch.zeros_like(actions_scaled)
                vel_ref[wheel_ids] = actions[wheel_ids] * vel_scale
                act = p_gains * (actions_scaled + dof_err) + d_gains * (vel_ref - dof_vel)
                d.ctrl[:] = torch.clip(act, -100, 100).detach().cpu().numpy()
                # 诊断打印：对比 estimator 预测速度 vs 真实速度
                print(f"\rRL cmd: vx={commands[0]:+4.1f} vy={commands[1]:+4.1f} wz={commands[2]:+4.1f}"
                      f"  |  real: vx={true_lin_vel[0]:+4.1f} vy={true_lin_vel[1]:+4.1f} wz={true_ang_vel[2]:+4.1f}"
                      f"  |  est: vx={est_vel[0]:+4.1f} vy={est_vel[1]:+4.1f} vz={est_vel[2]:+4.1f}"
                      f"  h={base_height:+.3f}", end='')
            else:
                d.ctrl[:] = 0.0

            step_start = time.time()
            for _ in range(cfg["sim_steps_per_loop"]):
                mujoco.mj_step(m, d)
            # camera on robot
            viewer.cam.lookat[:] = d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'base_link')]
            viewer.sync()
            time_until_next_step = m.opt.timestep*4 - (time.time() - step_start)
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)

if __name__ == "__main__":
    main() 