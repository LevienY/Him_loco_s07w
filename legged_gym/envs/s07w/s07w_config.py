# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# 
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# Copyright (c) 2021 ETH Zurich, Nikita Rudin

from legged_gym.envs.base.legged_robot_config import LeggedRobotCfg,LeggedRobotCfgPPO

class S07WRoughCfg(LeggedRobotCfg):

    # 训练
    class env(LeggedRobotCfg.env):
        num_envs = 4096
        num_one_step_observations = 3 + 3 + 3 + 16 + 16 + 16
        num_observations = num_one_step_observations * 6
        num_one_step_privileged_obs = num_one_step_observations + 3 + 3 + 11 * 17 + 12
        num_privileged_obs = num_one_step_privileged_obs * 1
        num_actions = 16          
    
    # 地形
    class terrain(LeggedRobotCfg.terrain):
        mesh_type = 'plane' # "heightfield" # none, plane, heightfield or trimesh
        static_friction  = 0.8  # 静摩擦
        dynamic_friction = 0.8  # 动摩擦
        # 地形: [光滑坡, 粗糙坡, 上楼梯, 下楼梯, 随机离散地形]
        # terrain types: [smooth slope, rough slope, stairs up, stairs down, discrete]
        terrain_proportions = [0.1, 0.1, 0.35, 0.2, 0.25]


    # 指令
    class commands(LeggedRobotCfg.commands):
        curriculum = True
        max_curriculum = 1.5
        num_commands = 4 # default: lin_vel_x, lin_vel_y, ang_vel_yaw, heading (in heading mode ang_vel_yaw is recomputed from heading error)
        resampling_time = 10. # time before command are changed[s]
        heading_command = False # if true: compute ang vel command from heading error
        class ranges:
            lin_vel_x = [-1.0, 1.0]      # min max [m/s] 
            lin_vel_y = [-1.0, 1.0]      # min max [m/s] 
            ang_vel_yaw = [-1.0, 1.0]  # min max [rad/s] 
            heading = [-3.14, 3.14] 

    # 初始状态
    class init_state( LeggedRobotCfg.init_state ):
        pos = [0.0, 0.0, 0.52] # x,y,z [m] 
        default_joint_angles = {  # = target angles [rad] when action = 0.0 [rad]
        
        #hip fl = fr hl = hr 反向
        # theigh knee fl=hl fr=hr反向 
        'fl_hipx_joint': -0.0,
        'fl_hipy_joint': -0.8,
        'fl_knee_joint':  1.5,
        'fl_wheel_joint': 0.0,

        'fr_hipx_joint':  0.0,
        'fr_hipy_joint':  0.8,
        'fr_knee_joint': -1.5,
        'fr_wheel_joint': 0.0,

        'hl_hipx_joint':  0.0,
        'hl_hipy_joint': -0.8,
        'hl_knee_joint':  1.5,
        'hl_wheel_joint': 0.0,

        'hr_hipx_joint': -0.0,
        'hr_hipy_joint':  0.8,
        'hr_knee_joint': -1.5,
        'hr_wheel_joint': 0.0,
    }

    # 执行
    class control( LeggedRobotCfg.control ):
        # PD Drive parameters:
        control_type = 'P' 
        stiffness = {
            'hipx_joint': 120., #hip
            'hipy_joint': 120., #thigh
            'knee_joint': 120.,
            'wheel_joint': 0.,     # wheels: KP=0, pure velocity damping
            # rear legs (hl/hr): higher hipy/knee stiffness; listed last to override generics
            'hl_hipy_joint': 170.,
            'hr_hipy_joint': 170.,
            'hl_knee_joint': 170.,
            'hr_knee_joint': 170.,

            # 'hl_hipy_joint': 120.,
            # 'hr_hipy_joint': 120.,
            # 'hl_knee_joint': 120.,
            # 'hr_knee_joint': 120.,
        }
        damping = {
            'hipx_joint': 3.0,
            'hipy_joint': 3.0,
            'knee_joint': 3.0,
            'wheel_joint': 1.0,    # wheel velocity damping
            'hl_hipy_joint': 3.0,
            'hr_hipy_joint': 3.0,
            'hl_knee_joint': 3.0,
            'hr_knee_joint': 3.0,
        }
        action_scale = 0.25
        vel_scale = 30.0
        decimation = 4
        wheel_speed = 1

    # URDF
    class asset( LeggedRobotCfg.asset ):
        file = '{LEGGED_GYM_ROOT_DIR}/resources/robots/s07w/urdf/s07_wheel.urdf'
        name = "s07w"
        foot_name = "wheel"
        wheel_name =["wheel"] 
        penalize_contacts_on = ["hip", "knee", "base"] 
        terminate_after_contacts_on = ["base"]
        # priviledge_contacts_on = ["thigh", "calf", "base"] 
        self_collisions = 1 
        replace_cylinder_with_capsule = False 
        flip_visual_attachments = True
    
    # 奖励函数
    class rewards( LeggedRobotCfg.rewards ):
        class scales:
           
            # 核心任务与驱动
            tracking_lin_vel_x = 1.0
            tracking_lin_vel_y = 1.0
            tracking_ang_vel = 0.50
            run_still = -0.05

            # 静止约束
            stand_still = -1.0 #pos
            # zero_cmd_lin_vel = -1.0 #lin vel
            wheel_stop_at_zero = -1.0
            # joint_pos_penalty = -1.0 #关节偏离默认值
            
            # 姿态约束
            # joint_mirror = -0.05
            # feet_contact_without_cmd= 0.1
            
            # 底盘约束
            lin_vel_z = -1.0
            ang_vel_xy = -0.05
            upward = 1.0
            # orientation = -0.5
            base_height = -1.0
            
            # 关节平滑
            dof_pos_limits = -1.0
            hip_default = -0.5 
            collision = -1.0
            feet_stumble = -0.1
            action_rate = -0.01
            torques = -1.6e-5
            dof_vel = -1e-7
            dof_acc = -1e-7


            # ref
            # tracking_lin_vel = 1.5
            # tracking_ang_vel = 0.75
            # lin_vel_z = -1.0
            # ang_vel_xy = -0.05
            # orientation = -0.5
            # base_height = -10.0
            # hip_default = -0.5 
            # stand_still = -0.5
            # collision = -1.0
            # feet_stumble = -0.1
            # action_rate = -0.01
            # torques = -5.0e-4
            # dof_vel = -1e-7
            # dof_acc = -1e-7
            # run_still = -0.05

        only_positive_rewards = True # if true negative total rewards are clipped at zero (avoids early termination problems)
        tracking_sigma = 0.25 # tracking reward = exp(-error^2/sigma)
        soft_dof_pos_limit = 1. # percentage of urdf limits, values above this limit are penalized
        soft_dof_vel_limit = 1.
        soft_torque_limit = 1.
        base_height_target = 0.50
        max_contact_force = 250. # forces above this value are penalized
       
       
class S07WRoughCfgPPO( LeggedRobotCfgPPO ):
    class algorithm( LeggedRobotCfgPPO.algorithm ):
        entropy_coef = 0.005
    class runner( LeggedRobotCfgPPO.runner ):
        save_interval = 200 # check for potential saves every this many iterations
        num_steps_per_env = 48 # per iteration
        max_iterations = 20000
        # load and resume
        experiment_name = 'S07W'
        run_name = ''
        resume = None
        load_run = -1 # -1 = last run
        checkpoint = -1 # -1 = last saved model
        resume_path = None # updated from load_run and chkpt

  
