from legged_gym import LEGGED_GYM_ROOT_DIR, envs
from time import time
from warnings import WarningMessage
import numpy as np
import os  

from isaacgym.torch_utils import *
from isaacgym import gymtorch, gymapi, gymutil

import torch
from torch import Tensor
from typing import Tuple, Dict  
from legged_gym.envs import LeggedRobot
from legged_gym.envs.base.base_task import BaseTask
from legged_gym.envs.s07w.s07w_config import S07WRoughCfg
from legged_gym.utils.terrain import Terrain  
from legged_gym.utils.math import quat_apply_yaw, wrap_to_pi, torch_rand_sqrt_float, get_scale_shift
from legged_gym.utils.helpers import class_to_dict
from .s07w_config import S07WRoughCfg

class S07w(LeggedRobot):
    cfg: S07WRoughCfg
    def _reward_tracking_lin_vel_x(self):
            # Tracking of linear velocity commands (xy axes)
            lin_vel_error = torch.square(self.commands[:, 0] - self.base_lin_vel[:, 0])
            return torch.exp(-lin_vel_error/self.cfg.rewards.tracking_sigma)
    
    def _reward_tracking_lin_vel_y(self):
        # Tracking of linear velocity commands (xy axes)
        lin_vel_error = torch.square(self.commands[:, 1] - self.base_lin_vel[:, 1])
        return torch.exp(-lin_vel_error/self.cfg.rewards.tracking_sigma)
    
    def _reward_joint_pos_penalty(self):
        """Penalize joint position error from default (wheel joints excluded).
        
        - When command > threshold OR body_vel > threshold: heavy penalty
        - When standing still: stand_still_scale * penalty
        - Modulated by uprightness (projected_gravity_z)
        """
        stand_still_scale = 2.0        # 可改为 cfg 参数
        velocity_threshold = 0.05
        command_threshold = 0.1

        cmd_norm = torch.linalg.norm(self.commands[:, :2], dim=1)
        body_vel_xy = torch.linalg.norm(self.base_lin_vel[:, :2], dim=1)

        # 只惩罚腿部关节（排除轮子）
        dof_pos_leg = self.dof_pos[:, self.leg_indices]  # 需要 _init_buffers 中定义
        default_pos_leg = self.default_dof_pos[:, self.leg_indices]
        running_reward = torch.linalg.norm(dof_pos_leg - default_pos_leg, dim=1)

        reward = torch.where(
            torch.logical_or(cmd_norm > command_threshold, body_vel_xy > velocity_threshold),
            running_reward,
            stand_still_scale * running_reward,
        )
        # 仅在机体直立时生效（-gravity_z 接近 1 时 weight=1）
        reward *= torch.clamp(-self.projected_gravity[:, 2], 0, 0.7) / 0.7
        return reward
    
    def _reward_joint_mirror(self):
        """Penalize diagonal-leg joint asymmetry (FL-HR, FR-HL mirror pairs).
        
        DOF layout (16):
        FL: 0(hipx) 1(hipy) 2(knee) 3(wheel)
        FR: 4(hipx) 5(hipy) 6(knee) 7(wheel)
        HL: 8(hipx) 9(hipy) 10(knee) 11(wheel)
        HR: 12(hipx) 13(hipy) 14(knee) 15(wheel)
        
        Diagonal pairs (Trot gait):
        FL(0,1,2) vs HR(12,13,14): hipx→equal, hipy→opposite, knee→opposite
        FR(4,5,6) vs HL(8,9,10):  hipx→equal, hipy→opposite, knee→opposite
        """
        # FL vs HR
        diff1 = (
            torch.square(self.dof_pos[:, 0] - self.dof_pos[:, 12])    # hipx: equal
            + torch.square(self.dof_pos[:, 1] + self.dof_pos[:, 13])  # hipy: opposite
            + torch.square(self.dof_pos[:, 2] + self.dof_pos[:, 14])  # knee: opposite
        )
        # FR vs HL
        diff2 = (
            torch.square(self.dof_pos[:, 4] - self.dof_pos[:, 8])     # hipx: equal
            + torch.square(self.dof_pos[:, 5] + self.dof_pos[:, 9])   # hipy: opposite
            + torch.square(self.dof_pos[:, 6] + self.dof_pos[:, 10])  # knee: opposite
        )
        reward = 0.5 * (diff1 + diff2)
        # 仅在机体直立时生效
        reward *= torch.clamp(-self.projected_gravity[:, 2], 0, 0.7) / 0.7
        return reward
    
    def _reward_feet_contact_without_cmd(self):
        """Reward all four feet/wheels contacting ground when command is near zero."""
        # 检查每个脚是否有 Z 方向接触力
        contact = self.contact_forces[:, self.feet_indices, 2] > 1.0  # (N, 4)
        reward = torch.sum(contact.float(), dim=-1)  # 0~4
        
        # 仅在指令接近零时生效
        reward *= (torch.linalg.norm(self.commands[:, :2], dim=1) < 0.1).float()
        
        # 仅在机体直立时生效
        reward *= torch.clamp(-self.projected_gravity[:, 2], 0, 0.7) / 0.7
        return reward
    
    def _reward_upward(self):
        """Penalize non-upright base orientation using L2 squared kernel.

        reward = (1 - projected_gravity_z)²
        - perfectly upright (gz = 1) → 0 penalty
        - 90° tilted (gz ≈ 0) → ~1 penalty  
        - upside down (gz = -1) → 4 penalty（重罚倒立）
        """
        return torch.square(1.0 - self.projected_gravity[:, 2])
   
    def _reward_dof_pos_limits(self):
        """Penalize leg joint positions too close to the limit (wheel joints excluded).

        Same as base _reward_dof_pos_limits but masks wheel indices to zero.
        """
        out_of_limits = -(self.dof_pos - self.dof_pos_limits[:, 0]).clip(max=0.)  # lower limit
        out_of_limits += (self.dof_pos - self.dof_pos_limits[:, 1]).clip(min=0.)   # upper limit
        out_of_limits[:, self.wheel_indices] = 0.0                                 # 轮子不惩罚
        return torch.sum(out_of_limits, dim=1)

    def _reward_zero_cmd_lin_vel(self):
        """当某个方向的指令速度绝对值 < 0.1 时，单独惩罚该方向的实际线速度"""
        # 提取 x / y 方向指令和实际速度
        cmd_x = self.commands[:, 0]                          # (num_envs,)
        cmd_y = self.commands[:, 1]                          # (num_envs,)
        vel_x = self.base_lin_vel[:, 0]                      # (num_envs,)
        vel_y = self.base_lin_vel[:, 1]                      # (num_envs,)

        # --- X 方向：指令接近 0 时惩罚 x 速度 ---
        reward_x = vel_x              
        mask_x = torch.abs(cmd_x) < 0.1                      # 只在命令很小时启用
        reward_x = torch.where(mask_x, reward_x, torch.zeros_like(reward_x))

        # --- Y 方向同理 ---
        reward_y = vel_y
        mask_y = torch.abs(cmd_y) < 0.1
        reward_y = torch.where(mask_y, reward_y, torch.zeros_like(reward_y))

        # 两个方向独立计算，平均或分别加权都行（这里取平均）
        return (reward_x + reward_y) / 2.0
    
    def _reward_wheel_stop_at_zero(self):
        # 当没有速度指令时，惩罚轮子的转动速度（防止静止时乱滚）
        wheel_vel = torch.sum(torch.square(self.dof_vel[:, self.wheel_indices]), dim=1)
        return wheel_vel * (torch.norm(self.commands[:, :2], dim=1) < 0.1)



