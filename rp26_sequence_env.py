"""RP26 三维指令、五帧历史的 Isaac Lab 训练环境。"""

import torch
from isaaclab.utils import configclass

from rp26_flat_env import FlatCfg, FlatEnv
from rp26_observation import (
    COMMAND_DIM, DIRECT_HEIGHT_DIM, FRAME_DIM, HEIGHT_DEFAULT_M, HEIGHT_MAX_M, HEIGHT_MIN_M,
    HISTORY_DIM, HISTORY_FRAMES, STABLE_COMMAND_SCALE, observation_parts, sequence_parts,
)


@configclass
class SequenceCfg(FlatCfg):
    # RSL-RL rollout 内部将两个张量展平为 150 列。导出时仍是 25 和 125 两路。
    observation_space = FRAME_DIM + HISTORY_DIM
    state_space = FRAME_DIM + 3
    sequence_command_dim: int = COMMAND_DIM
    sequence_frame_dim: int = FRAME_DIM
    sequence_history_dim: int = HISTORY_DIM
    sequence_latent_dim: int = 3
    sequence_mode: str = 'stable'
    observation_variant: str = 'B'
    command_schedule_slots: int = 4096
    sequence_height_bounds_m: tuple[float, float] = (HEIGHT_MIN_M, HEIGHT_MAX_M)
    sequence_height_default_m: float = HEIGHT_DEFAULT_M
    sequence_command_scale: tuple[float, float, float] = STABLE_COMMAND_SCALE
    sequence_initial_command_limits: tuple[float, float] = (0.25, 0.50)
    sequence_reward: str = 'fudan_stable_scut_v14'


@configclass
class DirectHeightCfg(SequenceCfg):
    # 旧平地观测顺序中，两个命令之后插入 height，其他列和缩放沿用旧策略。
    observation_space = DIRECT_HEIGHT_DIM
    observation_variant: str = 'A'
    sequence_frame_dim: int = DIRECT_HEIGHT_DIM
    sequence_history_dim: int = 0
    sequence_latent_dim: int = 0


class SequenceEnv(FlatEnv):
    command_dim = COMMAND_DIM

    def __init__(self, cfg, wheel_signs, anchors):
        super().__init__(cfg, wheel_signs, anchors)
        self.history = self.history_seeded = None
        if cfg.observation_variant == 'B':
            shape = (self.num_envs, HISTORY_FRAMES, FRAME_DIM)
            self.history = torch.zeros(shape, device=self.device)
            self.history_seeded = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.history_tick = None
        self.command_scale = torch.tensor(cfg.sequence_command_scale, device=self.device)
        self.penultimate_action = torch.zeros_like(self.actions)
        self.previous_action = torch.zeros_like(self.actions)

        self.fixed_height_m = cfg.sequence_height_default_m
        # 各克隆按自身回合编号从同一张指令表取值。PPO 探索和其他车跌倒不会改变本车的抽样顺序。
        generator = torch.Generator(device='cpu').manual_seed(int(cfg.seed))
        n = cfg.command_schedule_slots
        draws = torch.rand((self.num_envs, n, 4), generator=generator)
        limits = torch.tensor(cfg.sequence_initial_command_limits)
        drive = (2 * draws[..., :2] - 1) * limits
        drive[draws[..., 2] < 0.25] = 0.0
        low, high = cfg.sequence_height_bounds_m
        height = low + (high - low) * draws[..., 3:4]
        self.command_schedule = torch.cat((drive, height), dim=-1).to(self.device)
        self.command_episode = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

    def _reset_commands(self, env_ids):
        if self.fixed_command is not None:
            self.commands[env_ids, :2] = self.fixed_command
            self.commands[env_ids, 2] = self.fixed_height_m
            return
        slots = self.command_episode[env_ids]
        self.commands[env_ids] = self.command_schedule[env_ids, slots]
        self.command_episode[env_ids] += 1

    def _reset_idx(self, env_ids):
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        super()._reset_idx(env_ids)
        # 只清刚结束的并行车辆。其他车保留自己的五帧历史和动作，避免跨回合串数据。
        if self.history is not None:
            self.history[env_ids] = 0.0
            self.history_seeded[env_ids] = False
        self.penultimate_action[env_ids] = 0.0
        self.previous_action[env_ids] = 0.0

    def _pre_physics_step(self, actions):
        self.penultimate_action.copy_(self.previous_action)
        self.previous_action.copy_(self.actions)
        super()._pre_physics_step(actions)

    def _get_observations(self):
        velocity, angular, gravity = self.upright_frame_state()
        data = self.robot.data
        frame = torch.cat(sequence_parts(
            angular, gravity, self.commands * self.command_scale,
            (data.joint_pos - data.default_joint_pos)[:, self.hip_ids], data.joint_vel[:, self.hip_ids],
            data.joint_vel[:, self.wheel_ids] * self.signs, self.actions,
        ), dim=1)
        critic = torch.cat((velocity, frame), dim=1)
        if self.cfg.observation_variant == 'A':
            # A 把仿真真值线速度放进策略输入。B 估计速度。价值网络输入与奖励保持共用。
            policy = torch.cat(observation_parts(
                velocity, angular, gravity, self.commands, data.joint_pos[:, self.hip_ids],
                data.joint_vel[:, self.hip_ids], data.joint_vel[:, self.wheel_ids], self.signs, self.actions,
            ), dim=1)
            if not torch.isfinite(policy).all():
                raise RuntimeError('Nonfinite RP26 direct-height observation')
            return {'policy': policy, 'critic': critic}
        # wrapper 初始化、读取和 step 都可能请求观测。每个 20 ms 控制步只推进一次历史。
        tick = self.common_step_counter
        if self.history_tick != tick:
            self.history[:, :-1] = self.history[:, 1:].clone()
            self.history_tick = tick
        self.history[:, -1] = frame
        new_episode = ~self.history_seeded
        self.history[new_episode] = frame[new_episode, None, :]
        self.history_seeded.fill_(True)
        policy = torch.cat((frame, self.history.flatten(1)), dim=1)
        if not torch.isfinite(policy).all():
            raise RuntimeError('Nonfinite RP26 sequence observation')
        # 特权真值仅供 critic 和 encoder 的有监督训练。actor 在运行时只看到单帧与历史。
        return {'policy': policy, 'critic': critic}

    def _get_rewards(self):
        velocity, angular, gravity = self.upright_frame_state()
        speed_error = self.commands[:, 0] - velocity[:, 1]
        yaw_error = self.commands[:, 1] - angular[:, 2]
        # 训练地面 z=环境原点。误差单位是 m，目标由 commands[:,2] 直接进入奖励。
        height_error = self.robot.data.root_pos_w[:, 2] - self.scene.env_origins[:, 2] - self.commands[:, 2]
        action_rate = (self.actions - self.previous_action).square().sum(dim=1)
        hip_smoothness = (self.actions[:, :4] - 2 * self.previous_action[:, :4]
                          + self.penultimate_action[:, :4]).square().sum(dim=1)
        return (
            torch.exp(-speed_error.square() / 0.25) + torch.exp(-yaw_error.square() / 0.25)
            + torch.exp(-height_error.square() / 0.001) - 15.0 * gravity[:, :2].square().sum(dim=1)
            - 0.05 * angular[:, :2].square().sum(dim=1) - 0.01 * (action_rate + hip_smoothness)
            - 4.0 * self.reset_terminated.float()
        )
