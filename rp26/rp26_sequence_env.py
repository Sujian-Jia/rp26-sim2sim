"""RP26 三维指令、五帧历史的 Isaac Lab 训练环境。"""

import torch
from isaaclab import sim
from isaaclab.utils.math import quat_from_euler_xyz, quat_mul
from isaaclab.utils import configclass

from rp26.rp26_flat_env import FlatCfg, FlatEnv
from rp26.rp26_terrain_curriculum import STRIDE_M, TERRAIN_NAMES, randomized_dynamics, spawn_course, terrain_height
from rp26.rp26_observation import (
    COMMAND_DIM, DIRECT_HEIGHT_DIM, FRAME_DIM, HEIGHT_DEFAULT_M, HEIGHT_MAX_M, HEIGHT_MIN_M,
    HISTORY_DIM, HISTORY_FRAMES, STABLE_COMMAND_SCALE, observation_parts, sequence_parts,
)

# 无偏航时环境的 +Y 是车头方向。这些长度都用 m，按克隆的环境原点计量。
UPSTAIRS_FRONT_Y_M = 0.20
UPSTAIRS_BACK_Y_M = 0.54
UPSTAIRS_WHEEL_RADIUS_M = 0.058
UPSTAIRS_HEIGHTS_M = (0.005, 0.010)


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
    warm_start_source: str = ''
    terrain_curriculum: bool = False
    terrain_initial_level: int = 0
    domain_randomization: bool = False
    mass_variation: float = 0.05
    tire_friction_range: tuple[float, float] = (0.70, 0.90)
    action_delay_max_ticks: int = 1
    initial_pitch_deg: float = 2.0
    push_interval_ticks: int = 70
    push_max_delta_m_s: float = 0.06
    sequence_height_bounds_m: tuple[float, float] = (HEIGHT_MIN_M, HEIGHT_MAX_M)
    sequence_height_default_m: float = HEIGHT_DEFAULT_M
    sequence_command_scale: tuple[float, float, float] = STABLE_COMMAND_SCALE
    sequence_initial_command_limits: tuple[float, float] = (0.25, 0.50)
    sequence_reward: str = 'fudan_stable_scut_v14'
    height_reward_weight: float = 1.0
    height_reward_sigma_m2: float = 0.001
    paired_height_init: bool = False
    scale_height_init: bool = False
    height_init_forward_trim_per_s: float = 0.0
    upstairs_support_reward: bool = False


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
        if cfg.sequence_mode == 'pin':
            # Pin 的纵向命令固定为零。每回合均匀抽取两种旋转方向与 0.65–0.95 rad/s 目标。
            signs = torch.where(draws[..., 0] < 0.5, -1.0, 1.0)
            drive[..., 0] = 0.0
            drive[..., 1] = signs * (0.65 + 0.30 * draws[..., 1])
        if cfg.sequence_mode == 'upstairs':
            # 让其大部分时间正向遇到台阶，保留十分之一停止样本。
            drive[..., 0] = (0.17 + 0.06 * draws[..., 0]) * (draws[..., 2] > 0.1)
            drive[..., 1] = 0.0
        self.command_schedule = torch.cat((drive, height), dim=-1).to(self.device)
        self.command_episode = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

        self.terrain_levels = torch.full_like(self.command_episode, cfg.terrain_initial_level)
        self.course_level_max = cfg.terrain_initial_level
        self.delay_ticks = None
        self.randomization_generator = None
        self.enable_training_disturbance = False
        self.track_progress = False
        if cfg.upstairs_support_reward:
            # 每个并行环境只记自己的轮轴、台阶高度和一次性承重事件。actor 的输入仍为原 28 维。
            self.upstairs_wheel_bodies = [self.robot.body_names.index(name) for name in self.wheel_contacts.body_names]
            self.upstairs_step_height = torch.tensor(UPSTAIRS_HEIGHTS_M, device=self.device)[
                torch.arange(self.num_envs, device=self.device) % len(UPSTAIRS_HEIGHTS_M)]
            self.upstairs_top_seen = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            self.upstairs_exit_seen = torch.zeros_like(self.upstairs_top_seen)
            self.upstairs_top_count = torch.zeros_like(self.command_episode)
            self.upstairs_exit_count = torch.zeros_like(self.command_episode)

    def _setup_scene(self):
        super()._setup_scene()
        if self.cfg.sequence_mode == 'upstairs':
            for index, path in enumerate(self.scene.env_prim_paths):
                # 训练台阶只有 5 mm 和 10 mm。15 mm 留出由独立的双端探针生成。
                height = UPSTAIRS_HEIGHTS_M[index % len(UPSTAIRS_HEIGHTS_M)]
                box = sim.CuboidCfg(size=(0.90, 0.34, height),
                                    collision_props=sim.CollisionPropertiesCfg(contact_offset=0.002, rest_offset=0.0),
                                    physics_material=sim.RigidBodyMaterialCfg(static_friction=0.8, dynamic_friction=0.7))
                box.func(f'{path}/TrainingStep', box, translation=(0.0, 0.37, height / 2))
        if self.cfg.terrain_curriculum:
            # 六级均为独立训练碰撞体。实际比赛场地入口仍引用原有 G4 产物。
            for env_path in self.scene.env_prim_paths:
                spawn_course(env_path)

    def start_training_variations(self):
        if self.cfg.domain_randomization:
            self.delay_ticks, self.randomization_generator = randomized_dynamics(self)
            self.enable_training_disturbance = True
        self.track_progress = self.cfg.terrain_curriculum
        if self.track_progress or self.enable_training_disturbance:
            self.reset()

    def _ground_height(self):
        if not self.cfg.terrain_curriculum:
            return self.scene.env_origins[:, 2]
        relative = self.robot.data.root_pos_w - self.scene.env_origins
        return self.scene.env_origins[:, 2] + terrain_height(
            self.terrain_levels, relative[:, 0] - self.terrain_levels * STRIDE_M, relative[:, 1])

    def actuator_actions(self):
        # 一步延时表示控制器发出新动作后再等 20 ms。观测仍记录控制器本次实际发出的动作。
        if self.delay_ticks is None or not self.enable_training_disturbance:
            return self.actions
        return torch.where(self.delay_ticks[:, None] == 0, self.actions, self.previous_action)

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
        if self.track_progress and self.fixed_command is None:
            timeout = self.reset_time_outs[env_ids] & ~self.reset_terminated[env_ids]
            velocity = self.upright_frame_state()[0][env_ids, 1]
            requested = self.commands[env_ids, 0]
            travel_y = self.robot.data.root_pos_w[env_ids, 1] - self.scene.env_origins[env_ids, 1]
            # 通过前进距离与末端速度判断升级。停止/转向回合不负责晋级，跌倒降一级。
            advance = timeout & (requested >= 0.12) & (travel_y >= 0.35) & ((velocity - requested).abs() <= 0.12)
            before = self.terrain_levels[env_ids]
            self.terrain_levels[env_ids] = (before + advance.long() - self.reset_terminated[env_ids].long()).clamp(0, len(TERRAIN_NAMES) - 1)
            highest = int(self.terrain_levels.max())
            if highest > self.course_level_max:
                self.course_level_max = highest
                print(f'RP26 curriculum reached {TERRAIN_NAMES[highest]} at tick {self.common_step_counter}', flush=True)
        super()._reset_idx(env_ids)
        if self.cfg.terrain_curriculum or self.enable_training_disturbance:
            data = self.robot.data
            root = data.default_root_state[env_ids, :7].clone()
            root[:, :3] += self.scene.env_origins[env_ids]
            root[:, 0] += self.terrain_levels[env_ids] * STRIDE_M
            root[:, 2] += self.lift
            if self.enable_training_disturbance and self.fixed_command is None:
                angles = torch.rand(len(env_ids), generator=self.randomization_generator).to(self.device)
                pitch = (2 * angles - 1) * self.cfg.initial_pitch_deg * (torch.pi / 180.0)
                zero = torch.zeros_like(pitch)
                root[:, 3:7] = quat_mul(quat_from_euler_xyz(pitch, zero, zero), root[:, 3:7])
            self.robot.write_root_pose_to_sim(root, env_ids)
        # 只清刚结束的并行车辆。其他车保留自己的五帧历史和动作，避免跨回合串数据。
        if self.history is not None:
            self.history[env_ids] = 0.0
            self.history_seeded[env_ids] = False
        self.penultimate_action[env_ids] = 0.0
        self.previous_action[env_ids] = 0.0
        if self.cfg.upstairs_support_reward:
            self.upstairs_top_seen[env_ids] = False
            self.upstairs_exit_seen[env_ids] = False

    def _pre_physics_step(self, actions):
        self.penultimate_action.copy_(self.previous_action)
        self.previous_action.copy_(self.actions)
        super()._pre_physics_step(actions)
        if self.enable_training_disturbance and self.common_step_counter % self.cfg.push_interval_ticks == 0:
            # 先读世界系速度，然后叠加小幅平面冲量等效速度增量。角速度与垂直速度保留。
            delta = (2 * torch.rand((self.num_envs, 2), generator=self.randomization_generator) - 1)
            velocity = self.robot.data.root_vel_w.clone()
            velocity[:, :2] += delta.to(self.device) * self.cfg.push_max_delta_m_s
            self.robot.write_root_velocity_to_sim(velocity)

    def direct_observation(self, velocity, angular, gravity):
        # 用原来 27 维的顺序和单位，只在两列驱动指令后追加米制 height。
        data = self.robot.data
        obs = torch.cat(observation_parts(
            velocity, angular, gravity, self.commands, data.joint_pos[:, self.hip_ids],
            data.joint_vel[:, self.hip_ids], data.joint_vel[:, self.wheel_ids], self.signs, self.actions,
        ), dim=1)
        if not torch.isfinite(obs).all():
            raise RuntimeError('Nonfinite RP26 direct-height observation')
        return obs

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
            policy = self.direct_observation(velocity, angular, gravity)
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

    def _upstairs_support_bonus(self):
        # 轮轴从世界坐标转到各自的环境坐标。接触传感器给每轮的世界 Z 向净法向力，单位 N。
        # 两轮都落在平台内侧、轮轴已抬高并各承重超过 1 N，才记登顶。
        wheels = self.robot.data.body_link_pos_w[:, self.upstairs_wheel_bodies] - self.scene.env_origins[:, None]
        wheel_y, wheel_z = wheels[:, :, 1], wheels[:, :, 2]
        has_load = (self.wheel_contacts.data.net_forces_w[:, :, 2] > 1.0).all(dim=1)
        moving = (self.commands[:, 0] > 0) & ~self.reset_terminated
        on_top = ((wheel_y >= UPSTAIRS_FRONT_Y_M + 0.02) & (wheel_y <= UPSTAIRS_BACK_Y_M - 0.02)
                  & (wheel_z >= UPSTAIRS_WHEEL_RADIUS_M + 0.7 * self.upstairs_step_height[:, None])).all(dim=1)
        new_top = moving & has_load & on_top & ~self.upstairs_top_seen
        self.upstairs_top_seen |= new_top
        # 两轮轴过后沿一个轮半径且都重新承重，记下阶。一次性奖励避免停在顶面反复领分。
        beyond = (wheel_y >= UPSTAIRS_BACK_Y_M + UPSTAIRS_WHEEL_RADIUS_M).all(dim=1)
        new_exit = moving & has_load & beyond & self.upstairs_top_seen & ~self.upstairs_exit_seen
        self.upstairs_exit_seen |= new_exit
        self.upstairs_top_count += new_top.long()
        self.upstairs_exit_count += new_exit.long()
        return 4.0 * new_top.float() + 3.0 * new_exit.float()

    def _get_rewards(self):
        velocity, angular, gravity = self.upright_frame_state()
        speed_error = self.commands[:, 0] - velocity[:, 1]
        yaw_error = self.commands[:, 1] - angular[:, 2]
        # 训练地面 z=环境原点。误差单位是 m，目标由 commands[:,2] 直接进入奖励。
        height_error = self.robot.data.root_pos_w[:, 2] - self._ground_height() - self.commands[:, 2]
        if self.cfg.sequence_mode == 'upstairs':
            # 与旧台阶探针对齐的紧跟踪和抗侧滑。动作持续由 PPO 推理。
            forward = 1.8 * torch.exp(-(speed_error / 0.10).square())
            yaw = 0.4 * torch.exp(-(yaw_error / 0.30).square())
            reward = (forward + yaw + 0.4 - 1.4 * gravity[:, :2].square().sum(dim=1)
                      - 3.0 * velocity[:, 0].square() - 0.06 * self.action_change
                      - 0.02 * self.actions.square().mean(dim=1) - 4.0 * self.reset_terminated.float())
            if self.cfg.upstairs_support_reward:
                reward = reward + self._upstairs_support_bonus()
            return reward
        if self.cfg.sequence_mode == 'pin':
            # Spin 关注竖直轴角速度和平面位移。与 Stable 分开训练，保留姿态、终止与微小高度奖励。
            drift = (velocity[:, :2] / 0.08).square().sum(dim=1)
            return (1.45 * torch.exp(-(yaw_error / 0.20).square()) + 0.85 * torch.exp(-drift)
                    + 0.25 * torch.exp(-height_error.square() / 0.001) - 4.0 * gravity[:, :2].square().sum(dim=1)
                    - 0.09 * self.action_change - 0.02 * self.actions.square().mean(dim=1)
                    - 4.0 * self.reset_terminated.float())
        action_rate = (self.actions - self.previous_action).square().sum(dim=1)
        hip_smoothness = (self.actions[:, :4] - 2 * self.previous_action[:, :4]
                          + self.penultimate_action[:, :4]).square().sum(dim=1)
        return (
            torch.exp(-speed_error.square() / 0.25) + torch.exp(-yaw_error.square() / 0.25)
            + self.cfg.height_reward_weight * torch.exp(-height_error.square() / self.cfg.height_reward_sigma_m2) - 15.0 * gravity[:, :2].square().sum(dim=1)
            - 0.05 * angular[:, :2].square().sum(dim=1) - 0.01 * (action_rate + hip_smoothness)
            - 4.0 * self.reset_terminated.float()
        )
