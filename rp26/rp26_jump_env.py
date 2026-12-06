"""RP26 Jump 诊断训练的模式窗口与真实双轮接触评分。"""
import torch
from isaaclab.utils.math import quat_apply

from rp26.rp26_flat_env import ground
from rp26.rp26_sequence_env import SequenceEnv


JUMP_TICKS = 28


class JumpSequenceEnv(SequenceEnv):
    def __init__(self, cfg, signs, anchors):
        super().__init__(cfg, signs, anchors)
        self.baseline = None
        self.trigger = torch.full_like(self.episode_length_buf, 55)
        self.start_z = torch.zeros_like(self.actions[:, 0])
        self.supported = torch.zeros_like(self.trigger, dtype=torch.bool)
        self.flew = self.supported.clone()
        self.landed = self.supported.clone()
        self.contact_indices = [self.wheel_contacts.body_names.index(f'{side}_wheel') for side in ('neg', 'pos')]
        self.wheel_indices, _ = self.robot.find_bodies(['neg_wheel', 'pos_wheel'], preserve_order=True)
        self.axles = self.actions.new_tensor([1., 0., 0.]).expand(self.num_envs, 2, 3)
        self.wheel_offsets = self.actions.new_tensor([-0.01825, 0.01825])
        self.events = self.actions.new_zeros(4)

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        if self.baseline is None:
            return
        ids = self.robot._ALL_INDICES if env_ids is None else env_ids
        self.commands[ids] = self.commands.new_tensor((0.0, 0.0, 0.12))
        self.trigger[ids] = torch.randint(36, 82, (len(ids),), device=self.device)
        self.flew[ids] = False
        self.landed[ids] = False
        self.supported[ids] = False

    def _get_observations(self):
        if self.baseline is not None:
            phase = self.episode_length_buf - self.trigger
            entering = phase == 0
            leaving = phase == JUMP_TICKS
            self.actions[entering | leaving] = 0.0
            # 三段命令与部署一致。前三个控制步预压，随后伸长，腾空后回到收腿目标。
            heights = torch.where(phase < 3, 0.105, torch.where(phase < 12, 0.135, 0.115))
            self.commands[:, 2] = torch.where((phase >= 0) & (phase < JUMP_TICKS), heights, 0.12)
        return super()._get_observations()

    def _pre_physics_step(self, actions):
        if self.baseline is not None:
            phase = self.episode_length_buf - self.trigger
            entering = phase == 0
            self.start_z[entering] = self.robot.data.root_pos_w[entering, 2]
            self.supported[entering] = (self.wheel_contacts.data.net_forces_w[:, self.contact_indices, 2][entering] > 1.0).all(dim=1)
            self.events[0] += entering.sum()
            stable = self.baseline(self.direct_observation(*self.upright_frame_state()))
            actions = torch.where(((phase >= 0) & (phase < JUMP_TICKS))[:, None], actions, stable)
        super()._pre_physics_step(actions)

    def _get_rewards(self):
        if self.baseline is None:
            return super()._get_rewards()
        phase = self.episode_length_buf - self.trigger
        data = self.robot.data
        linear, angular, gravity = self.upright_frame_state()
        # 用圆柱胎轴朝向计算最低点。只有两轮同时卸载、两个净空与根抬升同时超过 2 mm 才计飞行。
        axis_z = quat_apply(data.body_link_quat_w[:, self.wheel_indices], self.axles)[:, :, 2]
        tire_center = data.body_link_pos_w[:, self.wheel_indices, 2] + axis_z * self.wheel_offsets
        radius_z = ground.TIRE_WIDTH * 0.5 * axis_z.abs() + ground.RADIUS * (1 - axis_z.square()).clamp_min(0).sqrt()
        clearance = (tire_center - radius_z - self.scene.env_origins[:, 2:3]).amin(dim=1)
        force = self.wheel_contacts.data.net_forces_w[:, self.contact_indices, 2]
        gap_ok = self.closure_gap() <= 0.002
        valid = self.supported & ~self.reset_terminated & gap_ok
        flight = (phase >= 1) & (phase < JUMP_TICKS) & valid & (force.abs() < 1).all(dim=1)
        flight &= (clearance >= 0.002) & (data.root_pos_w[:, 2] - self.start_z >= 0.002)
        first_flight = flight & ~self.flew
        self.flew |= flight
        first_land = self.flew & ~self.landed & (force > 1).all(dim=1) & valid
        self.landed |= first_land
        self.events[1] += first_flight.sum()
        self.events[2] += first_land.sum()
        self.events[3] += (self.reset_terminated & (phase > 0)).sum()
        motion = (linear[:, :2] / 0.25).square().sum(dim=1) + (angular[:, :2] / 1.5).square().sum(dim=1)
        push_signal = ((phase >= 2) & (phase < 10) & valid) * linear[:, 2].clamp(0.0, 0.8)
        return (4.0 * first_flight + 1.2 * first_land + 0.3 * flight + 0.7 * push_signal
                + (phase >= 10) * 0.55 * torch.exp(-motion) - 7.0 * gravity[:, :2].square().sum(dim=1)
                - 18.0 * self.reset_terminated.float() - 0.50 * (~gap_ok))
