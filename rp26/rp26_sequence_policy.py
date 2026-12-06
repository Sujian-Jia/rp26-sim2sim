"""复旦式历史编码器及 RP26 的 RSL-RL 2.3.1 适配。"""
import torch
from torch import nn
from rsl_rl.algorithms import PPO
from rsl_rl.modules import ActorCritic
from rsl_rl.runners import OnPolicyRunner
import rsl_rl.runners.on_policy_runner as rsl_runner

from rp26.rp26_observation import ACTION_DIM, FRAME_DIM, HISTORY_DIM


class SequenceActor(nn.Module):
    def __init__(self, actor):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(HISTORY_DIM, 128), nn.ELU(),
                                     nn.Linear(128, 64), nn.ELU(), nn.Linear(64, 3))
        self.actor = actor

    def forward(self, merged):
        # PPO rollout 保存 150 列。Actor 只学习用当前帧和速度估计选动作。
        # detach 将编码器的学习目标留给下方的真值速度监督。
        obs, history = merged.split((FRAME_DIM, HISTORY_DIM), dim=-1)
        latent = self.encoder(history).detach()
        return self.actor(torch.cat((obs, latent), dim=-1))


class SequenceActorCritic(ActorCritic):
    def __init__(self, num_actor_obs, num_critic_obs, num_actions, **kwargs):
        if (num_actor_obs, num_critic_obs, num_actions) != (FRAME_DIM + HISTORY_DIM, FRAME_DIM + 3, ACTION_DIM):
            raise ValueError(f'RP26 sequence tensor sizes: {(num_actor_obs, num_critic_obs, num_actions)}')
        super().__init__(FRAME_DIM + 3, num_critic_obs, num_actions, **kwargs)
        self.actor = SequenceActor(self.actor)


class SequencePPO(PPO):
    def __init__(self, policy, **kwargs):
        super().__init__(policy, **kwargs)
        # 让同一个优化器保存动量和学习率，继续走 RSL-RL 的 checkpoint 格式。
        # actor 的梯度不流向 encoder，所以下列监督更新只改变 encoder 参数。
        self.encoder_parameters = list(policy.actor.encoder.parameters())

    def update(self):
        history = self.storage.observations[..., FRAME_DIM:].flatten(0, 1)
        velocity = self.storage.privileged_observations[..., :3].flatten(0, 1)
        losses = super().update()
        estimated = self.policy.actor.encoder(history)
        encoder_loss = (estimated - velocity).square().mean()
        self.optimizer.zero_grad()
        encoder_loss.backward()
        nn.utils.clip_grad_norm_(self.encoder_parameters, self.max_grad_norm)
        self.optimizer.step()
        losses['encoder_velocity'] = encoder_loss.item()
        return losses


class SequenceRunner(OnPolicyRunner):
    def __init__(self, *args, **kwargs):
        # 2.3.1 只接受 PPO 这个算法配置名。rsl-rl 在构造时解析类名。
        # 只在本进程这次构造中指定算法与序列网络，旧入口和安装目录均可复用。
        original_policy, original_algorithm = rsl_runner.ActorCritic, rsl_runner.PPO
        rsl_runner.ActorCritic, rsl_runner.PPO = SequenceActorCritic, SequencePPO
        try:
            super().__init__(*args, **kwargs)
        finally:
            rsl_runner.ActorCritic, rsl_runner.PPO = original_policy, original_algorithm


class DeploySequence(nn.Module):
    def __init__(self, sequence_actor):
        super().__init__()
        self.encoder = sequence_actor.encoder
        self.actor = sequence_actor.actor

    def forward(self, obs, obs_history):
        # 双输入明确区分当前帧 [N,25] 和历史 [N,125]，最终输出四髋加两轮 [N,6]。
        return self.actor(torch.cat((obs, self.encoder(obs_history)), dim=-1))
