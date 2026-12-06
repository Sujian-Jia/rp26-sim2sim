"""用本车已验收的 Stable 初始化候选 A/B，随后仍由真实 PPO 学习。"""
import hashlib
import json

import torch
from rsl_rl.modules import ActorCritic

from rp26.rp26_observation import FRAME_DIM, HIP_SCALE, STABLE_COMMAND_SCALE, WHEEL_SCALE


def legacy_actor(source, device):
    # 内部策略来自 27/2/6 本车 PPO，模型只用于生成平衡起点和本地监督数据。
    actor = ActorCritic(27, 27, 6, actor_hidden_dims=[64, 64], critic_hidden_dims=[64, 64], activation='elu')
    state = torch.load(source, map_location=device, weights_only=True)
    actor.load_state_dict(state['model_state_dict'])
    return actor.to(device).eval().actor


def input_map(variant):
    # 给出旧 27 列分别对应的新列，以及恢复旧量纲所需的线性倍数。新加的 height 初值为零权重。
    if variant == 'A':
        return tuple(range(11)) + tuple(range(12, 28)), (1.0,) * 27
    indices = (25, 26, 27, 0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12,
               13, 14, 16, 17, 15, 18, 19, 20, 22, 23, 21, 24)
    scales = ((1.0,) * 3 + (4.0,) * 3 + (1.0,) * 3
              + tuple(1 / value for value in STABLE_COMMAND_SCALE[:2]) + (1 / HIP_SCALE,) * 4
              + (20.0,) * 4 + (20 / WHEEL_SCALE,) * 2 + (1.0,) * 6)
    return indices, scales


def calibrated_height_labels(observation, baseline, midpoint, mirror):
    # 观测第 11 列是米制目标高度。0.011 m 对应约一个单位的归一化髋动作。
    # 四髋镜像方向来自实车模型的点动测量。轮动作沿用该状态的本车平衡输出。
    displacement = (observation[:, 11:12] - midpoint) / 0.011
    label = baseline.clone()
    label[:, :4] = (baseline[:, :4] + displacement * mirror).clamp(-1, 1)
    return label


def initialize_from_local_stable(runner, env, source, run_dir):
    teacher = legacy_actor(source, env.device)
    student = runner.alg.policy.actor
    has_encoder = env.cfg.observation_variant == 'B'
    target_actor = student.actor if has_encoder else student
    indices, scales = input_map(env.cfg.observation_variant)
    with torch.no_grad():
        # 后两层的网络结构与旧 actor 完全相同。首层重排列并补偿输入缩放，动作次序保持原样。
        target_actor[0].weight.zero_()
        target_actor[0].weight[:, list(indices)] = teacher[0].weight * teacher[0].weight.new_tensor(scales)
        target_actor[0].bias.copy_(teacher[0].bias)
        for layer in (2, 4):
            target_actor[layer].load_state_dict(teacher[layer].state_dict())

    metrics = {'fit_updates': 0, 'samples': 0}
    if has_encoder:
        # 用相同物理台架采样；只有编码器拟合真值速度。真实 PPO 启动后仍用当前 rollout 做监督。
        observations, targets, teacher_actions = [], [], []
        env.reset()
        with torch.no_grad():
            for _ in range(400):
                obs = env._get_observations()['policy']
                # 直接调用未扩展的共享逻辑。A 的 28 列输入只需移除新增的 height 一列。
                direct = env.direct_observation(*env.upright_frame_state())
                action = teacher(torch.cat((direct[:, :11], direct[:, 12:]), dim=1))
                observations.append(obs.detach().clone())
                targets.append(direct[:, :3].detach().clone())
                teacher_actions.append(action.detach().clone())
                env.step(action)
        observations, targets, teacher_actions = map(torch.cat, (observations, targets, teacher_actions))
        history = observations[:, FRAME_DIM:]
        opt = torch.optim.Adam(student.encoder.parameters(), lr=1e-3)
        generator = torch.Generator(device=env.device).manual_seed(42)
        for _ in range(800):
            ids = torch.randint(len(history), (256,), device=env.device, generator=generator)
            opt.zero_grad()
            torch.nn.functional.mse_loss(student.encoder(history[ids]), targets[ids]).backward()
            opt.step()
        with torch.no_grad():
            metrics = dict(fit_updates=800, samples=len(targets),
                           velocity_rmse_m_s=(student.encoder(history) - targets).square().mean(dim=0).sqrt().tolist(),
                           imitation_rmse=(student(observations) - teacher_actions).square().mean().sqrt().item())
    if env.cfg.sequence_reward == 'fudan_stable_calibrated_height':
        # 先沿用同一条点动采样路线。髋目标过小或过大时，样本中的速度和姿态也会随之变化。
        states, baseline_actions = [], []
        env.reset()
        midpoint = env.cfg.sequence_height_default_m
        low, high = env.cfg.sequence_height_bounds_m
        mirror = env.commands.new_tensor((1., -1., -1., 1.))
        with torch.no_grad():
            for _ in range(300):
                observation = env._get_observations()['policy']
                baseline = teacher(torch.cat((observation[:, :11], observation[:, 12:]), dim=1))
                states.append(observation.clone())
                baseline_actions.append(baseline)
                env.step(calibrated_height_labels(observation, baseline, midpoint, mirror))
        states, baseline_actions = torch.cat(states), torch.cat(baseline_actions)
        # 保留同一个物理状态里的其余 27 列。成组三个高度目标要求网络使用高度列来区分髋动作。
        # 配对标签仅用于参数初始化。后续仍由 PPO 按双方相同的物理和奖励采样。
        heights = states.new_tensor((low, midpoint, high))
        height_inputs = states.repeat_interleave(len(heights), dim=0)
        height_inputs[:, 11] = heights.repeat(len(states))
        paired_baseline = baseline_actions.repeat_interleave(len(heights), dim=0)
        forward_trim = env.cfg.height_init_forward_trim_per_s
        if forward_trim:
            # 旧 Stable 当作标签教师。髋伸缩会引入前速漂移，用稽核到的漂移斜率修正教师的前速请求。
            # 单位为 (m/s)/m。原观测第 9 列仍保存真实命令，姿态和位置来自同一条采样轨迹。
            with torch.no_grad():
                teacher_inputs = torch.cat((height_inputs[:, :11], height_inputs[:, 12:]), dim=1)
                teacher_inputs[:, 9] -= forward_trim * (height_inputs[:, 11] - midpoint)
                paired_baseline = teacher(teacher_inputs)
        height_labels = calibrated_height_labels(height_inputs, paired_baseline, midpoint, mirror)
        inputs, output = (height_inputs, height_labels) if env.cfg.paired_height_init else (
            states, calibrated_height_labels(states, baseline_actions, midpoint, mirror))
        fit_inputs = inputs
        if env.cfg.scale_height_init:
            # 原高度只跨 0.015 m，监督梯度很小。初始化拟合时把该列居中并缩放到 [-1, 1]。
            # 旧 Stable 复制过来时该列权重恰为 0，两种输入坐标中的初始输出相等。
            scale = (high - low) / 2
            fit_inputs = inputs.clone()
            fit_inputs[:, 11] = (inputs[:, 11] - midpoint) / scale
        opt = torch.optim.Adam(target_actor.parameters(), lr=2e-4)
        generator = torch.Generator(device=env.device).manual_seed(42)
        for _ in range(1000):
            indices = torch.randint(len(inputs), (128,), device=env.device, generator=generator)
            opt.zero_grad()
            error = target_actor(fit_inputs[indices]) - output[indices]
            loss = error[:, :4].square().mean() + 4.0 * error[:, 4:].square().mean()
            loss.backward()
            opt.step()
        with torch.no_grad():
            if env.cfg.scale_height_init:
                # 将 (h - midpoint)/scale 折叠到首层权重和偏置。PPO、ONNX 和两端回放仍直接输入米数 h。
                before_fold = target_actor(fit_inputs)
                layer = target_actor[0]
                layer.weight[:, 11].div_(scale)
                layer.bias.sub_(midpoint * layer.weight[:, 11])
                fold_error = (target_actor(inputs) - before_fold).abs().max().item()
                if fold_error > 1e-5:
                    raise RuntimeError(f'Height scaling fold changed the actor output: {fold_error:g}')
                metrics['scale_fold_max_abs_action_error'] = fold_error
            # 固定同一状态后分别换高低命令，投影到四髋同步伸缩方向。增益单位是归一化动作每米。
            predictions = target_actor(height_inputs).reshape(len(states), len(heights), 6)
            swing = (predictions[:, -1, :4] - predictions[:, 0, :4]) * mirror
            metrics.update(fit_updates=1000, samples=len(inputs),
                           physical_samples=len(states), paired_height_init=env.cfg.paired_height_init,
                           scale_height_init=env.cfg.scale_height_init,
                           forward_label_trim_per_s=forward_trim,
                           imitation_rmse=(target_actor(inputs) - output).square().mean().sqrt().item(),
                           fixed_state_extension_gain_per_m=(swing.mean() / (high - low)).item(),
                           labeled_height_gain_action_per_m=1 / 0.011)
    metrics.update(path=str(source.resolve()), sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                   variant=env.cfg.observation_variant, teacher_used_for_run_time=False)
    (run_dir / 'initialization.json').write_text(json.dumps(metrics, indent=2) + '\n')
    print(f'Local RP26 Stable initialization: {metrics}', flush=True)
    # 让 A、B 都从第一张训练指令表重新开始。B 监督采样阶段消耗的回合不得挤占 PPO 预算。
    env.command_episode.zero_()
    env.reset()


def copy_direct_actor(runner, source, run_dir, *, target=None, record='initialization.json'):
    # 同一 28 维合同可直接复用本车的 Actor 初始化，另一个任务仍使用自己的价值网络及 PPO 更新。
    saved = torch.load(source, map_location=runner.device, weights_only=True)['model_state_dict']
    weights = {key.removeprefix('actor.'): value for key, value in saved.items() if key.startswith('actor.')}
    target = runner.alg.policy.actor if target is None else target
    target.load_state_dict(weights, strict=True)
    metadata = {'path': str(source.resolve()), 'sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                'variant': 'A', 'copy': 'actor weights only'}
    (run_dir / record).write_text(json.dumps(metadata, indent=2) + '\n')
