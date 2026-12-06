"""用真实 RP26 闭环跑序列策略的 PPO 训练或独立回放。"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import traceback

from isaaclab.app import AppLauncher
from rp26.rp26_spring import BASE_FORCE_N, PASSIVE_BASELINE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--num-envs', type=int, default=1)
    parser.add_argument('--iterations', type=int, default=1)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--variant', choices=('A', 'B'), default='B')
    parser.add_argument('--mode', choices=('stable', 'pin', 'upstairs', 'jump'), default='stable')
    parser.add_argument('--initialize-actor', type=Path)
    parser.add_argument('--jump-stable', type=Path)
    parser.add_argument('--upstairs-support-reward', action='store_true')
    replay_mode = parser.add_mutually_exclusive_group()
    replay_mode.add_argument('--height-sweep', action='store_true')
    replay_mode.add_argument('--height-reach-probe', action='store_true')
    replay_mode.add_argument('--pin-sweep', action='store_true')
    parser.add_argument('--hip-scale-deg', choices=(4.0, 6.0), default=4.0, type=float)
    parser.add_argument('--terrain-curriculum', action='store_true')
    parser.add_argument('--terrain-start-level', type=int, default=0)
    parser.add_argument('--domain-randomization', action='store_true')
    parser.add_argument('--warm-start', type=Path)
    parser.add_argument('--calibrated-height', action='store_true')
    parser.add_argument('--paired-height-init', action='store_true')
    parser.add_argument('--scale-height-init', action='store_true')
    parser.add_argument('--height-init-forward-trim-per-s', type=float, default=0.0)
    parser.add_argument('--warm-architecture', action='store_true')
    parser.add_argument('--device', choices=('cpu', 'cuda:0'), default='cpu')
    args = parser.parse_args()
    if args.num_envs < 1 or args.iterations < 1:
        parser.error('num-envs and iterations must be positive')
    if args.checkpoint is not None and not args.checkpoint.is_file():
        parser.error(f'Checkpoint does not exist: {args.checkpoint}')
    if args.warm_start and (args.checkpoint is not None or not args.warm_start.is_file()):
        parser.error('Warm start takes a local RP26 Stable checkpoint and is only used for training')
    if args.initialize_actor and (args.warm_start or args.checkpoint or args.variant != 'A' or not args.initialize_actor.is_file()):
        parser.error('Actor initialization takes a local A checkpoint, without another weight option')
    if args.mode == 'jump' and (args.variant != 'A' or not args.warm_start or not args.jump_stable or not args.jump_stable.is_file()):
        parser.error('Jump diagnostic uses the two local RP26 Jump/Stable actor sources with variant A')
    if args.upstairs_support_reward and (args.mode != 'upstairs' or args.variant != 'A' or args.terrain_curriculum):
        parser.error('Upstairs support reward requires A on the isolated 5/10 mm course')
    if args.calibrated_height and (args.variant != 'A' or not (args.warm_start or args.checkpoint)):
        parser.error('Calibrated height needs the direct-height variant and a local checkpoint')
    if args.paired_height_init and not (args.calibrated_height and args.warm_start and args.mode == 'stable'):
        parser.error('Paired height initialization requires calibrated Stable training and a local warm start')
    if args.scale_height_init and not args.paired_height_init:
        parser.error('Scaled height initialization requires the paired height labels')
    if not math.isfinite(args.height_init_forward_trim_per_s) or (
        args.height_init_forward_trim_per_s != 0.0 and not args.scale_height_init
    ):
        parser.error('Height-dependent forward trim must be finite and requires scaled paired height labels')
    if not 0 <= args.terrain_start_level <= 5 or (args.terrain_start_level and not args.terrain_curriculum):
        parser.error('Terrain start level must be 0..5 and nonzero levels require --terrain-curriculum')
    args.gui = False
    args.replay_cpu = args.checkpoint is not None and args.device == 'cpu'
    args.preflight = True
    args.gas_spring_force = BASE_FORCE_N
    args.spring_profile = PASSIVE_BASELINE
    sys.argv = sys.argv[:1]
    launcher = AppLauncher(headless=True, device='cpu', fast_shutdown=True)
    try:
        from rp26.rp26_flat_env import run_batch
        from rp26.rp26_sequence_env import DirectHeightCfg, SequenceCfg, SequenceEnv
        from rsl_rl.runners import OnPolicyRunner
        from rp26.rp26_sequence_policy import SequenceRunner

        env_type = SequenceEnv
        if args.mode == 'jump':
            from rp26.rp26_jump_env import JumpSequenceEnv
            env_type = JumpSequenceEnv

        def configure(flat):
            # 复用同一车的资产、坐标和被动受力。观测、命令及奖励由 SequenceCfg 负责。
            cfg = DirectHeightCfg() if args.variant == 'A' else SequenceCfg()
            cfg.asset_path = flat.asset_path
            cfg.robot.init_state = flat.robot.init_state
            cfg.scene.num_envs = flat.scene.num_envs
            cfg.sequence_mode = args.mode
            cfg.upstairs_support_reward = args.upstairs_support_reward
            if args.upstairs_support_reward:
                cfg.sequence_reward = 'upstairs_velocity_plus_support'
            cfg.terrain_curriculum = args.terrain_curriculum
            cfg.terrain_initial_level = args.terrain_start_level
            cfg.domain_randomization = args.domain_randomization
            if cfg.terrain_curriculum:
                from rp26.rp26_terrain_curriculum import ENV_SPACING_M
                cfg.scene.env_spacing = ENV_SPACING_M
            cfg.gas_spring_force_n = flat.gas_spring_force_n
            cfg.spring_profile = flat.spring_profile
            cfg.hip_action_scale_rad = math.radians(args.hip_scale_deg)
            if args.calibrated_height:
                # 取 4° 和 6° 共用实测范围的内段。原三档窗口仍有单独留存的回放。
                cfg.sequence_height_bounds_m = (0.105, 0.120)
                cfg.sequence_height_default_m = 0.1125
                cfg.height_reward_weight = 2.0
                cfg.height_reward_sigma_m2 = 0.000064
                cfg.sequence_reward = 'fudan_stable_calibrated_height'
                cfg.paired_height_init = args.paired_height_init
                cfg.scale_height_init = args.scale_height_init
                cfg.height_init_forward_trim_per_s = args.height_init_forward_trim_per_s
            source = args.warm_start or args.initialize_actor
            cfg.warm_start_source = str(source.resolve()) if source else ''
            return cfg

        def configure_runner(cfg):
            cfg.device = args.device
            cfg.policy.actor_hidden_dims = [128, 64, 32]
            cfg.policy.critic_hidden_dims = [256, 128, 64]
            cfg.policy.init_noise_std = 0.15
            if args.warm_start or args.initialize_actor or args.warm_architecture:
                # 两个候选共用原 RP26 actor 隐层大小，较小探索幅度允许 PPO 从平衡附近学习。
                cfg.policy.actor_hidden_dims = [64, 64]
                cfg.policy.init_noise_std = 0.035
                cfg.algorithm.learning_rate = 7e-6
                cfg.algorithm.schedule = 'fixed'
                cfg.algorithm.entropy_coef = 0.001

        def record_schedule(runner, env, _wrapped):
            # 两臂的每车指令表以物理单位存盘。SHA 相同即可核对实际生成的表逐字节一致。
            import numpy as np
            table = env.command_schedule.cpu().numpy()
            path = args.run_dir / 'command_schedule.npy'
            np.save(path, table, allow_pickle=False)
            print(f'Command schedule SHA-256: {hashlib.sha256(path.read_bytes()).hexdigest()}', flush=True)

            if args.warm_start:
                from rp26.rp26_warm_start import initialize_from_local_stable
                initialize_from_local_stable(runner, env, args.warm_start, args.run_dir)
            if args.initialize_actor:
                from rp26.rp26_warm_start import copy_direct_actor
                copy_direct_actor(runner, args.initialize_actor, args.run_dir)
            if args.mode == 'jump':
                # 独立 Stable actor 只在 28 步 Jump 窗口外生效，PPO 更新输出仍来自 Jump 网络。
                import copy
                from rp26.rp26_warm_start import copy_direct_actor
                stable_model = copy.deepcopy(runner.alg.policy.actor).eval().requires_grad_(False)
                copy_direct_actor(runner, args.jump_stable, args.run_dir, target=stable_model, record='stable_initializer.json')
                env.baseline = stable_model.to(env.device)
                env.reset()
            env.start_training_variations()

        replay_batch = None
        if args.height_sweep:
            from rp26.rp26_height_eval import height_sweep
            replay_batch = height_sweep
        if args.height_reach_probe:
            from rp26.rp26_height_reach import reach_probe
            replay_batch = reach_probe
        if args.pin_sweep:
            from rp26.rp26_pin_eval import pin_sweep
            replay_batch = pin_sweep
        def write_training_events(env, out):
            # 保存训练内每个克隆的计数，与独立探针核对。5 和 10 mm 分开报告。
            if args.upstairs_support_reward:
                events = dict(height_m=env.upstairs_step_height.tolist(), top=env.upstairs_top_count.tolist(),
                              exit=env.upstairs_exit_count.tolist())
                (out / 'upstairs_support_counts.json').write_text(json.dumps(events, indent=2) + '\n')
            if args.mode == 'jump':
                events = dict(zip(('requests', 'flights', 'touchdowns', 'post_request_falls'),
                                  map(int, env.events.tolist())))
                (out / 'jump_counts.json').write_text(json.dumps(events, indent=2) + '\n')

        run_batch(args, launcher.app, configure=configure, env_type=env_type,
                  configure_runner=configure_runner, initialize_runner=record_schedule,
                  runner_type=OnPolicyRunner if args.variant == 'A' else SequenceRunner,
                  independent_replay=True, replay_batch=replay_batch,
                  after_training=write_training_events)
    except Exception:
        traceback.print_exc()
        return 1
    finally:
        launcher.app.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
