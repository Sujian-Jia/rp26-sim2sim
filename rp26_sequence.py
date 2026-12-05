"""用真实 RP26 闭环跑序列策略的 PPO 训练或独立回放。"""
import argparse
import hashlib
import math
from pathlib import Path
import sys
import traceback

from isaaclab.app import AppLauncher
from rp26_spring import BASE_FORCE_N, PASSIVE_BASELINE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--num-envs', type=int, default=1)
    parser.add_argument('--iterations', type=int, default=1)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--variant', choices=('A', 'B'), default='B')
    parser.add_argument('--mode', choices=('stable', 'pin'), default='stable')
    parser.add_argument('--initialize-actor', type=Path)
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
    if args.calibrated_height and (args.variant != 'A' or not (args.warm_start or args.checkpoint)):
        parser.error('Calibrated height needs the direct-height variant and a local checkpoint')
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
        from rp26_flat_env import run_batch
        from rp26_sequence_env import DirectHeightCfg, SequenceCfg, SequenceEnv
        from rsl_rl.runners import OnPolicyRunner
        from rp26_sequence_policy import SequenceRunner

        def configure(flat):
            # 复用同一车的资产、坐标和被动受力。观测、命令及奖励由 SequenceCfg 负责。
            cfg = DirectHeightCfg() if args.variant == 'A' else SequenceCfg()
            cfg.asset_path = flat.asset_path
            cfg.robot.init_state = flat.robot.init_state
            cfg.scene.num_envs = flat.scene.num_envs
            cfg.sequence_mode = args.mode
            cfg.terrain_curriculum = args.terrain_curriculum
            cfg.terrain_initial_level = args.terrain_start_level
            cfg.domain_randomization = args.domain_randomization
            if cfg.terrain_curriculum:
                from rp26_terrain_curriculum import ENV_SPACING_M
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
                from rp26_warm_start import initialize_from_local_stable
                initialize_from_local_stable(runner, env, args.warm_start, args.run_dir)
            if args.initialize_actor:
                from rp26_warm_start import copy_direct_actor
                copy_direct_actor(runner, args.initialize_actor, args.run_dir)
            env.start_training_variations()

        replay_batch = None
        if args.height_sweep:
            from rp26_height_eval import height_sweep
            replay_batch = height_sweep
        if args.height_reach_probe:
            from rp26_height_reach import reach_probe
            replay_batch = reach_probe
        if args.pin_sweep:
            from rp26_pin_eval import pin_sweep
            replay_batch = pin_sweep
        run_batch(args, launcher.app, configure=configure, env_type=SequenceEnv,
                  configure_runner=configure_runner, initialize_runner=record_schedule,
                  runner_type=OnPolicyRunner if args.variant == 'A' else SequenceRunner,
                  independent_replay=True, replay_batch=replay_batch)
    except Exception:
        traceback.print_exc()
        return 1
    finally:
        launcher.app.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
