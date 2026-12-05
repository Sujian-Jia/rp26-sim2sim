"""用真实 RP26 闭环跑序列策略的 PPO 训练或独立回放。"""
import argparse
import hashlib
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
    parser.add_argument('--height-sweep', action='store_true')
    parser.add_argument('--device', choices=('cpu', 'cuda:0'), default='cpu')
    args = parser.parse_args()
    if args.num_envs < 1 or args.iterations < 1:
        parser.error('num-envs and iterations must be positive')
    if args.checkpoint is not None and not args.checkpoint.is_file():
        parser.error(f'Checkpoint does not exist: {args.checkpoint}')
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
            cfg.gas_spring_force_n = flat.gas_spring_force_n
            cfg.spring_profile = flat.spring_profile
            return cfg

        def configure_runner(cfg):
            cfg.device = args.device
            cfg.policy.actor_hidden_dims = [128, 64, 32]
            cfg.policy.critic_hidden_dims = [256, 128, 64]
            cfg.policy.init_noise_std = 0.15

        def record_schedule(_runner, env, _wrapped):
            # 两臂的每车指令表以物理单位存盘。SHA 相同即可核对实际生成的表逐字节一致。
            import numpy as np
            table = env.command_schedule.cpu().numpy()
            path = args.run_dir / 'command_schedule.npy'
            np.save(path, table, allow_pickle=False)
            print(f'Command schedule SHA-256: {hashlib.sha256(path.read_bytes()).hexdigest()}', flush=True)

        replay_batch = None
        if args.height_sweep:
            from rp26_height_eval import height_sweep
            replay_batch = height_sweep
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
