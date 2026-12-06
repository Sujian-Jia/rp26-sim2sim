"""使用现有 PPO 管线运行 RP26 俯仰奖励和训练起姿对照。"""
import argparse
import math
import sys
import traceback

from isaaclab.app import AppLauncher

from rp26.rp26_flat import parse_args


def main() -> int:
    # 先读取两个训练实验参数，再交给既有入口校验目录、检查点和 500 N 等公共参数。
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--pitch-rate-weight', type=float, default=0.0)
    parser.add_argument('--training-reset-pitch-deg', type=float, default=0.0)
    parser.add_argument('--training-gate-command-fraction', type=float, default=0.0)
    options, rest = parser.parse_known_args()
    if not math.isfinite(options.pitch_rate_weight) or options.pitch_rate_weight < 0:
        parser.error('--pitch-rate-weight must be finite and nonnegative')
    if not math.isfinite(options.training_reset_pitch_deg) or abs(options.training_reset_pitch_deg) > 8:
        parser.error('--training-reset-pitch-deg must lie in [-8, 8]')
    if not 0.0 <= options.training_gate_command_fraction <= 1.0:
        parser.error('--training-gate-command-fraction must lie in [0, 1]')
    sys.argv = [sys.argv[0], *rest]
    args = parse_args()
    sys.argv = sys.argv[:1]
    app = AppLauncher(headless=not args.gui, device='cpu', fast_shutdown=True).app
    try:
        from rp26.experiments.rp26_balance_env import BalanceCfg, BalanceEnv
        from rp26.rp26_flat_env import run_batch

        def configure(base):
            # run_batch 已填好 USD 路径、轮腿参数和并行环境数。复制到派生配置，再记入实验参数。
            cfg = BalanceCfg()
            cfg.from_dict(base.to_dict())
            cfg.pitch_rate_weight = options.pitch_rate_weight
            cfg.training_reset_pitch_deg = options.training_reset_pitch_deg
            cfg.training_gate_command_fraction = options.training_gate_command_fraction
            print(f'RP26 balance experiment: {cfg.pitch_rate_weight=} {cfg.training_reset_pitch_deg=} '
                  f'{cfg.training_gate_command_fraction=}', flush=True)
            return cfg

        run_batch(args, app, configure=configure, env_type=BalanceEnv)
    except Exception:
        # 快速关闭 Kit 前将原始异常写入日志，退出码由外层 Shell 保存。
        traceback.print_exc()
        return 1
    finally:
        app.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
