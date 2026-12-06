"""RP26 closed-loop flat-ground baseline for Isaac Lab 2.1 and RSL-RL 2.3.1."""

# 这是命令行入口。它读参数并启动 Isaac Sim，具体搭场景、训练和回放在 rp26_flat_env.py。
# 阅读顺序建议从文件末尾的 __main__ 开始，再跟着 parse_args() 和 main() 看。
import argparse
import math
from pathlib import Path
import sys
import traceback

from isaaclab.app import AppLauncher
from rp26.rp26_spring import BASE_FORCE_N, LEGACY, SPRING_MODES


def parse_args():
    # --run-dir 指定本次产物目录，外层 Shell 脚本会为每次运行创建一个。
    # --num-envs 是并行车的数量，--iterations 是 PPO 更新次数；两者都不是物理步数。
    # --checkpoint 选择加载已有的 .pt 文件做回放；--gui 只用于这个回放模式。
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--num-envs', type=int, default=8)
    parser.add_argument('--iterations', type=int, default=40)
    parser.add_argument('--checkpoint', type=Path, help='Replay a checkpoint produced by this script.')
    parser.add_argument('--gui', action='store_true', help='Show replay in the Isaac Lab window.')
    # 与旧的无推力模型做对照时，默认仍是 0；本车标称值为每侧 500 N，使用时显式传入。
    parser.add_argument('--gas-spring-force', type=float, default=0.0, metavar='N',
                        help='Extension force in newtons per gas spring. Default: 0 (off).')
    # 查表模式从共享力表获得每侧实际轴力，410 N 为力表基值。
    parser.add_argument('--spring-profile', choices=SPRING_MODES, default=LEGACY)
    parser.add_argument('--replay-cpu', action='store_true', help='Load an existing PPO checkpoint on the CPU.')
    parser.add_argument('--preflight', action='store_true', help='Check support and all six closures before replay.')
    args = parser.parse_args()
    if args.spring_profile != LEGACY:
        if args.gas_spring_force not in (0.0, BASE_FORCE_N):
            parser.error('Lookup profile base force is fixed at 410 N')
        args.gas_spring_force = BASE_FORCE_N
    # 先检查参数和文件是否可用，再启动耗时的模拟器。
    if args.num_envs < 1 or args.iterations < 1:
        parser.error('--num-envs and --iterations must be positive')
    if not math.isfinite(args.gas_spring_force) or args.gas_spring_force < 0:
        parser.error('--gas-spring-force must be finite and nonnegative')
    if args.replay_cpu and args.checkpoint is None:
        parser.error('--replay-cpu requires --checkpoint')
    if args.gui and args.checkpoint is None:
        parser.error('--gui needs --checkpoint')
    if args.checkpoint is not None and not args.checkpoint.is_file():
        parser.error(f'Checkpoint does not exist: {args.checkpoint}')
    return args


def main(args):
    # Match the previously verified CPU PhysX loop solver. PPO runs on CUDA.
    # 参数已经保存在 args 中，从进程参数列表移走项目选项，以免 Kit 再解析它们。
    # 默认无界面加载资产并计算物理；CPU 解闭环，训练用的 GPU 由环境文件单独配置。
    # 这个入口实测用 Kit 快速关闭可正常退出，所以要在关闭之前把异常打印到日志。
    sys.argv = sys.argv[:1]
    launcher = AppLauncher(headless=not args.gui, device='cpu', fast_shutdown=True)
    try:
        # 环境依赖 Isaac Sim 扩展。等 AppLauncher 启动 Kit 再导入，扩展才可用。
        from rp26.rp26_flat_env import run_batch

        run_batch(args, launcher.app)
    except Exception:
        # Keep the original exception visible before Kit shuts down logging.
        traceback.print_exc()
        return 1
    # 无论批次成功或抛异常，finally 都负责关闭 Isaac Sim。
    finally:
        launcher.app.close()


# 只有直接运行此文件才开始训练流程。SystemExit 让 Shell 能读到成功或失败状态。
if __name__ == '__main__':
    raise SystemExit(main(parse_args()))
