"""验证近目标跟踪奖励能否减少倒车和俯仰失稳。"""
import os
import sys
import traceback

from isaaclab.app import AppLauncher
from rp26.rp26_flat import parse_args


def main():
    args = parse_args()
    sys.argv = sys.argv[:1]
    app = AppLauncher(headless=not args.gui, device='cpu', fast_shutdown=True).app
    try:
        import torch
        from isaaclab.utils import configclass
        from rp26.experiments.rp26_balance_env import BalanceCfg, BalanceEnv
        from rp26.rp26_flat_env import run_batch

        @configclass
        class TrackingCfg(BalanceCfg):
            # 奖励系数写入 env.yaml。前速带宽是 m/s，偏航带宽是 rad/s。
            tight_speed_weight: float = 0.8
            tight_speed_band_m_s: float = 0.10
            tight_yaw_weight: float = 0.4
            tight_yaw_band_rad_s: float = 0.20
            pitch_angle_weight: float = 6.0
            roll_angle_weight: float = 1.5

        class TrackingEnv(BalanceEnv):
            def _get_rewards(self):
                # 仍使用 27 维观测和 6 个动作。新项只参与 PPO 对训练行为的评分。
                reward = super()._get_rewards()
                velocity, angular, gravity = self.upright_frame_state()
                cfg = self.cfg
                speed_error = (self.commands[:, 0] - velocity[:, 1]).abs()
                yaw_error = (self.commands[:, 1] - angular[:, 2]).abs()
                # 在接近目标时给更清晰的每步反馈。重力 Y 投影反映绕横轴 X 的俯仰。
                return (reward + cfg.tight_speed_weight * torch.exp(-speed_error / cfg.tight_speed_band_m_s)
                        + cfg.tight_yaw_weight * torch.exp(-yaw_error / cfg.tight_yaw_band_rad_s)
                        - cfg.pitch_angle_weight * gravity[:, 1].square()
                        - cfg.roll_angle_weight * gravity[:, 0].square())

        def configure(base):
            cfg = TrackingCfg()
            cfg.from_dict(base.to_dict())
            cfg.pitch_rate_weight = 0.15
            return cfg

        run_batch(args, app, configure=configure, env_type=TrackingEnv)
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    app.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
