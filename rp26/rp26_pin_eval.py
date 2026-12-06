"""由独立加载的 Pin 权重实测两个旋转方向。"""
import csv
import math
import statistics

import torch


@torch.inference_mode()
def pin_sweep(env, wrapped, runner, app, run_dir):
    policy = runner.get_inference_policy(device=env.device)
    with (run_dir / 'spin_trace.csv').open('x', newline='') as trace, (run_dir / 'spin_summary.csv').open('x', newline='') as summary:
        steps, scores = csv.writer(trace), csv.writer(summary)
        steps.writerow(('yaw_target_rad_s', 't_s', 'v_m_s', 'yaw_rad_s', 'drift_m', 'max_gap_mm', 'fell'))
        scores.writerow(('yaw_target_rad_s', 'elapsed_s', 'fell', 'mean_rad_s', 'rmse_rad_s', 'final_drift_m', 'max_gap_mm'))
        for target in (-0.80, 0.80):
            env.fixed_command = torch.tensor((0.0, target), device=env.device)
            obs, _ = wrapped.reset()
            origin = env.robot.data.root_pos_w[0, :2].clone()
            ys, gaps = [], []
            for tick in range(200):
                speed, omega, _ = env.upright_frame_state()
                yaw = omega[0, 2].item()
                ys.append(yaw)
                gap = 1000 * env.closure_gap()[0].item()
                gaps.append(gap)
                drift = (env.robot.data.root_pos_w[0, :2] - origin).norm().item()
                obs, _, done, _ = wrapped.step(policy(obs))
                fell = int(env.reset_terminated[0].item())
                steps.writerow((target, tick * 0.02, speed[0, 1].item(), yaw, drift, gap, fell))
                if done[0]:
                    break
            scores.writerow((target, len(ys) * 0.02, fell, statistics.mean(ys),
                             math.sqrt(statistics.mean([(yaw - target) ** 2 for yaw in ys])), drift, max(gaps)))
