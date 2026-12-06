"""在现有平衡策略上点动对称髋输入，记录可达几何和稳定边界。"""
import csv

import torch

from rp26.rp26_height_eval import HEIGHT_FIELDS, IsaacLegGeometry


@torch.inference_mode()
def reach_probe(env, wrapped, runner, app, run_dir):
    geometry = IsaacLegGeometry(env)
    policy = runner.get_inference_policy(device=env.device)
    patterns = {'together': (1., 1., 1., 1.), 'opposed': (1., -1., 1., -1.),
                'mirrored_together': (1., 1., -1., -1.), 'mirrored_opposed': (1., -1., -1., 1.)}
    env.fixed_command = torch.zeros(2, device=env.device)
    with (run_dir / 'height_actuation_reach.csv').open('x', newline='') as stream:
        records = csv.writer(stream)
        records.writerow(('pattern', 'offset_action', 't_s', 'base_z_m', 'fell', 'gap_mm', *HEIGHT_FIELDS))
        for name, values in patterns.items():
            for offset in (-1.0, -0.5, 0.0, 0.5, 1.0):
                observation, _ = wrapped.reset()
                hip_delta = torch.tensor(values, device=env.device) * offset
                for tick in range(55):
                    # 前 15 步靠原策略接地，再在其动作上渐进叠加髋点动。轮动作继续由策略计算。
                    action = policy(observation)
                    gain = min(1.0, max(0.0, (tick - 14) / 8))
                    action[:, :4] = (action[:, :4] + gain * hip_delta).clamp(-1.0, 1.0)
                    height = env.robot.data.root_pos_w[0, 2].item()
                    legs = geometry.measure(env)
                    gap = env.closure_gap()[0].item() * 1000
                    observation, _, _, _ = wrapped.step(action)
                    fell = int(env.reset_terminated[0].item())
                    records.writerow((name, offset, tick * env.step_dt, height, fell, gap, *legs))
                    if fell:
                        break
                print(f'Height reach {name} offset={offset:+.1f} final_z={height:.5f} m fell={fell}', flush=True)
