"""在三档高度逐项重放冻结工况，同时按铰心距离测量两个腿长。"""
import csv

import torch
from isaaclab.utils.math import quat_apply
from pxr import Usd

from rp26.rp26_flat_env import REPLAY_CASES, ground, replay


class IsaacLegGeometry:
    def __init__(self, env):
        # 从 USD 取髋、轮轴锚点。腿长定义与落地探针一致，是两铰心的三维距离，单位为 m。
        stage = Usd.Stage.Open(env.cfg.asset_path)
        joints = ground.loops['leg_joints'](stage.GetDefaultPrim())
        ids, offsets = [], []
        for side in ground.SIDES:
            for joint_name, endpoint in ((f'{side}_hip_primary_joint', 0), (f'{side}_wheel_joint', 1)):
                joint = joints[joint_name]
                body = (joint.GetBody0Rel() if endpoint == 0 else joint.GetBody1Rel()).GetTargets()[0].name
                ids.append(env.robot.body_names.index(body))
                offsets.append(tuple(ground.loops['local_frame'](joint, endpoint).ExtractTranslation()))
        self.ids = ids
        self.offsets = torch.tensor(offsets, dtype=torch.float32, device=env.device)

    def measure(self, env):
        # body_link 位姿以连杆原点为基准。先转局部锚点，再加上该连杆的世界位置。
        data = env.robot.data
        points = data.body_link_pos_w[0, self.ids] + quat_apply(data.body_link_quat_w[0, self.ids], self.offsets)
        lengths = (points[::2] - points[1::2]).norm(dim=-1)
        strokes = data.joint_pos[0, env.gas_spring_ids] + env.spring_zero_m
        return [*lengths.tolist(), *strokes.tolist()]


HEIGHT_FIELDS = ('neg_leg_m', 'pos_leg_m', 'neg_stroke_m', 'pos_stroke_m')


def height_sweep(env, wrapped, runner, app, run_dir):
    geometry = IsaacLegGeometry(env)
    low, high = env.cfg.sequence_height_bounds_m
    with (run_dir / 'replay.csv').open('x', newline='') as results, (run_dir / 'height_steps.csv').open('x', newline='') as steps:
        scores, samples = csv.writer(results), csv.writer(steps)
        # 延用冻结回放列，最后加目标高度，按该列区分三组工况。
        scores.writerow(('case', 'target_m_s', 'target_rad_s', 'elapsed_s', 'fell', 'mean_m_s', 'mean_rad_s',
                         'rmse_m_s', 'rmse_rad_s', 'max_sampled_gap_mm', 'cmd_height_m'))
        samples.writerow(('case', 't_s', 'cmd_height_m', 'base_z_m', *HEIGHT_FIELDS, 'max_abs_hip_nm', 'hip_at_limit_count'))
        for height in (low, env.cfg.sequence_height_default_m, high):
            env.fixed_height_m = height

            def write_step(current, name, elapsed):
                z = current.robot.data.root_pos_w[0, 2] - current.scene.env_origins[0, 2]
                # 读取 PhysX 执行器广义力而非位置误差乘 Kp，旋转髋关节的单位为 N·m。
                effort = current.robot.root_physx_view.get_dof_actuation_forces()[0, current.hip_ids].abs()
                samples.writerow((name, f'{elapsed:.4f}', height, z.item(), *geometry.measure(current),
                              effort.max().item(), int((effort >= 119.9).sum().item())))

            rows = replay(env, wrapped, runner, app, False, sample=write_step)
            if len(rows) != len(REPLAY_CASES):
                raise RuntimeError(f'Incomplete replay at height {height} m')
            scores.writerows((*row, height) for row in rows)
