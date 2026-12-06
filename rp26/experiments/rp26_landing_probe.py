"""对照落地时髋部位置保持和气弹簧推力对腿长的影响。"""
import argparse
import csv
from pathlib import Path
import sys
import tempfile

from rp26.experiments.rp26_motion import PROJECT, run_capture
from rp26.rp26_spring import BASE_FORCE_N, LEGACY, V2

PASS = 'PASS: RP26 landing probe'
SIDES = ('neg', 'pos')
# 用户确认的本车单支弹簧标称推力。这个探针在同一场景交替试 0 N 和这个值。
NOMINAL_FORCE_N = 500.0


def probe(output, replay, spring_profile=LEGACY):
    import numpy as np
    import torch
    from isaaclab.app import AppLauncher

    torch.set_num_threads(1)
    app = AppLauncher(headless=True, device='cpu', fast_shutdown=True).app
    try:
        from pxr import Usd, UsdPhysics
        from rp26.rp26_flat_env import FlatCfg, FlatEnv, make_asset, ground
        from rp26.experiments.rp26_motion_video import rotation_matrices

        asset = output / 'probe.usda'
        initial, signs, anchors = make_asset(asset)
        stage = Usd.Stage.Open(str(asset))
        joints = ground.loops['leg_joints'](stage.GetDefaultPrim())
        cfg = FlatCfg()
        cfg.asset_path = str(asset)
        cfg.scene.num_envs = 1
        cfg.robot.init_state = initial
        cfg.spring_profile = spring_profile
        cfg.gas_spring_force_n = BASE_FORCE_N if spring_profile == V2 else NOMINAL_FORCE_N
        env = FlatEnv(cfg, signs, anchors)
        try:
            body_names = list(env.robot.body_names)

            def measure(poses, names):
                # 从刚体姿态和 USD 关节局部锚点恢复铰心的世界坐标，使用与物理解算相同的几何。
                rotation = rotation_matrices(poses[:, 3:7])

                def frame(joint, endpoint):
                    rel = joint.GetBody0Rel() if endpoint == 0 else joint.GetBody1Rel()
                    index = names.index(rel.GetTargets()[0].name)
                    local = ground.loops['local_frame'](joint, endpoint)
                    origin = poses[index, :3] + rotation[index] @ np.asarray(local.ExtractTranslation())
                    axis = rotation[index] @ np.asarray(local.TransformDir(ground.AXLE))
                    return origin, axis

                values = []
                for side in SIDES:
                    hip = joints[f'{side}_hip_primary_joint']
                    wheel = joints[f'{side}_wheel_joint']
                    slide = joints[f'{side}_spring_slide_joint']
                    # 欧氏距离不随整车俯仰而变，只量髋轴铰心与轮轴铰心之间的距离。
                    leg_mm = 1000 * np.linalg.norm(frame(hip, 0)[0] - frame(wheel, 1)[0])
                    a, axis = frame(slide, 0)
                    b, _ = frame(slide, 1)
                    lower_limit = UsdPhysics.PrismaticJoint(slide.GetPrim()).GetLowerLimitAttr().Get()
                    stroke_mm = 1000 * (np.dot(b - a, axis) - lower_limit)
                    values.extend([leg_mm, stroke_mm])
                return values

            fields = ['case', 't_s', 'neg_leg_mm', 'neg_stroke_mm', 'pos_leg_mm', 'pos_stroke_mm',
                      'neg_contact_n', 'pos_contact_n', 'gas_force_n', 'max_gap_mm']
            # 需要复算历史视频时才读取回放文件。落地对照可独立复现。
            if replay is not None:
                with (replay / 'trace.csv').open(newline='', encoding='utf-8') as source:
                    trace = list(csv.DictReader(source))
                with np.load(replay / 'poses.npz') as record:
                    samples = record['poses']
                    names = record['body_names'].tolist()
                if len(trace) != len(samples):
                    raise RuntimeError('Replay pose and trace lengths do not match')
                with (output / 'video_geometry.csv').open('w', newline='', encoding='utf-8') as stream:
                    writer = csv.writer(stream)
                    writer.writerow(fields[:6])
                    for sample, row in zip(samples, trace):
                        writer.writerow([row['case'], row['t_s'], *measure(sample, names)])

            if spring_profile == V2:
                fields = (*fields[:-1], 'neg_spring_applied_n', 'pos_spring_applied_n', fields[-1])
            with (output / 'landing.csv').open('w', newline='', encoding='utf-8') as stream:
                writer = csv.writer(stream)
                writer.writerow(fields)
                zero = torch.zeros_like(env.actions)
                env.fixed_command = torch.zeros(2, device=env.device)
                contacts = [env.wheel_contacts.body_names.index(f'{side}_wheel') for side in SIDES]
                with torch.inference_mode():
                    # 对每种髋驱分别试关弹簧和开弹簧。V2 开启时再记录两侧实际施加推力。
                    trials = (('position_hold', 0.0), ('position_hold', cfg.gas_spring_force_n),
                              ('hips_unpowered', 0.0), ('hips_unpowered', cfg.gas_spring_force_n))
                    for hip_mode, force_n in trials:
                        case = f'{hip_mode}_v2' if spring_profile == V2 and force_n else f'{hip_mode}_{force_n:g}N'
                        if hip_mode == 'hips_unpowered':
                            # PhysX 隐式驱动的刚度和阻尼均为零时，位置与速度误差都不产生驱动力矩。
                            # 两轮保留相同的零速目标，两组的初始姿态和地面也相同。
                            env.robot.write_joint_stiffness_to_sim(0.0, joint_ids=env.hip_ids)
                            env.robot.write_joint_damping_to_sim(0.0, joint_ids=env.hip_ids)
                        # 四组共用机器人、地面及两轮 0 rad/s 目标。髋驱状态固定时，只切换推力。
                        env.gas_spring_efforts.fill_(force_n)
                        env.spring_variable_enabled = spring_profile == V2 and force_n > 0.0
                        env.reset()
                        view = env.robot.root_physx_view
                        stiffness = view.get_dof_stiffnesses()[0, env.hip_ids].tolist()
                        damping = view.get_dof_dampings()[0, env.hip_ids].tolist()
                        print(f'{case}: actual hip stiffness {stiffness}, damping {damping}', flush=True)
                        if hip_mode == 'hips_unpowered':
                            assert max(stiffness + damping) == 0
                        else:
                            assert min(stiffness + damping) > 0
                        for tick in range(31):
                            if tick:
                                _, _, fallen, _, _ = env.step(zero)
                                if fallen[0]:
                                    # step 会自动重置。此后读到的是新一回合起点，结束本组记录。
                                    break
                                if tick == 1:
                                    # applied_torque 是接口通用名。对直线滑动副，数值单位为 N。
                                    efforts = env.robot.data.applied_torque[0, env.gas_spring_ids]
                                    if not torch.allclose(efforts, env.gas_spring_efforts[0]):
                                        raise RuntimeError(f'{case}: unexpected axial forces {efforts.tolist()} N')
                                    print(f'{case}: applied axial forces {efforts.tolist()} N', flush=True)
                            pose = env.robot.data.body_link_state_w[0, :, :7].numpy()
                            forces = env.wheel_contacts.data.net_forces_w[0, contacts, 2].tolist() if tick else [0, 0]
                            values = measure(pose, body_names)
                            gap_mm = 1000 * env.closure_gap()[0].item()
                            applied = env.gas_spring_efforts[0].tolist() if spring_profile == V2 and tick else []
                            if spring_profile == V2 and not tick:
                                applied = [0.0, 0.0]
                            writer.writerow([case, tick * env.step_dt, *values, *forces, force_n, *applied, gap_mm])
                        if tick < 10 or (tick == 10 and fallen[0]):
                            raise RuntimeError(f'{case} terminated before 0.20 s')
        finally:
            env.close()
        print(PASS, flush=True)
    finally:
        app.close()


if __name__ == '__main__':
    if '--run-dir' in sys.argv:
        # 串行门禁包装器管理运行目录和显卡日志，仍用原来的四工况测量函数。
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--run-dir', type=Path, required=True)
        parser.add_argument('--spring-profile', choices=(LEGACY, V2), default=LEGACY)
        args = parser.parse_args()
        sys.argv = sys.argv[:1]
        probe(args.run_dir, None, args.spring_profile)
    elif len(sys.argv) in (3, 4) and sys.argv[1] == '--capture':
        output = Path(sys.argv[2])
        replay = Path(sys.argv[3]) if len(sys.argv) == 4 else None
        sys.argv = sys.argv[:1]
        probe(output, replay)
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--replay-dir', type=Path, help='可选，带 trace.csv 和 poses.npz 的历史视频目录')
        args = parser.parse_args()
        parent = PROJECT / 'logs/rp26_landing'
        parent.mkdir(parents=True, exist_ok=True)
        output = Path(tempfile.mkdtemp(prefix='probe_', dir=parent))
        run_capture(output, args.replay_dir, worker='rp26.experiments.rp26_landing_probe', success_marker=PASS)
        print(f'Landing comparison: {output}')
