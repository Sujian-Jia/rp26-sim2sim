"""采集 RP26 的真实仿真姿态，并在仿真关闭后制作轻量运动视频。"""

import argparse
import csv
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

# 仿真子进程从仓库根目录启动，同一个目录也用于定位 checkpoints 和采集结果。
PROJECT = Path(__file__).resolve().parents[2]
SIM = PROJECT.parent.parent / 'isaacsim-4.5'
CONDA = PROJECT.parent.parent / 'miniconda3'
ENV = CONDA / 'envs/rp26-isaaclab21'
LAB = PROJECT.parent / 'IsaacLab-2.1.0'
LAB_COMMIT = '21f7136325136ca3f6ca4e0a8125edffe5c24f7e'
CHECKPOINT = PROJECT / 'logs/rp26_flat/20261203_214900_19352/model_199.pt'
PASS = 'PASS: RP26 motion capture'


def memory_available_mib():
    # MemAvailable 含 Linux 可以回收的缓存，比只看 free 更接近程序还能使用的物理内存。
    with open('/proc/meminfo', encoding='utf-8') as info:
        for line in info:
            if line.startswith('MemAvailable:'):
                return int(line.split()[1]) // 1024
    raise RuntimeError('Cannot read MemAvailable')


def run_capture(output, checkpoint, *, worker='rp26.experiments.rp26_motion', success_marker=PASS):
    # 用文件锁避免两次演示采集重叠。训练或桌面应用的开销由下面的内存保护另外监测。
    import fcntl

    with (output.parent / '.capture.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        available = memory_available_mib()
        if available < 8 * 1024:
            raise RuntimeError(f'Only {available} MiB RAM available. Need 8192 MiB before starting capture.')
        # 使用与既有训练脚本相同的 Conda 环境及 Isaac Sim 扩展路径。参数通过 argv 传递。
        setup = '''set -e
source "$1/etc/profile.d/conda.sh"
conda activate "$2"
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
source "$3/setup_conda_env.sh"
shift 3
exec "$@"
'''
        log = output / 'capture.log'
        print(f'Capture log: {log}', flush=True)
        # 策略回放需要 .pt 文件，独立物理探针可以只传采集输出目录。
        capture_args = ['--capture', str(output)]
        if checkpoint is not None:
            capture_args.append(str(checkpoint))
        with log.open('w', encoding='utf-8') as stream:
            process = subprocess.Popen(
                ['nice', '-n', '8', 'bash', '-c', setup, 'rp26-motion', str(CONDA), str(ENV), str(SIM),
                 str(ENV / 'bin/python'), '-m', worker, *capture_args],
                cwd=PROJECT, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True,
            )
            peak_rss_mib = 0
            least_available_mib = available
            deadline = time.monotonic() + 120
            try:
                while process.poll() is None:
                    available = memory_available_mib()
                    least_available_mib = min(least_available_mib, available)
                    try:
                        for line in Path(f'/proc/{process.pid}/status').read_text().splitlines():
                            if line.startswith('VmRSS:'):
                                peak_rss_mib = max(peak_rss_mib, int(line.split()[1]) // 1024)
                    except FileNotFoundError:
                        pass  # 进程可能正好在本次采样前退出。
                    # 给桌面保留 3.5 GiB 余量。若继续运行不安全，就结束本次独立的采集进程组。
                    if available < 3584 or time.monotonic() > deadline:
                        raise RuntimeError(f'Capture guard stopped the run ({available} MiB available or time limit); see {log}')
                    time.sleep(0.25)
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                print(f'Capture resources: lowest available RAM {least_available_mib} MiB, '
                      f'peak process RSS {peak_rss_mib} MiB', flush=True)
        if process.returncode != 0 or success_marker not in log.read_text(errors='replace').splitlines():
            raise RuntimeError(f'Capture incomplete (exit {process.returncode}); see {log}')


def capture(output, checkpoint):
    import numpy as np
    import torch
    from isaaclab.app import AppLauncher

    torch.set_num_threads(1)
    # 这里只做 CPU 物理和策略推理，因此不打开窗口、RTX 相机或录制扩展。
    launcher = AppLauncher(headless=True, device='cpu', fast_shutdown=True)
    try:
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
        from rsl_rl.runners import OnPolicyRunner
        from rp26.rp26_flat_env import FlatCfg, FlatEnv, REPLAY_CASES, WHEEL_SCALE, make_asset, runner_cfg
        from rp26.experiments.rp26_motion_video import export_geometry

        class MotionEnv(FlatEnv):
            capture_sample = None

            def _get_dones(self):
                fallen, timeout = super()._get_dones()
                if self.capture_sample is not None:
                    # Isaac Lab 紧接着会自动重置跌倒的车。必须在此取样，才能在视频中保留终止姿态。
                    self.capture_sample(bool(fallen[0]))
                return fallen, timeout

        asset = output / 'rp26_training.usda'
        initial, signs, anchors = make_asset(asset)
        cfg = FlatCfg()
        cfg.asset_path = str(asset)
        cfg.robot.init_state = initial
        cfg.scene.num_envs = 1
        env = MotionEnv(cfg, signs, anchors)
        try:
            wrapped = RslRlVecEnvWrapper(env)
            ppo = runner_cfg(1)
            ppo.device = 'cpu'
            runner = OnPolicyRunner(wrapped, ppo.to_dict(), device=ppo.device)
            runner.load(str(checkpoint), load_optimizer=False)
            policy = runner.get_inference_policy(device=env.device)
            print(f'Checkpoint: {checkpoint}', flush=True)
            print('Recording fixed starts at 500 Hz physics / 50 Hz control', flush=True)
            data = env.robot.data
            wheels = [env.robot.body_names.index(f'{side}_wheel') for side in ('neg', 'pos')]
            base = env.robot.body_names.index('base_link')
            mass = data.default_mass[0].reshape(-1, 1)
            body_poses, rows, summaries = [], [], []
            cases = (('zero', 0.0, 0.0), *REPLAY_CASES)
            with torch.inference_mode():
                for case, speed, yaw in cases:
                    env.fixed_command = torch.tensor((speed, yaw), device=env.device)
                    obs, _ = wrapped.reset()
                    first_frame = len(rows)
                    zero = torch.zeros_like(env.actions)

                    def sample(fell):
                        velocity, angular, gravity = env.upright_frame_state()
                        # 统一后的车体坐标 Y 向前，Z 向上。俯仰按 X 的右手定则取符号，前倾时为负。
                        pitch = torch.rad2deg(torch.atan2(-gravity[0, 1], -gravity[0, 2])).item()
                        poses = data.body_link_state_w[0, :, :7].clone()
                        # 总质心按各刚体质量加权。它相对两轮轴中点的世界 Y 偏差用毫米记录。
                        # 对转向用例来说这是世界坐标分量。判断静止是否前重时，读 zero 用例的起点。
                        com = (mass * data.body_com_pos_w[0]).sum(dim=0) / mass.sum()
                        com_forward = (com[1] - poses[wheels, 1].mean()).item() * 1000
                        wheel_vel = (data.joint_vel[0, env.wheel_ids] * env.signs).tolist()
                        wheel_target = (env.actions[0, 4:] * WHEEL_SCALE).tolist()
                        body_poses.append(poses.numpy())
                        rows.append((case, (len(rows) - first_frame) * env.step_dt, speed, yaw,
                                     velocity[0, 1].item(), angular[0, 2].item(), pitch,
                                     math.degrees(angular[0, 0].item()), poses[base, 2].item(), com_forward,
                                     *wheel_vel, *wheel_target, env.closure_gap()[0].item() * 1000, int(fell)))

                    sample(False)
                    env.capture_sample = sample
                    for _ in range(round(4.0 / env.step_dt)):
                        obs, _, done, _ = wrapped.step(zero if case == 'zero' else policy(obs))
                        if done[0].item():
                            break
                    env.capture_sample = None
                    count = len(rows) - first_frame
                    if count < 2 or not (rows[-1][-1] or count == round(4.0 / env.step_dt) + 1):
                        raise RuntimeError(f'{case}: incomplete recording')
                    # 动作开始之前的首帧也存了，和训练成绩单的统计口径分开。
                    summaries.append((case, rows[-1][1], rows[-1][-1],
                                      max(abs(row[6]) for row in rows[first_frame:]),
                                      max(row[-2] for row in rows[first_frame:])))
                    print(f'{case}: {count} frames, {rows[-1][1]:.2f} s, '
                          f'fall={rows[-1][-1]}, end pitch={rows[-1][6]:+.2f} deg', flush=True)
            poses = np.asarray(body_poses, dtype=np.float32)
            if not np.isfinite(poses).all() or not np.isfinite([row[1:] for row in rows]).all():
                raise RuntimeError('Non-finite simulation sample')
            np.savez_compressed(output / 'poses.npz', poses=poses, body_names=env.robot.body_names)
            with (output / 'trace.csv').open('w', newline='', encoding='utf-8') as file:
                writer = csv.writer(file)
                writer.writerow(('case', 't_s', 'target_m_s', 'target_rad_s', 'measured_m_s', 'measured_rad_s',
                                 'pitch_deg', 'pitch_rate_deg_s', 'base_z_m', 'com_world_y_from_axles_mm',
                                 'neg_wheel_rad_s', 'pos_wheel_rad_s', 'neg_target_rad_s', 'pos_target_rad_s',
                                 'max_loop_gap_mm', 'fell'))
                writer.writerows(rows)
            with (output / 'summary.csv').open('w', newline='', encoding='utf-8') as file:
                writer = csv.writer(file)
                writer.writerow(('case', 'elapsed_s', 'fell', 'max_abs_pitch_deg', 'max_loop_gap_mm'))
                writer.writerows(summaries)
            # CAD 顶点只导出一次，随后的每一帧只需套用各连杆新姿态。压缩几何仅用于显示。
            export_geometry(asset, env.robot.body_names, output / 'geometry.npz')
        finally:
            env.close()
        print(PASS, flush=True)
    finally:
        launcher.app.close()


def main():
    if len(sys.argv) == 4 and sys.argv[1] == '--capture':
        output, checkpoint = map(Path, sys.argv[2:])
        sys.argv = sys.argv[:1]  # 只让 Kit 看到程序名，避免它误读本项目的参数。
        capture(output, checkpoint)
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=CHECKPOINT)
    args = parser.parse_args()
    checkpoint = args.checkpoint.resolve(strict=True)
    commit = subprocess.check_output(['git', '-C', str(LAB), 'rev-parse', 'HEAD'], text=True).strip()
    if commit != LAB_COMMIT:
        parser.error(f'Expected Isaac Lab v2.1.0 at {LAB_COMMIT}')
    output = PROJECT / 'logs/rp26_motion' / time.strftime(f'%Y%m%d_%H%M%S_{os.getpid()}')
    output.mkdir(parents=True)
    run_capture(output, checkpoint)
    # 仿真进程已 wait，渲染和仿真不会同时占用内存。使用 Base 内现有的 CPU 编码器。
    render_env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    subprocess.run(
        ['nice', '-n', '8', str(CONDA / 'bin/python'), '-m', 'rp26.experiments.rp26_motion_video', str(output)],
        cwd=PROJECT, env=render_env, check=True,
    )
    print(f'PASS: RP26 motion video | {output}', flush=True)


if __name__ == '__main__':
    main()
