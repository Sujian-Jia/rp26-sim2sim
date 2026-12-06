"""训练阶段的 RP26 俯仰对照。预检及验收回放均使用原始 CAD 参考起点。"""
import math

from pxr import Usd, UsdGeom
import torch

from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply, quat_mul

from rp26.rp26_flat_env import FlatCfg, FlatEnv, REPLAY_CASES, WHEELS, ground


@configclass
class BalanceCfg(FlatCfg):
    # 观测、动作、500 Hz 物理、50 Hz 控制与原始回放判据均由 FlatCfg 继承。
    # 下列数值均写入 env.yaml，便于从磁盘核对每次实验的实际设定。
    pitch_rate_weight: float = 0.0
    training_reset_pitch_deg: float = 0.0
    # 只调整训练中的指令分布。0.75 表示每次重置有 75% 的概率抽取三条验收指令之一。
    training_gate_command_fraction: float = 0.0


class BalanceEnv(FlatEnv):
    def __init__(self, cfg, wheel_signs, anchors):
        super().__init__(cfg, wheel_signs, anchors)
        self.training_axle_pivot = None
        # 前向速度单位为 m/s，偏航为 rad/s。直接复用指令表，以免抄写时交换列或符号。
        self.gate_commands = torch.tensor([(vx, yaw) for _, vx, yaw in REPLAY_CASES], device=self.device)
        if cfg.training_reset_pitch_deg:
            # 中点从本次训练 USD 两个轮轴关节恢复，坐标为 CAD 参考姿态下的世界米制位置。
            # 绕它旋转整车根坐标可以保留两轮轴的高度，不直接更改关节零位或闭链结构。
            stage = Usd.Stage.Open(cfg.asset_path)
            cache = UsdGeom.XformCache()
            joints = ground.loops['leg_joints'](stage.GetDefaultPrim())
            points = []
            for name in WHEELS:
                joint = joints[name]
                body = stage.GetPrimAtPath(joint.GetBody0Rel().GetTargets()[0])
                pose = cache.GetLocalToWorldTransform(body)
                wheel_axis_origin = (ground.loops['local_frame'](joint, 0) * pose).ExtractTranslation()
                points.append(tuple(wheel_axis_origin))
            self.training_axle_pivot = torch.tensor(points, device=self.device).mean(dim=0)
            print(f'RP26 training reset pivot (world m): {self.training_axle_pivot.tolist()}', flush=True)

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        if self.fixed_command is not None:
            # 预检和回放使用固定指令和原始 CAD 起点，训练抽样只在自由指令下执行。
            return
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        probability = self.cfg.training_gate_command_fraction
        if probability > 0.0:
            use_gate_command = torch.rand(len(env_ids), device=self.device) < probability
            chosen_env_ids = env_ids[use_gate_command]
            case_ids = torch.randint(len(self.gate_commands), (len(chosen_env_ids),), device=self.device)
            self.commands[chosen_env_ids] = self.gate_commands[case_ids]
        if self.training_axle_pivot is None:
            return
        state = self.robot.data.default_root_state[env_ids, :7].clone()
        # 世界 +X 是横向轴，按右手定则旋转。正角使轮轴上方的质心往世界 -Y 移动。
        # q 使用 Isaac Lab 的 w,x,y,z 顺序；左乘使旋转发生在世界坐标系。
        half_angle = math.radians(self.cfg.training_reset_pitch_deg) / 2.0
        pitch_q = state.new_tensor((math.cos(half_angle), math.sin(half_angle), 0.0, 0.0))
        pitch_q = pitch_q.expand(len(env_ids), -1)
        pivot = self.training_axle_pivot.expand(len(env_ids), -1)
        state[:, :3] = pivot + quat_apply(pitch_q, state[:, :3] - pivot) + self.scene.env_origins[env_ids]
        state[:, 3:7] = quat_mul(pitch_q, state[:, 3:7])
        self.robot.write_root_pose_to_sim(state, env_ids)

    def _get_rewards(self):
        reward = super()._get_rewards()
        if self.cfg.pitch_rate_weight == 0.0:
            return reward
        # 取统一车体系 X 分量（rad/s）。平方对前倾和后倾等价，不惩罚 Z 轴偏航指令。
        # 这项分数在机身快速摆动时先产生反馈，和原有的重力投影倾斜惩罚同时使用。
        _, angular, _ = self.upright_frame_state()
        return reward - self.cfg.pitch_rate_weight * angular[:, 0].square()
