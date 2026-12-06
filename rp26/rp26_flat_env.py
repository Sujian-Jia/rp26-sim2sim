"""RP26 USD preparation, policy interface, preflight and evaluation."""

# 教学阅读顺序：run_batch() → FlatCfg / FlatEnv → validate_env() → replay()。
# Isaac Lab 在每个控制步调用环境，RSL-RL 接收观测、奖励和结束标记，再更新 PPO 策略。
# env 表示一套独立的地面和机器人。张量的第 0 维一般对应并行环境编号。
import csv
import math
import time
from typing import Sequence

import torch
from pxr import Gf, UsdPhysics
from rsl_rl.runners import OnPolicyRunner

import isaaclab.sim as sim
from isaaclab.actuators import IdealPDActuatorCfg, ImplicitActuatorCfg
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg, ViewerCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensor, ContactSensorCfg
from isaaclab.utils import configclass
from isaaclab.utils.io import dump_yaml
from isaaclab.utils.math import quat_apply
from isaaclab_rl.rsl_rl import (
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg,
    RslRlPpoAlgorithmCfg,
    RslRlVecEnvWrapper,
)

from rp26.mechanism import test_vehicle_ground_contact as ground
from rp26.rp26_observation import HIP_SCALE, WHEEL_SCALE, observation_parts
from rp26.rp26_spring import BASE_FORCE_N, LEGACY, load_profile

# 行动顺序固定为负侧主髋、副髋、正侧主髋、副髋、负侧轮、正侧轮。
# 观测里的关节顺序也跟随这些名称。移植到 MuJoCo 时，需要对应同一物理关节。
HIPS = tuple(ground.loops['joint_name'](side, joint) for side in ground.SIDES for joint in ground.loops['INPUTS'])
WHEELS = tuple(ground.loops['joint_name'](side, 'wheel') for side in ground.SIDES)
GAS_SPRINGS = tuple(ground.loops['joint_name'](side, 'spring_slide') for side in ground.SIDES)
# 把策略的无量纲动作 [-1, 1] 转成髋部位置偏移（弧度）和轮子转速（弧度/秒）。
ROBOT = '/World/envs/env_.*/Robot'
# 每个回放用例是（名称、车体前向速度 m/s、绕竖直方向转速 rad/s）。
REPLAY_CASES = (('stand', 0.0, 0.0), ('forward', 0.20, 0.0), ('turn', 0.0, 0.40))


def make_asset(path, collision_setup=None):
    # 复用已验收的落地资产，其中有轮胎、刚体质量、髋部驱动和两腿共六个闭环。
    # 轮胎初始最低点离地约 10 mm。地面和物理场景由 Isaac Lab 重新创建。
    stage, base, _, _, closures, poses = ground.build_scene(tire_clearance=0.010)
    robot = stage.GetDefaultPrim()
    joints = ground.loops['leg_joints'](robot)
    stage.RemovePrim(ground.FLOOR)
    stage.RemovePrim('/PhysicsScene')
    # PhysX 正向推力沿滑动副的 +X。用两个安装铰心确认它指向从缸端到杆端的伸长方向。
    for side, name in zip(ground.SIDES, GAS_SPRINGS):
        spring = joints[name]
        if UsdPhysics.PrismaticJoint(spring.GetPrim()).GetAxisAttr().Get() != 'X':
            raise ValueError(f'Unexpected prismatic axis on {name}')
        frames = []
        for joint in (spring, joints[f'{side}_spring_cylinder_pivot_joint'], joints[f'{side}_spring_rod_pivot_joint']):
            body = joint.GetBody0Rel().GetTargets()[0]
            frames.append(ground.loops['local_frame'](joint, 0) * poses[body])
        axis = frames[0].TransformDir(ground.AXLE).GetNormalized()
        extension = (frames[2].ExtractTranslation() - frames[1].ExtractTranslation()).GetNormalized()
        if Gf.Dot(axis, extension) < 0.99:
            raise ValueError(f'Positive prismatic force would not extend {name}')
    wheel_signs = []
    forward = Gf.Vec3d(0, 1, 0)
    for name in WHEELS:
        joint = joints[name]
        body = joint.GetBody0Rel().GetTargets()[0]
        # 求世界坐标下的轮轴，用轴向与竖直方向的叉积判断向前滚动的符号。
        # 镜像装配使两轮的原始关节正向相反；wheel_signs 把它们统一为正值向前。
        frame = ground.loops['local_frame'](joint, 0) * poses[body]
        axis = frame.TransformDir(ground.AXLE).GetNormalized()
        rolling = Gf.Dot(Gf.Cross(axis, ground.UP), forward)
        if abs(rolling) < 0.95:
            raise ValueError(f'Unexpected wheel axis for {name}: {axis}')
        wheel_signs.append(1.0 if rolling > 0 else -1.0)
        # 轮驱动只跟踪速度，位置刚度设为 0。MaxForce 对旋转关节是最大扭矩，单位 N·m。
        drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), 'angular')
        drive.CreateTypeAttr('force')
        drive.CreateStiffnessAttr(0.0)
        # Angular drive gains in the USD file are expressed per degree.
        drive.CreateDampingAttr(math.radians(2.0))
        drive.CreateMaxForceAttr(8.0)
    # 把已验收的 CAD 参考姿态写成初始状态。关节零位已编码在 USD 的局部关节坐标中。
    # 四元数按 w、x、y、z 排列，重置时用它恢复车身姿态。
    base_pose = poses[base]
    rotation = base_pose.ExtractRotationQuat()
    initial = ArticulationCfg.InitialStateCfg(
        pos=tuple(base_pose.ExtractTranslation()),
        rot=(rotation.GetReal(), *rotation.GetImaginary()),
        joint_pos={'.*': 0.0},
        joint_vel={'.*': 0.0},
    )
    if collision_setup is not None:
        collision_setup(stage, robot)
    if not stage.GetRootLayer().Export(str(path)):
        raise RuntimeError(f'Could not write asset: {path}')
    # 每个闭环有两个锚点，各自记录所在刚体名称和刚体局部坐标。
    # 约束正常时，把两个点变换到世界坐标后应基本重合。
    anchors = [
        [(body.name, tuple(frame.ExtractTranslation())) for body, frame in pair]
        for pair in closures.values()
    ]
    print(f'RP26 asset: {path} | {len(anchors)} closures | wheel signs {wheel_signs}', flush=True)
    return initial, wheel_signs, anchors


@configclass
class FlatCfg(DirectRLEnvCfg):
    seed = 42
    # 物理每 0.002 s 求解一次，连续 10 个物理步共用一组动作。
    # 策略每 0.02 s 更新一次，即 50 Hz；4 s 对应 200 个控制步。
    decimation = 10
    episode_length_s = 4.0
    # 策略为每台车输出 6 个动作、读取 27 个观测量。无需额外的独立状态向量。
    action_space = 6
    observation_space = 27
    state_space = 0
    ui_window_class_type = None
    viewer = ViewerCfg(eye=(1.2, -1.6, 0.85), lookat=(0.0, 0.0, 0.22))
    sim = sim.SimulationCfg(device='cpu', dt=ground.DT, render_interval=decimation)
    scene = InteractiveSceneCfg(num_envs=8, env_spacing=4.0, replicate_physics=False, filter_collisions=False)
    # 大部分关节靠机构约束被动随动。这里只给四个髋轴和两个轮轴配置主动驱动。
    # stiffness/damping 传 None 时沿用 USD 的对应数值，effort_limit_sim 限制扭矩。
    robot = ArticulationCfg(
        prim_path=ROBOT,
        actuators={
            'hips': ImplicitActuatorCfg(joint_names_expr=list(HIPS), stiffness=None, damping=None, effort_limit_sim=120.0),
            'wheels': ImplicitActuatorCfg(joint_names_expr=list(WHEELS), stiffness=None, damping=None, effort_limit_sim=8.0),
        },
    )
    asset_path: str = ''
    # 旧实验仍可传恒力。V2 以 q_slide 为输入，每 2 ms 查每侧自己的轴向推力表。
    gas_spring_force_n: float = 0.0
    spring_profile: str = LEGACY
    hip_action_scale_rad: float = HIP_SCALE


class FlatEnv(DirectRLEnv):
    # FlatEnv 兼容旧 27 维策略，物理环境只接前速 vx（m/s）和偏航 yaw（rad/s）。
    # 008 三维训练走 rp26_sequence_env.py 的 SequenceEnv + DirectHeightCfg。
    # Isaac 真人入口仍复用 FlatEnv 步进，在 teleop.py 的观测第 11 列（从零起）
    # 插入 height（m），再把 28 维观测送给 A 版 ONNX。
    command_dim = 2

    def __init__(self, cfg, wheel_signs, anchors):
        # 父类先建场景，再初始化物理对象。随后才能按名字查询关节编号。
        # preserve_order=True 保证网络的动作列和我们定义的关节顺序一致。
        force = cfg.gas_spring_force_n
        if not math.isfinite(force) or force < 0:
            raise ValueError('gas_spring_force_n must be finite and nonnegative')
        profile = None if cfg.spring_profile == LEGACY else load_profile(cfg.spring_profile)
        if profile is not None and force != BASE_FORCE_N:
            raise ValueError(f'{cfg.spring_profile} expects its {BASE_FORCE_N:g} N base')
        # IdealPD 的 effort_limit 是轴向力上限。短行程的实际轴力可以超过基值。
        effort_limit = max(map(max, profile['axial_extension_force_n'])) if profile else force
        if force > 0:
            # 通过显式执行器把 N 送到直线关节。K=0、D=0 使这个通道只传递轴向力。
            # PhysX 在缸体与杆之间传递等大反向的内力，闭环自然把力传到大腿和小腿。
            cfg.robot.actuators['gas_springs'] = IdealPDActuatorCfg(
                joint_names_expr=list(GAS_SPRINGS), stiffness=0.0, damping=0.0,
                effort_limit=effort_limit, effort_limit_sim=effort_limit,
            )
        super().__init__(cfg)
        self.gas_spring_ids, spring_names = self.robot.find_joints(GAS_SPRINGS, preserve_order=True)
        if tuple(spring_names) != GAS_SPRINGS:
            raise RuntimeError(f'Expected slides {GAS_SPRINGS}, found {spring_names}')
        if force > 0:
            self.gas_spring_efforts = torch.full((self.num_envs, 2), force, device=self.device)
        else:
            self.gas_spring_efforts = None
        self.spring_variable_enabled = profile is not None
        if profile is not None:
            self.spring_table = torch.tensor(profile['axial_extension_force_n'], device=self.device)
            self.spring_step_m = profile['step_m']
            self.spring_zero_m = self.spring_table.new_tensor([r['ref_stroke_m'] for r in profile['references']])
            self.spring_side = torch.arange(2, device=self.device)
        print(f'RP26 gas spring profile: {cfg.spring_profile}, base/constant {force:g} N per side', flush=True)
        self.hip_ids, hip_names = self.robot.find_joints(HIPS, preserve_order=True)
        self.wheel_ids, wheel_names = self.robot.find_joints(WHEELS, preserve_order=True)
        if tuple(hip_names) != HIPS or tuple(wheel_names) != WHEELS or self.robot.is_fixed_base:
            raise RuntimeError(f'Unexpected articulation: {hip_names}, {wheel_names}, fixed={self.robot.is_fixed_base}')
        self.signs = torch.tensor(wheel_signs, device=self.device)
        self.reference_quat = self.robot.data.default_root_state[:, 3:7]
        self.anchor_ids = torch.tensor(
            [[self.robot.body_names.index(body) for body, _ in pair] for pair in anchors], device=self.device
        )
        self.anchor_offsets = torch.tensor([[offset for _, offset in pair] for pair in anchors], device=self.device)
        # 每行是一台车。动作矩阵有 6 列，指令矩阵有 2 列（前速和偏航角速度）。
        # action_change 给奖励用，记录这次动作相对上一控制步的平均平方变化。
        # fixed_command 用于预检和回放，默认 None 时按回合抽取训练指令。
        self.actions = torch.zeros((self.num_envs, 6), device=self.device)
        self.action_change = torch.zeros(self.num_envs, device=self.device)
        self.commands = torch.zeros((self.num_envs, self.command_dim), device=self.device)
        self.fixed_command = None
        self.lift = 0.0
        self.checking_contact = False

    def _setup_scene(self):
        for env_path in self.scene.env_prim_paths:
            prim = self.scene.stage.DefinePrim(f'{env_path}/Robot', 'Xform')
            if not prim.GetReferences().AddReference(self.cfg.asset_path):
                raise RuntimeError(f'Could not reference {self.cfg.asset_path} at {env_path}')
        # 每个环境有各自的地面，与本环境的轮胎正常碰撞。
        # 地面厚 0.10 m，中心在 z=-0.05 m，所以上表面正好位于 z=0。
        # 4 m 的格距搭配 3.8 m 的地面边长，给相邻地面留间隙。
        floor_cfg = sim.CuboidCfg(
            size=(3.8, 3.8, 0.10),
            collision_props=sim.CollisionPropertiesCfg(contact_offset=0.002, rest_offset=0.0),
            physics_material=sim.RigidBodyMaterialCfg(static_friction=0.8, dynamic_friction=0.7, restitution=0.0),
            visual_material=sim.PreviewSurfaceCfg(diffuse_color=(0.23, 0.25, 0.28)),
        )
        for env_path in self.scene.env_prim_paths:
            floor_cfg.func(f'{env_path}/Floor', floor_cfg, translation=(0.0, 0.0, -0.05))
        # 给并行环境分配碰撞组，在同一批里隔离不同环境的碰撞。
        self.scene.filter_collisions()
        self.robot = self.scene.articulations['robot'] = Articulation(self.cfg.robot)
        # 传感器读取两个轮子碰撞产生的合力，世界坐标的 Z 分量用于判断是否承重。
        self.wheel_contacts = self.scene.sensors['wheels'] = ContactSensor(
            ContactSensorCfg(prim_path=f'{ROBOT}/(neg|pos)_wheel', history_length=0)
        )
        light = sim.DomeLightCfg(intensity=2200.0)
        light.func('/World/Light', light)

    # Isaac Lab 会在回合结束后传入需要重置的环境编号，其他车继续各自的回合。
    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        super()._reset_idx(env_ids)
        data = self.robot.data
        # 默认根状态是相对于各环境原点的模板。先复制，再加并行环境的世界坐标偏移。
        # 根状态依次存位置 3 项、姿态四元数 4 项、线速度和角速度各 3 项。
        # lift 仅点动时将车抬高。写关节状态后同步设置目标，避免上个回合的目标残留。
        root = data.default_root_state[env_ids].clone()
        root[:, :3] += self.scene.env_origins[env_ids]
        root[:, 2] += self.lift
        self.robot.write_root_pose_to_sim(root[:, :7], env_ids)
        self.robot.write_root_velocity_to_sim(root[:, 7:], env_ids)
        self.robot.write_joint_state_to_sim(data.default_joint_pos[env_ids], data.default_joint_vel[env_ids], env_ids=env_ids)
        self.robot.set_joint_position_target(data.default_joint_pos[env_ids], env_ids=env_ids)
        self.robot.set_joint_velocity_target(data.default_joint_vel[env_ids], env_ids=env_ids)
        self.actions[env_ids] = 0.0
        self.action_change[env_ids] = 0.0
        # 让派生任务选择指令维度和采样范围。预检/回放仍只传前速、偏航两值。
        self._reset_commands(env_ids)

    def _reset_commands(self, env_ids):
        if self.fixed_command is None:
            commands = torch.rand((len(env_ids), 2), device=self.device) * 2.0 - 1.0
            commands *= torch.tensor((0.25, 0.5), device=self.device)
            commands[torch.rand(len(env_ids), device=self.device) < 0.25] = 0.0
            self.commands[env_ids, :2] = commands
        else:
            self.commands[env_ids, :2] = self.fixed_command

    def _pre_physics_step(self, actions):
        # 每次网络出新动作时先限幅。用旧动作算出变化量，再把新动作存起来。
        actions = actions.clamp(-1.0, 1.0)
        self.action_change.copy_((actions - self.actions).square().mean(dim=1))
        self.actions.copy_(actions)

    def actuator_actions(self):
        return self.actions

    def _apply_action(self):
        # 每个物理步把缓存里的动作写给执行器。前四列是位置目标，后两列是速度目标。
        # 髋部动作 0.5 表示相对参考零位 +2°，轮子动作 0.5 表示前滚 +4 rad/s。
        applied = self.actuator_actions()
        self.robot.set_joint_position_target(applied[:, :4] * self.cfg.hip_action_scale_rad, joint_ids=self.hip_ids)
        self.robot.set_joint_velocity_target(applied[:, 4:] * self.signs * WHEEL_SCALE, joint_ids=self.wheel_ids)
        # 弹簧受力是物理环境的一部分，每个 2 ms 物理步都写入。六列策略动作仍只给髋和轮。
        if self.gas_spring_efforts is not None:
            if self.spring_variable_enabled:
                # q_slide=0 是 CAD 参考姿态。先加参考行程，再在线性表中用相邻两点插值。
                index = ((self.robot.data.joint_pos[:, self.gas_spring_ids] + self.spring_zero_m)
                         / self.spring_step_m).clamp(0, self.spring_table.shape[1] - 1)
                lower = index.long().clamp(max=self.spring_table.shape[1] - 2)
                near = self.spring_table[self.spring_side, lower]
                far = self.spring_table[self.spring_side, lower + 1]
                self.gas_spring_efforts.copy_(torch.lerp(near, far, index - lower))
            self.robot.set_joint_effort_target(self.gas_spring_efforts, joint_ids=self.gas_spring_ids)

    # 先从 PhysX 读取以刚体原始轴表示的速度、角速度和重力，再按 CAD 参考姿态重表达。
    # 统一后车体 X 为横向、Y 为前向、Z 向上；车身直立时重力投影约为 [0, 0, -1]。
    # 这些量随车身转动。统一坐标和单位对两个模拟器复用策略尤其重要。
    def upright_frame_state(self):
        data = self.robot.data
        return (
            quat_apply(self.reference_quat, data.root_lin_vel_b),
            quat_apply(self.reference_quat, data.root_ang_vel_b),
            quat_apply(self.reference_quat, data.projected_gravity_b),
        )

    def _get_observations(self):
        velocity, angular, gravity = self.upright_frame_state()
        data = self.robot.data
        # 从左到右拼成一行观测。括号内依次为 3+3+3+2+4+4+2+6，共 27 项。
        # 髋角除以 4° 对应的弧度值，髋角速度保留 rad/s，轮速换成前滚正向后除以 8。
        # 最后的动作是刚施加完的那组。下一次策略推理时可以看到它自己的上次动作。
        obs = torch.cat(observation_parts(
            velocity, angular, gravity, self.commands, data.joint_pos[:, self.hip_ids],
            data.joint_vel[:, self.hip_ids], data.joint_vel[:, self.wheel_ids], self.signs, self.actions,
        ), dim=1)
        # 尽早拦住 NaN 或无穷大，避免这些物理异常值进入神经网络。
        if not torch.isfinite(obs).all():
            raise RuntimeError('RP26 has non-finite observations')
        return {'policy': obs}

    def _get_rewards(self):
        velocity, angular, gravity = self.upright_frame_state()
        # 先用参考尺度消除速度误差的单位。exp(-误差²) 在误差为零时最高。
        # 正项奖励前速跟踪、转向跟踪和存活。其余项惩罚倾斜、横向滑动、动作突变、
        # 大幅动作及跌倒。这里算的是每个控制步给每台车的分数，训练日志会按回合累加。
        forward_error = (self.commands[:, 0] - velocity[:, 1]) / 0.25
        yaw_error = (self.commands[:, 1] - angular[:, 2]) / 0.5
        return (
            1.25 * torch.exp(-forward_error.square()) + 0.50 * torch.exp(-yaw_error.square()) + 0.40
            - 2.0 * gravity[:, :2].square().sum(dim=1)
            - 0.5 * velocity[:, 0].square() - 0.10 * self.action_change
            - 0.03 * self.actions.square().mean(dim=1) - 4.0 * self.reset_terminated.float()
        )

    def _get_dones(self):
        data = self.robot.data
        _, _, gravity = self.upright_frame_state()
        # 车身相对初始位置下沉超过 85 mm，或相对竖直方向倾斜超过 28°，都算跌倒。
        # 返回两个标记：第一个表示任务失败，第二个表示达到回合时间上限。
        height_drop = data.default_root_state[:, 2] - data.root_pos_w[:, 2]
        upright = -gravity[:, 2]
        fallen = (upright < math.cos(math.radians(28))) | (height_drop > 0.085)
        if self.checking_contact:
            tilt_deg = torch.rad2deg(upright.clamp(-1.0, 1.0).acos()).max().item()
            force = self.wheel_contacts.data.net_forces_w[:, :, 2]
            print(f'RP26 support: step {self.common_step_counter}, max drop {height_drop.max().item() * 1000:.1f} mm, '
                  f'max tilt {tilt_deg:.2f} deg, '
                  f'loaded wheels per env {(force > 1.0).sum(dim=1).tolist()}',
                  flush=True)
        return fallen, self.episode_length_buf >= self.max_episode_length

    def closure_gap(self):
        data = self.robot.data
        # 世界锚点 = 刚体世界位置 + 用当前刚体朝向旋转后的局部偏移。
        # 对每个闭环量两个锚点的欧氏距离，再取该车六个闭环的最大值，单位是米。
        quats = data.body_link_quat_w[:, self.anchor_ids]
        points = data.body_link_pos_w[:, self.anchor_ids] + quat_apply(
            quats, self.anchor_offsets.expand(quats.shape[0], -1, -1, -1)
        )
        return (points[:, :, 0] - points[:, :, 1]).norm(dim=-1).amax(dim=1)


def validate_env(env):
    """Check both-wheel support in every clone, then perturb one action at a time."""
    # 预检先固定为零指令和零动作，仅验证物理接地、闭环及观测接口。
    env.fixed_command = torch.zeros(2, device=env.device)
    print('RP26 preflight: resetting robot state', flush=True)
    obs, _ = env.reset()
    print(f'RP26 preflight: reset returned observations {tuple(obs["policy"].shape)}', flush=True)
    if obs['policy'].shape != (env.num_envs, env.cfg.observation_space):
        raise RuntimeError(f'Unexpected observation shape: {obs["policy"].shape}')
    if set(env.wheel_contacts.body_names) != {'neg_wheel', 'pos_wheel'}:
        raise RuntimeError(f'Unexpected contact sensor bodies: {env.wheel_contacts.body_names}')
    loaded_ticks = torch.zeros(env.num_envs, device=env.device)
    max_gap = 0.0
    zero = torch.zeros_like(env.actions)
    print('RP26 preflight: stepping with zero action', flush=True)
    env.checking_contact = True
    # 采 12 个控制步（0.24 s）。同一时刻两个轮各有超过 1 N 的向上力，计一次承重。
    # loaded_ticks 为每台车单独计数，max_gap 跨所有被采样时刻和并行车取最大。
    for tick in range(12):
        _, _, fallen, _, _ = env.step(zero)
        if tick == 0:
            print('RP26 preflight: first control step complete, reading wheel forces', flush=True)
        if fallen.any():
            raise RuntimeError(f'RP26 fell during the short contact check at control step {tick + 1}')
        contact = env.wheel_contacts.data.net_forces_w[:, :, 2] > 1.0
        loaded_ticks += contact.all(dim=1)
        if tick == 0:
            print('RP26 preflight: wheel forces read, measuring closure gaps', flush=True)
        max_gap = max(max_gap, env.closure_gap().max().item())
    env.checking_contact = False
    # 关节 q=0 对应 CAD 初始行程。此处报告相对 CAD 位置的移动量，正值表示伸长。
    ids = env.gas_spring_ids
    slide_mm = (env.robot.data.joint_pos[:, ids] * 1000.0).mean(dim=0).tolist()
    effort_n = env.robot.data.applied_torque[:, ids]
    if env.gas_spring_efforts is not None and not torch.allclose(effort_n, env.gas_spring_efforts):
        raise RuntimeError(f'Unexpected gas spring effort after the first 12 steps: {effort_n.tolist()}')
    print(f'RP26 gas spring at {12 * env.step_dt:.2f} s: slide delta '
          f'{slide_mm[0]:+.3f}/{slide_mm[1]:+.3f} mm, '
          f'applied {effort_n[0, 0].item():.1f}/{effort_n[0, 1].item():.1f} N', flush=True)
    # RP26 contact 是日志标签。这里打印承重表现最少的那台车和闭环间隙最大值。
    print(f'RP26 contact: {env.num_envs} envs, min both-wheel load {loaded_ticks.min().item():.0f}/12 ticks, '
          f'max sampled gap {max_gap * 1000:.3f} mm', flush=True)
    if loaded_ticks.min().item() < 2 or max_gap > 0.002:
        raise RuntimeError('Expected at least 2 ticks with both wheels loaded per env and closure gap <= 2 mm')

    # 第二阶段把车抬高 0.12 m，每次只改一个动作通道，观察关节自身响应。
    # 用相同初始状态下的零动作作为基准，减掉自然漂移或闭环随动对测量的影响。
    env.lift = 0.12

    def pulse(action):
        env.reset()
        for _ in range(5):
            _, _, fallen, _, _ = env.step(action)
            if fallen.any():
                raise RuntimeError('RP26 fell during action pulse')
        data = env.robot.data
        return torch.cat((data.joint_pos[:, env.hip_ids], data.joint_vel[:, env.wheel_ids] * env.signs), dim=1)

    print('RP26 preflight: running zero-action pulse baseline', flush=True)
    baseline = pulse(zero)
    for index, name in enumerate(HIPS + WHEELS):
        action = zero.clone()
        action[:, index] = 0.5
        print(f'RP26 preflight: pulsing action {index} ({name})', flush=True)
        # 取所有并行车中的最小正向响应。髋测角度，轮测转速，验收阈值也各用各的单位。
        delta = (pulse(action) - baseline)[:, index].min().item()
        hip = index < 4
        unit = 'deg' if hip else 'rad/s (forward signed)'
        response = math.degrees(delta) if hip else delta
        print(f'RP26 action {index}: {name} | min response {response:+.3f} {unit}', flush=True)
        if response < (0.2 if hip else 0.5):
            raise RuntimeError(f'Unexpected response on action {index}: {name}')
    env.lift = 0.0
    env.fixed_command = None
    env.reset()
    print('PASS: RP26 reset, contact and six actions', flush=True)


# PPO 先采样再更新，8 台并行车各收集 24 步，一轮共收集 192 个环境步。
# Actor 根据 27 个观测选 6 路动作，Critic 估计当前状态未来能获得的累计奖励。
# 神经网络更新在 GPU 上，物理仍在 CPU。用于探索的动作标准差初始为 0.35。
# save_interval 以 PPO 更新轮次计。gamma 折扣未来奖励，clip_param 限制策略目标的比率变化。
def runner_cfg(iterations):
    return RslRlOnPolicyRunnerCfg(
        device='cuda:0', num_steps_per_env=24, max_iterations=iterations,
        empirical_normalization=False, save_interval=20, experiment_name='rp26_flat',
        policy=RslRlPpoActorCriticCfg(init_noise_std=0.35, actor_hidden_dims=[64, 64],
                                    critic_hidden_dims=[64, 64], activation='elu'),
        algorithm=RslRlPpoAlgorithmCfg(value_loss_coef=1.0, use_clipped_value_loss=True, clip_param=0.2,
                                       entropy_coef=0.005, num_learning_epochs=4, num_mini_batches=4,
                                       learning_rate=3e-4, schedule='adaptive', gamma=0.99, lam=0.95,
                                       desired_kl=0.01, max_grad_norm=1.0),
    )


# 回放只做推理，不维护梯度。三个用例分别从同样的参考姿态起步。
@torch.inference_mode()
def replay(env, wrapped, runner, app, gui, *, sample=None):
    policy = runner.get_inference_policy(device=env.device)
    rows = []
    for name, speed, yaw in REPLAY_CASES:
        env.fixed_command = torch.tensor((speed, yaw), device=env.device)
        obs, _ = wrapped.reset()
        sum_squared_error = torch.zeros(2, device=env.device)
        sum_velocity = torch.zeros_like(sum_squared_error)
        elapsed = 0
        fell = False
        max_gap = 0.0
        # 一个用例最多 4 个仿真秒。逐步执行同一策略，外层循环只给它换目标指令。
        for _ in range(round(4.0 / env.step_dt)):
            if not app.is_running():
                return rows
            tick = time.monotonic()
            velocity, angular, _ = env.upright_frame_state()
            # 采样环境 0 当前的车体前速与偏航角速度，记录误差平方和闭环间隙。
            # 每步先采样再推进，所以统计包含起步时刻，截止于终止步执行之前的样本。
            measured = torch.stack((velocity[0, 1], angular[0, 2]))
            sum_velocity += measured
            sum_squared_error += (measured - env.fixed_command).square()
            max_gap = max(max_gap, env.closure_gap()[0].item())
            if sample is not None:
                sample(env, name, elapsed * env.step_dt)
            obs, _, done, _ = wrapped.step(policy(obs))
            elapsed += 1
            # env.step 内部可能已自动把跌倒的车放回起点；读本步的失败标记后及时停测。
            # done 也可能由 4 s 超时触发，正常跑满时 fell 仍为 False。
            if env.reset_terminated[0].item():
                fell = True
                break
            if done[0].item():
                break
            if gui:
                time.sleep(max(0.0, env.step_dt - (time.monotonic() - tick)))
        # RMSE = sqrt(每步误差的平方的平均值)。单位与原速度一致，正负误差不会抵消。
        # 平均实测 = 速度之和 / 样本数。elapsed 是步数，乘 step_dt 得到仿真秒数。
        # max_sampled_gap_mm 是本用例采样到的最大闭环间隙，米乘 1000 转成毫米。
        speed_rmse, yaw_rmse = (sum_squared_error / elapsed).sqrt().tolist()
        mean_speed, mean_yaw = (sum_velocity / elapsed).tolist()
        result = (
            name, f'{speed:.2f}', f'{yaw:.2f}', f'{elapsed * env.step_dt:.2f}', int(fell),
            f'{mean_speed:.3f}', f'{mean_yaw:.3f}', f'{speed_rmse:.3f}', f'{yaw_rmse:.3f}', f'{max_gap * 1000:.3f}',
        )
        print(f'RP26 replay {name}: {result[3]} s, fall={result[4]}, '
              f'speed {mean_speed:+.3f} m/s (RMSE {speed_rmse:.3f}), '
              f'yaw {mean_yaw:+.3f} rad/s (RMSE {yaw_rmse:.3f}), max sampled gap {result[9]} mm', flush=True)
        rows.append(result)
    return rows


def run_batch(args, app, *, configure=None, env_type=FlatEnv, configure_runner=None, initialize_runner=None, runner_type=OnPolicyRunner, independent_replay=False, replay_batch=None, after_training=None):
    # 一次批次有自己的目录，集中保存训练 USD、有效配置、检查点和回放成绩。
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    asset = run_dir / 'rp26_training.usda'
    initial, signs, anchors = make_asset(asset)
    cfg = FlatCfg()
    cfg.asset_path = str(asset)
    cfg.robot.init_state = initial
    cfg.gas_spring_force_n = args.gas_spring_force
    cfg.spring_profile = getattr(args, 'spring_profile', LEGACY)
    cfg.scene.num_envs = 1 if args.checkpoint else args.num_envs
    # 实验入口可配置派生环境。默认入口仍使用上方原始场景和量纲。
    if configure is not None:
        cfg = configure(cfg)
    env = env_type(cfg, signs, anchors)
    try:
        if args.checkpoint is None or getattr(args, 'preflight', False):
            print('RP26 phase: reset, wheel contact and action checks', flush=True)
            validate_env(env)
        print('RP26 phase: preparing the PPO runner', flush=True)
        ppo_cfg = runner_cfg(args.iterations)
        # 派生实验可覆盖 PPO 的学习率或探索方差，实际使用的值仍写入 ppo.yaml。
        if configure_runner is not None:
            configure_runner(ppo_cfg)
        cpu_replay = getattr(args, 'replay_cpu', False)
        if cpu_replay:
            ppo_cfg.device = 'cpu'
        dump_yaml(str(run_dir / 'env.yaml'), cfg)
        dump_yaml(str(run_dir / 'ppo.yaml'), ppo_cfg)
        wrapped = RslRlVecEnvWrapper(env)
        runner = runner_type(wrapped, ppo_cfg.to_dict(), log_dir=str(run_dir), device=ppo_cfg.device)
        # checkpoint 变量是 .pt 文件路径。传了 --checkpoint 就加载已有模型，跳过训练。
        # 未传入时由 RSL-RL 训练并保存；索引从 0 开始，200 轮的最终文件为 model_199.pt。
        checkpoint = args.checkpoint
        if checkpoint is None:
            # 初始化仅用于训练，正式回放始终从磁盘加载 PPO 检查点。
            if initialize_runner is not None:
                initialize_runner(runner, env, wrapped)
            print(f'RP26 phase: {args.iterations} PPO updates across {env.num_envs} environments', flush=True)
            runner.learn(num_learning_iterations=args.iterations, init_at_random_ep_len=False)
            checkpoint = run_dir / f'model_{runner.current_learning_iteration}.pt'
            if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
                raise RuntimeError(f'Expected a nonempty PPO checkpoint: {checkpoint}')
        if independent_replay and args.checkpoint is None:
            # 保存最后一次真实 PPO rollout 的观测，用同一输入比较 PyTorch 和导出的 ONNX。
            torch.save(runner.alg.storage.observations.detach().cpu().flatten(0, 1), run_dir / 'observed_inputs.pt')
            if after_training is not None:
                after_training(env, run_dir)
            print(f'RP26 training checkpoint for separate replay process: {checkpoint}', flush=True)
            return
        # 显式从磁盘重读权重，验证保存的文件确实能用于推理。回放无需优化器状态。
        if cpu_replay:
            # 训练检查点的张量可能记录在 CUDA 上。仅在内存迁移到 CPU，权重与原始文件保持一致。
            if runner.empirical_normalization:
                raise RuntimeError('CPU replay expects the frozen unnormalized RP26 observation contract')
            saved = torch.load(str(checkpoint), map_location='cpu', weights_only=False)
            runner.alg.policy.load_state_dict(saved['model_state_dict'])
        else:
            runner.load(str(checkpoint), load_optimizer=False)
        # Checkpoint: 是终端标签；花括号里的 checkpoint 才是 Python 变量。
        print(f'Checkpoint: {checkpoint}', flush=True)
        print('RP26 phase: stand, forward and turn replay', flush=True)
        if replay_batch is not None:
            replay_batch(env, wrapped, runner, app, run_dir)
            print('PASS: RP26 replay completed all qualified test windows', flush=True)
            return
        rows = replay(env, wrapped, runner, app, args.gui)
        # CSV 一行一个完整用例的汇总。target 为目标，mean 为样本均值，rmse 为跟踪误差。
        # 它没有每一时刻的轨迹，因此只能画汇总对照；训练曲线从 TensorBoard 日志读取。
        metrics = run_dir / 'replay.csv'
        with metrics.open('w', newline='', encoding='utf-8') as file:
            writer = csv.writer(file)
            writer.writerow((
                'case', 'target_m_s', 'target_rad_s', 'elapsed_s', 'fell', 'mean_m_s', 'mean_rad_s',
                'rmse_m_s', 'rmse_rad_s', 'max_sampled_gap_mm',
            ))
            writer.writerows(rows)
        print(f'Replay metrics: {metrics}', flush=True)
        if len(rows) != len(REPLAY_CASES):
            raise RuntimeError('RP26 replay ended before all three cases finished')
    finally:
        env.close()
    # PASS 表示批次完整执行并写出三行数据。运动是否达标由每行的 fell、时长和误差决定。
    print('PASS: RP26 flat PPO pipeline' if args.checkpoint is None else 'PASS: RP26 replay', flush=True)
