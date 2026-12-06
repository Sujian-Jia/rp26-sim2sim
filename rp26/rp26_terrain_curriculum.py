"""RP26 专用训练地形和小幅动力学扰动，比赛场地继续使用转换后的 STEP。"""
import math

import numpy as np
import torch
import trimesh
from isaaclab import sim
from isaaclab.terrains.utils import create_prim_from_mesh


TERRAIN_NAMES = ('flat', 'smooth_slope', 'rough_slope', 'stair_up_5mm', 'stair_down_10mm', 'discrete')
STRIDE_M = 4.0
ENV_SPACING_M = len(TERRAIN_NAMES) * STRIDE_M


def terrain_height(level, x_m, y_m):
    # 车初始朝 +Y。起点留 0.22 m 平面用于落地，随后分别进入斜坡、台阶或离散块。
    distance = (y_m - 0.22).clamp(0.0, 1.0)
    smooth = math.tan(math.radians(6.0)) * distance
    rough = 0.5 * smooth + 0.002 * torch.sin(75 * x_m) * torch.sin(60 * distance)
    stair_step = torch.floor(distance / 0.16 + 1.0e-6)
    blocks = 0.007 * (torch.floor((distance + 0.06) / 0.14).remainder(2) == 1).float()
    blocks = blocks * (x_m.abs() < 0.35).float()
    values = torch.stack((torch.zeros_like(distance), smooth, rough, 0.005 * stair_step,
                          -0.010 * stair_step, blocks), dim=-1)
    return values.gather(-1, level.unsqueeze(-1)).squeeze(-1)


def spawn_course(env_path):
    # 碰撞网格与高度奖励调用同一个函数。台阶边沿前后用相距 0.2 mm 的采样对保留硬边。
    edges = [0.22 + 0.16 * index for index in range(1, 7)]
    edges += [0.16 + 0.14 * index for index in range(1, 8)]
    y_values = np.unique(np.concatenate((np.linspace(-1.8, 1.8, 145),
                                         [edge + offset for edge in edges for offset in (-1e-4, 1e-4)])))
    ys, xs = np.meshgrid(y_values, np.linspace(-1.8, 1.8, 49), indexing='ij')
    stride = xs.shape[1]
    corners = np.arange(xs.size).reshape(xs.shape)[:-1, :-1].ravel()
    faces = np.concatenate((np.column_stack((corners, corners + 1, corners + stride)),
                           np.column_stack((corners + 1, corners + stride + 1, corners + stride))))
    for level, name in enumerate(TERRAIN_NAMES[1:], 1):
        x, y = (torch.tensor(axis.copy(), dtype=torch.float32) for axis in (xs, ys))
        z = terrain_height(torch.full_like(x, level, dtype=torch.long), x, y)
        mesh = trimesh.Trimesh(vertices=np.column_stack((xs.ravel(), ys.ravel(), z.numpy().ravel())),
                               faces=faces, process=False)
        create_prim_from_mesh(f'{env_path}/terrain_{name}', mesh, translation=(level * STRIDE_M, 0.0, 0.0),
                              physics_material=sim.RigidBodyMaterialCfg(static_friction=0.8, dynamic_friction=0.7))


def randomized_dynamics(env):
    # 大小为每台车一组的种子表。摩擦单位为无量纲，质量与惯量按同一无量纲倍率调整。
    # 避免更动 CAD。只写 PhysX 运行时缓冲，独立验收中的名义物理照常可用。
    generator = torch.Generator(device='cpu').manual_seed(int(env.cfg.seed) + 1000)
    n = env.num_envs
    ids = torch.arange(n, dtype=torch.int32)
    data, view = env.robot.data, env.robot.root_physx_view
    scale = 1.0 + (2 * torch.rand(n, generator=generator) - 1) * env.cfg.mass_variation
    view.set_masses(data.default_mass.cpu() * scale[:, None], ids)
    view.set_inertias(data.default_inertia.cpu() * scale[:, None, None], ids)
    mu = env.cfg.tire_friction_range[0] + torch.rand(n, generator=generator) * (
        env.cfg.tire_friction_range[1] - env.cfg.tire_friction_range[0])
    material = view.get_material_properties()
    material[..., 0] = mu[:, None]
    material[..., 1] = 0.875 * mu[:, None]
    view.set_material_properties(material, ids)
    delay = torch.randint(0, env.cfg.action_delay_max_ticks + 1, (n,), generator=generator)
    print(f'RP26 domain randomization: mass scale {scale.tolist()}, friction {mu.tolist()}, '
          f'delay in 20 ms ticks {delay.tolist()}', flush=True)
    return delay.to(env.device), generator
