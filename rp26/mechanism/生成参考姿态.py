"""Build a static USD inspection stage from the exported CAD joint positions."""

import argparse
import math
import os
from pathlib import Path
import re
import sys
from xml.etree import ElementTree as ET


SIM = Path('/home/jsj/isaacsim-4.5')
# 本文件在 rp26/mechanism/ 下，向上两层取仓库根目录。USD 和 URDF 仍从根目录的 isaac_preview/ 读取。
PROJECT = Path(__file__).resolve().parents[2]
PREVIEW = PROJECT / 'isaac_preview'
ASSET = PREVIEW / 'rp26_full_vehicle' / 'rp26_full_vehicle.usd'
EXPORT = Path('/media/jsj/E0FED58CFED55AFC/Project/RP_26_Final/机械图纸/轮腿导出/整车修订/wheelleg_urdf')


def use_isaac_python():
    python = SIM / 'kit/python/bin/python3'
    if Path(sys.executable) != python:
        libraries, = (SIM / 'extscache').glob('omni.usd.libs-*')
        environment = dict(os.environ)
        environment.update(
            PYTHONPATH=str(libraries),
            LD_LIBRARY_PATH=f'{libraries}/bin:{SIM}/kit:{SIM}/kit/python/lib',
            PXR_PLUGINPATH_NAME=str(libraries / 'bin/usd'),
        )
        os.execve(python, [str(python), '-B', *sys.argv], environment)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Check composition in memory')
    args = parser.parse_args()
    use_isaac_python()
    from pxr import Gf, Usd, UsdGeom

    # Gf transforms row vectors, so the child-local transform comes first.
    def transform(rotation, translation):
        return Gf.Matrix4d(rotation, translation)

    def origin(element):
        r, p, y = (float(v) for v in element.get('rpy', '0 0 0').split())
        xrot = Gf.Rotation(Gf.Vec3d(1, 0, 0), math.degrees(r))
        yrot = Gf.Rotation(Gf.Vec3d(0, 1, 0), math.degrees(p))
        zrot = Gf.Rotation(Gf.Vec3d(0, 0, 1), math.degrees(y))
        xyz = Gf.Vec3d(*(float(v) for v in element.get('xyz', '0 0 0').split()))
        return transform(xrot * yrot * zrot, xyz)

    urdf = ET.parse(PREVIEW / 'rp26_full_vehicle.urdf').getroot()
    joints = urdf.findall('joint')
    links = {link.attrib['name'] for link in urdf.findall('link')}
    yaml = (EXPORT / 'config/initial_joint_positions.yaml').read_text(encoding='utf-8-sig')
    # swDescribe writes one quoted key and one numeric scalar per joint.
    positions = {name: float(value) for name, value in re.findall(
        r"^\s*'([^']+)':\s*([+-]?[\d.]+(?:[eE][+-]?\d+)?)\s*$", yaml, re.M
    )}
    if set(positions) != {j.attrib['name'] for j in joints}:
        raise ValueError('参考关节列表与导入 URDF 不一致')

    def link_poses(reference):
        poses = {'base_link': Gf.Matrix4d(1)}
        pending = joints.copy()
        while pending:
            remaining = []
            for joint in pending:
                parent = joint.find('parent').attrib['link']
                if parent not in poses:
                    remaining.append(joint)
                    continue
                child = joint.find('child').attrib['link']
                kind = joint.attrib['type']
                axis = Gf.Vec3d(*(float(v) for v in joint.find('axis').attrib['xyz'].split())).GetNormalized()
                value = positions[joint.attrib['name']] if reference else 0.0
                if kind in ('revolute', 'continuous'):
                    motion = transform(Gf.Rotation(axis, math.degrees(value)), Gf.Vec3d(0))
                elif kind == 'prismatic':
                    motion = transform(Gf.Rotation(), axis * value)
                else:
                    raise ValueError(f'未知关节类型 {kind}')
                poses[child] = motion * origin(joint.find('origin')) * poses[parent]
            if len(remaining) == len(pending):
                raise ValueError('无法连接全部关节')
            pending = remaining
        return poses

    asset = Usd.Stage.Open(str(ASSET))
    base = asset.GetDefaultPrim()
    time = Usd.TimeCode.Default()
    cache = UsdGeom.XformCache(time)
    zero = link_poses(False)
    if zero.keys() != links or not all(
        base.GetChild(name) and Gf.IsClose(cache.GetLocalToWorldTransform(base.GetChild(name)), pose, 2e-6)
        for name, pose in zero.items()
    ):
        raise ValueError('原始 USD 零位与 URDF 不匹配')

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    robot = UsdGeom.Xform.Define(stage, '/rp26_full_vehicle').GetPrim()
    stage.SetDefaultPrim(robot)
    robot.GetReferences().AddReference(str(ASSET), base.GetPath())
    robot.GetVariantSets().GetVariantSet('Physics').SetVariantSelection('None')
    robot.GetVariantSets().GetVariantSet('Sensor').SetVariantSelection('None')

    def place(prim, pose):
        xform = UsdGeom.Xformable(prim)
        xform.ClearXformOpOrder()
        xform.AddTransformOp(opSuffix='referencePose').Set(pose)

    upright = transform(Gf.Rotation(Gf.Vec3d(1, 0, 0), 90), Gf.Vec3d(0))
    place(robot, upright)
    for name, pose in link_poses(True).items():
        place(robot.GetChild(name), pose)

    cache = UsdGeom.XformCache(time)
    closures = ET.parse(EXPORT / 'urdf/rp26_full_vehicle.loop-closures.xml').getroot().findall('closure')
    errors = []
    for loop in closures:
        left = origin(loop.find('virtual_frame')) * cache.GetLocalToWorldTransform(robot.GetChild(loop.attrib['virtual_link']))
        right = origin(loop.find('target_frame')) * cache.GetLocalToWorldTransform(robot.GetChild(loop.attrib['target_link']))
        if not Gf.IsClose(left, right, 1e-6):
            raise ValueError(f"参考闭合坐标未对齐 {loop.attrib['joint']}")
        errors.append((left.ExtractTranslation() - right.ExtractTranslation()).GetLength())
    visual_count = sum(prim.IsA(UsdGeom.Mesh) for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()))
    if len(errors) != 7 or visual_count != 770:
        raise ValueError(f'数量异常，闭合点对 {len(errors)} 组，网格 {visual_count} 处')

    output = PREVIEW / 'rp26_reference_pose.usda'
    if not args.check:
        if not stage.GetRootLayer().Export(str(output)):
            raise OSError(f'无法写入 {output}')
        print(f'生成完成 {output}')
    print(f'视觉网格 {visual_count} 处，{len(errors)} 对闭合坐标最大位置差 {max(errors):.3g} m')
    for name in ('neg_wheel', 'pos_wheel'):
        center = cache.GetLocalToWorldTransform(robot.GetChild(name)).ExtractTranslation()
        print(f'{name} 轮轴位置 (m) {center}')


if __name__ == '__main__':
    main()
