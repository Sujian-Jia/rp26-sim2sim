"""Build and check the Isaac USD joint frames for both wheel legs at CAD zero."""

import argparse
import math
from pathlib import Path
import runpy
import tempfile
from xml.etree import ElementTree as ET

# 本文件在 rp26/mechanism/ 下，向上两层取仓库根目录。USD 和 URDF 仍从根目录的 isaac_preview/ 读取。
PROJECT = Path(__file__).resolve().parents[2]
PREVIEW = PROJECT / 'isaac_preview'
REFERENCE = PREVIEW / 'rp26_reference_pose.usda'
IMPORTED = PREVIEW / 'rp26_full_vehicle/rp26_full_vehicle.usd'
OUTPUT = PREVIEW / 'rp26_leg_axes.usda'
PUBLISH_TOLERANCE = 2e-6


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Validate in memory without saving a USD')
    args = parser.parse_args()
    runtime = runpy.run_path(str(Path(__file__).with_name('生成参考姿态.py')))
    runtime['use_isaac_python']()
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    def vector(text):
        return Gf.Vec3d(*(float(value) for value in text.split()))

    export = runtime['EXPORT'].parent
    mechanism = ET.parse(export / 'wheelleg_mjcf/rp26_full_vehicle.swmechanism.xml').getroot()
    cad_joints = {
        joint.get('name'): joint for joint in mechanism.find('joints')
        if joint.get('name').startswith(('neg_', 'pos_'))
    }
    urdf = ET.parse(PREVIEW / 'rp26_full_vehicle.urdf').getroot()
    urdf_joints = {
        joint.get('name'): joint for joint in urdf.findall('joint')
        if joint.get('name').startswith(('neg_', 'pos_'))
    }
    mjcf = ET.parse(export / 'wheelleg_mjcf/rp26_full_vehicle.xml').getroot()
    mjcf_joints = {joint.get('name'): joint for joint in mjcf.find('worldbody').iter('joint')}
    closures = {
        closure.get('joint'): closure
        for closure in ET.parse(export / 'wheelleg_urdf/urdf/rp26_full_vehicle.loop-closures.xml').getroot()
        if closure.get('joint') in cad_joints
    }
    if len(cad_joints) != 24 or cad_joints.keys() != urdf_joints.keys() or len(closures) != 6:
        raise ValueError('The CAD, URDF, and closure records disagree on the leg topology')

    reference = Usd.Stage.Open(str(REFERENCE))
    imported = Usd.Stage.Open(str(IMPORTED))
    ref_root = reference.GetDefaultPrim()
    imported_root = imported.GetDefaultPrim()
    ref_prim_path = ref_root.GetPath()
    ref_cache = UsdGeom.XformCache()
    cad_to_world = ref_cache.GetLocalToWorldTransform(ref_root)
    links = {element.get('name') for element in urdf.findall('link')}
    poses = {name: ref_cache.GetLocalToWorldTransform(ref_root.GetChild(name)) for name in links}
    x_axis = Gf.Vec3d(1, 0, 0)

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1)
    robot = UsdGeom.Xform.Define(stage, ref_prim_path).GetPrim()
    robot.GetReferences().AddReference(str(REFERENCE), ref_prim_path)
    stage.SetDefaultPrim(robot)
    scope = UsdGeom.Scope.Define(stage, ref_prim_path.AppendChild('LegJoints')).GetPath()
    body_names = {'base_link'}
    expected = {}
    for name, cad in cad_joints.items():
        spec = urdf_joints[name]
        parent = spec.find('parent').get('link')
        child = spec.find('child').get('link')
        expected_parent = 'base_link' if cad.get('linkA') == 'base' else cad.get('linkA')
        expected_child = closures[name].get('virtual_link') if name in closures else cad.get('linkB')
        if (parent, child) != (expected_parent, expected_child):
            raise ValueError(f'Body pair mismatch for {name}')
        if name in closures and closures[name].get('target_link') != cad.get('linkB'):
            raise ValueError(f'Closure target mismatch for {name}')
        body_names.update((parent, child))

        axis_cad = vector(cad.get('axis')).GetNormalized()
        axis_world = cad_to_world.TransformDir(axis_cad).GetNormalized()
        cad_frame = [float(value) for value in cad.get('jointFrame').split()]
        anchor = cad_to_world.Transform(Gf.Vec3d(cad_frame[3], cad_frame[7], cad_frame[11]))
        frame = Gf.Matrix4d(Gf.Rotation(x_axis, axis_world), anchor)
        path = scope.AppendChild(name)
        is_slide = cad.get('kind') == 'Prismatic'
        if is_slide != (spec.get('type') == 'prismatic'):
            raise ValueError(f'Joint type mismatch for {name}')
        joint_type = UsdPhysics.PrismaticJoint if is_slide else UsdPhysics.RevoluteJoint
        joint = joint_type.Define(stage, path)
        joint.CreateAxisAttr('X')
        joint.CreateBody0Rel().SetTargets([ref_prim_path.AppendChild(parent)])
        joint.CreateBody1Rel().SetTargets([ref_prim_path.AppendChild(child)])
        for index, body in enumerate((parent, child)):
            local = frame * poses[body].GetInverse()
            getattr(joint, f'CreateLocalPos{index}Attr')(Gf.Vec3f(local.ExtractTranslation()))
            getattr(joint, f'CreateLocalRot{index}Attr')(Gf.Quatf(local.ExtractRotationQuat().GetNormalized()))

        peer = mjcf_joints.get(name)
        if peer is not None:
            if (vector(peer.get('axis')).GetNormalized() - axis_cad).GetLength() > PUBLISH_TOLERANCE:
                raise ValueError(f'CAD and MJCF positive directions disagree for {name}')
            if peer.get('range') is not None:
                low, high = map(float, peer.get('range').split())
                if is_slide:
                    reference_stroke = float(peer.get('ref'))
                    low, high = low - reference_stroke, high - reference_stroke
                else:
                    low, high = math.degrees(low), math.degrees(high)
                joint.CreateLowerLimitAttr(low)
                joint.CreateUpperLimitAttr(high)
        elif name not in closures:
            raise ValueError(f'Missing MJCF joint for {name}')
        expected[name] = (parent, child, anchor, axis_world, joint_type)

    if len(body_names) != 25:
        raise ValueError(f'Expected 25 rigid bodies, found {len(body_names)}')
    for body in sorted(body_names):
        prim = robot.GetChild(body)
        UsdPhysics.RigidBodyAPI.Apply(prim)
        src = UsdPhysics.MassAPI(imported_root.GetChild(body))
        dst = UsdPhysics.MassAPI.Apply(prim)
        for getter in ('GetMassAttr', 'GetCenterOfMassAttr', 'GetDiagonalInertiaAttr', 'GetPrincipalAxesAttr'):
            getattr(dst, getter)().Set(getattr(src, getter)().Get())
        if dst.GetMassAttr().Get() <= 0 or min(dst.GetDiagonalInertiaAttr().Get()) <= 0:
            raise ValueError(f'Invalid mass or inertia for {body}')
    UsdPhysics.ArticulationRootAPI.Apply(robot.GetChild('base_link'))

    def validate(candidate):
        root = candidate.GetDefaultPrim()
        cache = UsdGeom.XformCache()
        for name, pose in poses.items():
            if not Gf.IsClose(cache.GetLocalToWorldTransform(root.GetChild(name)), pose, PUBLISH_TOLERANCE):
                raise ValueError(f'CAD reference pose changed for {name}')
        meshes = sum(prim.IsA(UsdGeom.Mesh) for prim in Usd.PrimRange.Stage(candidate, Usd.TraverseInstanceProxies()))
        joint_names = {prim.GetName() for prim in candidate.Traverse() if prim.IsA(UsdPhysics.Joint)}
        if meshes != 770 or joint_names != expected.keys():
            raise ValueError(f'Unexpected composed contents ({meshes} meshes, {len(joint_names)} joints)')
        max_anchor = max_axis = 0.0
        for name, (parent, child, anchor, axis_world, joint_type) in expected.items():
            joint = joint_type(candidate.GetPrimAtPath(scope.AppendChild(name)))
            if joint.GetAxisAttr().Get() != 'X':
                raise ValueError(f'Unexpected axis token for {name}')
            for index, body in enumerate((parent, child)):
                targets = getattr(joint, f'GetBody{index}Rel')().GetTargets()
                if targets != [root.GetChild(body).GetPath()]:
                    raise ValueError(f'Unexpected body target for {name}')
                rotation = getattr(joint, f'GetLocalRot{index}Attr')().Get()
                offset = getattr(joint, f'GetLocalPos{index}Attr')().Get()
                local = Gf.Matrix4d(Gf.Rotation(Gf.Quatd(rotation)), Gf.Vec3d(offset))
                world = local * cache.GetLocalToWorldTransform(root.GetChild(body))
                max_anchor = max(max_anchor, (world.ExtractTranslation() - anchor).GetLength())
                actual_axis = world.TransformDir(x_axis).GetNormalized()
                # A signed comparison also catches an accidentally reversed positive direction.
                max_axis = max(max_axis, (actual_axis - axis_world).GetLength())
            if not joint.GetLowerLimitAttr().Get() <= 0 <= joint.GetUpperLimitAttr().Get():
                raise ValueError(f'CAD zero is outside the joint limits for {name}')
        if max(max_anchor, max_axis) > PUBLISH_TOLERANCE:
            raise ValueError(f'Joint frame mismatch (anchor {max_anchor:.3g} m, axis delta {max_axis:.3g})')
        return meshes, max_anchor, max_axis

    meshes, max_anchor, max_axis = validate(stage)
    if not args.check:
        # Reopen the serialized layer before publishing it beside the original asset.
        with tempfile.TemporaryDirectory(prefix='.leg_axes_', dir=OUTPUT.parent) as scratch:
            candidate = Path(scratch) / OUTPUT.name
            if not stage.GetRootLayer().Export(str(candidate)):
                raise OSError(f'Could not write {candidate}')
            meshes, max_anchor, max_axis = validate(Usd.Stage.Open(str(candidate)))
            candidate.replace(OUTPUT)
        print(f'USD: {OUTPUT}')
    print(f'CAD reference: {len(poses)} link poses, {meshes} meshes')
    print(f'Leg joints: {len(expected)}, signed axes matched: {len(expected)}')
    print(f'Max anchor error: {max_anchor:.3g} m, max axis delta: {max_axis:.3g}')
    print('PASS: leg joint frames')


if __name__ == '__main__':
    main()
