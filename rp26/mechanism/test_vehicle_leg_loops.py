"""Check both wheel legs in Isaac Sim 4.5, then save the closed-loop USD."""

import cmath
import math
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory

from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdUtils

# 同目录的机构脚本提供上一层验收用的模型和闭环定义。
frames = runpy.run_path(str(Path(__file__).with_name('test_vehicle_spring_loop.py')))
local_frame = frames['local_frame']
set_local_frame = frames['set_local_frame']
SOURCE = frames['ASSET']
OUTPUT = SOURCE.with_name('rp26_leg_loops.usda')
ROOT = '/rp26_full_vehicle'
X = Gf.Vec3d(1, 0, 0)
SIDES = ('neg', 'pos')
INPUTS = ('hip_primary', 'hip_secondary')
CLOSURES = {'thigh_coupler': 'coupler', 'parallel_shank': 'shank', 'spring_rod_pivot': 'shank'}
STEPS = 500
DT = 0.002
ANGLE_TOL_DEG = 0.5
STROKE_TOL_MM = 0.6
GAP_TOL_MM = 0.5


def reference_stage(asset):
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    robot = UsdGeom.Xform.Define(stage, ROOT).GetPrim()
    robot.GetReferences().AddReference(str(asset), robot.GetPath())
    stage.SetDefaultPrim(robot)
    return stage, robot


def leg_joints(robot):
    joints = {prim.GetName(): UsdPhysics.Joint(prim) for prim in robot.GetChild('LegJoints').GetChildren()}
    if len(joints) != 24:
        raise ValueError(f'Expected 24 leg joints, found {len(joints)}')
    return joints


def joint_name(side, name):
    return f'{side}_{name}_joint'


def closed_model():
    stage, robot = reference_stage(SOURCE)
    joints = leg_joints(robot)
    cache = UsdGeom.XformCache()
    for side in SIDES:
        for name, target in CLOSURES.items():
            full_name = joint_name(side, name)
            joint = joints[full_name]
            dummy = robot.GetChild(full_name + '_closure')
            body = robot.GetChild(f'{side}_{target}')
            if not body.HasAPI(UsdPhysics.RigidBodyAPI) or joint.GetBody1Rel().GetTargets() != [dummy.GetPath()]:
                raise ValueError(f'Unexpected closure endpoint: {full_name}')
            hinge = local_frame(joint, 1) * cache.GetLocalToWorldTransform(dummy)
            joint.GetBody1Rel().SetTargets([body.GetPath()])
            set_local_frame(joint, 1, hinge * cache.GetLocalToWorldTransform(body).GetInverse())
            joint.CreateExcludeFromArticulationAttr(True)
            dummy.SetActive(False)
    return stage


def world_frames(poses, pair):
    return tuple(frame * poses[path] for path, frame in pair)


def collect_frames(stage, joints):
    cache = UsdGeom.XformCache()
    pairs, poses = {}, {}
    for name, joint in joints.items():
        paths = [joint.GetBody0Rel().GetTargets()[0], joint.GetBody1Rel().GetTargets()[0]]
        for path in paths:
            prim = stage.GetPrimAtPath(path)
            if not prim or not prim.IsActive() or not prim.HasAPI(UsdPhysics.RigidBodyAPI):
                raise ValueError(f'Missing rigid body for {name}: {path}')
            poses[path] = cache.GetLocalToWorldTransform(prim)
        pairs[name] = [(path, local_frame(joint, i)) for i, path in enumerate(paths)]
        a, b = world_frames(poses, pairs[name])
        if not Gf.IsClose(a, b, 2e-6):
            raise ValueError(f'Hinge frames disagree at CAD zero: {name}')
    return pairs, poses


def circle_intersection(a, radius_a, b, radius_b, reference):
    """Select the intersection on the CAD branch for a small movement."""
    distance = abs(b - a)
    if not abs(radius_a - radius_b) < distance < radius_a + radius_b:
        raise ValueError('The commanded move has no regular planar linkage solution')
    along = (radius_a**2 - radius_b**2 + distance**2) / (2 * distance)
    offset = math.sqrt(max(0.0, radius_a**2 - along**2))
    direction = (b - a) / distance
    return min((a + direction * complex(along, sign * offset) for sign in (-1, 1)),
               key=lambda point: abs(point - reference))


def expected_motion(side, initial, stroke_zero, primary_deg, secondary_deg):
    """Solve the hip and knee four-bars in the YZ plane and predict rod travel."""
    def frame(name):
        return initial[joint_name(side, name)]

    def point(name):
        _, y, z = frame(name).ExtractTranslation()
        return complex(y, z)

    def axis_sign(name):
        direction = frame(name).TransformDir(X)
        if abs(abs(direction[0]) - 1.0) > 1e-6:
            raise ValueError(f'Nonplanar hinge {side}/{name}')
        return 1 if direction[0] > 0 else -1

    # Angles in the projected plane are positive about world +X.
    hip_rotation = cmath.rect(1, math.radians(primary_deg * axis_sign('hip_primary')))
    thigh_rotation = hip_rotation * cmath.rect(1, math.radians(secondary_deg * axis_sign('hip_secondary')))
    base, hip = point('hip_primary'), point('hip_secondary')
    coupler_thigh, coupler_virtual = point('thigh_coupler'), point('virtual_coupler')
    virtual_pivot = point('virtual_pivot')

    def move_thigh(p):
        return base + (hip - base) * hip_rotation + (p - hip) * thigh_rotation

    moved_a = move_thigh(coupler_thigh)
    moved_pivot = base + (virtual_pivot - base) * hip_rotation
    moved_b = circle_intersection(moved_pivot, abs(coupler_virtual - virtual_pivot),
                                  moved_a, abs(coupler_thigh - coupler_virtual), coupler_virtual)
    rocker_rotation = (moved_b - moved_pivot) / (coupler_virtual - virtual_pivot)
    coupler_rotation = (moved_a - moved_b) / (coupler_thigh - coupler_virtual)
    rocker_deg = math.degrees(cmath.phase(rocker_rotation / hip_rotation)) * axis_sign('virtual_pivot')

    knee = point('knee')
    lower_a, lower_b = point('coupler_parallel'), point('parallel_shank')
    moved_knee = move_thigh(knee)
    moved_lower_a = moved_b + (lower_a - coupler_virtual) * coupler_rotation
    moved_lower_b = circle_intersection(moved_knee, abs(lower_b - knee),
                                        moved_lower_a, abs(lower_b - lower_a), lower_b)
    shank_rotation = (moved_lower_b - moved_knee) / (lower_b - knee)
    knee_deg = math.degrees(cmath.phase(shank_rotation / thigh_rotation)) * axis_sign('knee')

    cylinder, rod = point('spring_cylinder_pivot'), point('spring_rod_pivot')
    slide_dir = frame('spring_slide').TransformDir(X)
    rod_dir = (rod - cylinder) / abs(rod - cylinder)
    alignment = complex(slide_dir[1], slide_dir[2]) / rod_dir
    if abs(slide_dir[0]) > 1e-6 or abs(alignment.imag) > 1e-6:
        raise ValueError(f'Nonplanar spring slide {side}')
    moved_rod = moved_knee + (rod - knee) * shank_rotation
    stroke = stroke_zero + math.copysign(1, alignment.real) * (
        abs(moved_rod - move_thigh(cylinder)) - abs(rod - cylinder))
    return rocker_deg, knee_deg, stroke * 1000.0


def signed_angle(a, b):
    rotation = (b * a.GetInverse()).ExtractRotationQuat().GetNormalized()
    angle = math.degrees(2 * math.atan2(rotation.GetImaginary()[0], rotation.GetReal()))
    return (angle + 180.0) % 360.0 - 180.0


def test_scene(model, primary_deg, secondary_deg):
    stage, robot = reference_stage(model.GetRootLayer().identifier)
    scene = UsdPhysics.Scene.Define(stage, '/PhysicsScene')
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    scene.CreateGravityMagnitudeAttr(0.0)
    cache = UsdGeom.XformCache()
    base = robot.GetChild('base_link')
    base.RemoveAPI(UsdPhysics.ArticulationRootAPI)
    mount = UsdPhysics.FixedJoint.Define(stage, robot.GetPath().AppendChild('FixedBase'))
    mount.CreateBody1Rel().SetTargets([base.GetPath()])
    set_local_frame(mount, 0, cache.GetLocalToWorldTransform(base))
    set_local_frame(mount, 1, Gf.Matrix4d(1))
    UsdPhysics.ArticulationRootAPI.Apply(mount.GetPrim())
    joints = leg_joints(robot)
    for side in SIDES:
        for name, target in zip(INPUTS, (primary_deg, secondary_deg)):
            drive = UsdPhysics.DriveAPI.Apply(joints[joint_name(side, name)].GetPrim(), 'angular')
            drive.CreateTypeAttr('force')
            drive.CreateStiffnessAttr(30.0)
            drive.CreateDampingAttr(2.0)
            drive.CreateMaxForceAttr(25.0)
            drive.CreateTargetPositionAttr(target)
    return stage, scene, mount, joints


def geometry(stage, joints, primary_deg, secondary_deg):
    pairs, poses = collect_frames(stage, joints)
    initial = {name: world_frames(poses, pair)[0] for name, pair in pairs.items()}
    strokes = {side: -UsdPhysics.PrismaticJoint(joints[joint_name(side, 'spring_slide')].GetPrim())
               .GetLowerLimitAttr().Get() for side in SIDES}
    predicted = {side: expected_motion(side, initial, strokes[side], primary_deg, secondary_deg) for side in SIDES}
    return pairs, poses, strokes, predicted


def simulate_case(model, primary_deg, secondary_deg):
    import omni.physx
    from pxr import PhysxSchema

    stage, scene, mount, joints = test_scene(model, primary_deg, secondary_deg)
    pairs, poses, zero_strokes, predictions = geometry(stage, joints, primary_deg, secondary_deg)
    settings = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
    settings.CreateEnableGPUDynamicsAttr(False)
    settings.CreateBroadphaseTypeAttr('MBP')
    solver = PhysxSchema.PhysxArticulationAPI.Apply(mount.GetPrim())
    solver.CreateSolverPositionIterationCountAttr(64)
    solver.CreateSolverVelocityIterationCountAttr(4)
    simulation = omni.physx.get_physx_simulation_interface()
    physics = omni.physx.get_physx_interface()
    cache = UsdUtils.StageCache.Get()
    stage_id = cache.Insert(stage)
    max_gaps = {joint_name(side, name): 0.0 for side in SIDES for name in CLOSURES}
    try:
        if not simulation.attach_stage(stage_id.ToLongInt()):
            raise RuntimeError('PhysX could not attach the leg test')
        for step in range(STEPS):
            simulation.simulate(DT, step * DT)
            simulation.fetch_results()
            for path in poses:
                state = physics.get_rigidbody_transformation(str(path))
                if not state['ret_val']:
                    raise RuntimeError(f'PhysX could not read {path}')
                position, rotation = state['position'], state['rotation']
                if not all(math.isfinite(v) for v in (*position, *rotation)):
                    raise RuntimeError(f'Non-finite state at step {step + 1}: {path}')
                x, y, z, w = rotation
                poses[path] = Gf.Matrix4d(Gf.Rotation(Gf.Quatd(w, x, y, z)), Gf.Vec3d(*position))
            for name in max_gaps:
                a, b = world_frames(poses, pairs[name])
                gap = (a.ExtractTranslation() - b.ExtractTranslation()).GetLength() * 1000
                max_gaps[name] = max(max_gaps[name], gap)
    finally:
        if simulation.get_attached_stage() == stage_id.ToLongInt():
            simulation.detach_stage()
        cache.Erase(stage_id)

    print(f'Target angles: primary {primary_deg:+.1f} deg, secondary {secondary_deg:+.1f} deg')
    passed = True
    for side in SIDES:
        names = (*INPUTS, 'virtual_pivot', 'knee')
        angles = [signed_angle(*world_frames(poses, pairs[joint_name(side, name)])) for name in names]
        a, b = world_frames(poses, pairs[joint_name(side, 'spring_slide')])
        stroke = 1000 * (zero_strokes[side] + Gf.Dot(b.ExtractTranslation() - a.ExtractTranslation(), a.TransformDir(X)))
        gaps = [max_gaps[joint_name(side, name)] for name in CLOSURES]
        rocker_ref, knee_ref, stroke_ref = predictions[side]
        expected = (primary_deg, secondary_deg, rocker_ref, knee_ref)
        case_passed = (all(abs(actual - target) <= ANGLE_TOL_DEG for actual, target in zip(angles, expected))
                       and abs(stroke - stroke_ref) <= STROKE_TOL_MM and max(gaps) <= GAP_TOL_MM)
        primary, secondary, rocker, knee = angles
        print(f'  {side}: hip {primary:+.3f}/{secondary:+.3f} deg, '
              f'virtual shank {rocker:+.3f} (ref {rocker_ref:+.3f}) deg, '
              f'knee {knee:+.3f} (ref {knee_ref:+.3f}) deg, '
              f'stroke {stroke:.3f} (ref {stroke_ref:.3f}) mm, '
              f'hip/knee/spring gap {gaps[0]:.4f}/{gaps[1]:.4f}/{gaps[2]:.4f} mm, '
              f'{"PASS" if case_passed else "FAIL"}')
        passed &= case_passed
    return passed


CASES = ((2.0, 0.0), (-2.0, 0.0), (0.0, 2.0), (0.0, -2.0))


def run():
    import omni.physx
    import omni.timeline

    if (not omni.timeline.get_timeline_interface().is_stopped()
            or omni.physx.get_physx_interface().is_running()
            or omni.physx.get_physx_simulation_interface().get_attached_stage() != 0):
        raise RuntimeError('Stop the Isaac Sim timeline, then run the test again')
    model = closed_model()
    print(f'Wheel-leg loop test ({len(CASES)} cases, {STEPS} steps each)', flush=True)
    results = [simulate_case(model, *targets) for targets in CASES]
    if all(results):
        with TemporaryDirectory(dir=OUTPUT.parent) as directory:
            candidate = Path(directory) / OUTPUT.name
            if not model.GetRootLayer().Export(str(candidate)):
                raise RuntimeError(f'Could not export {OUTPUT}')
            candidate.replace(OUTPUT)
        print(f'USD: {OUTPUT}')
        print('PASS: six wheel-leg loops')
    else:
        print('FAIL: wheel-leg loop test')


if __name__ == '__main__':
    run()
