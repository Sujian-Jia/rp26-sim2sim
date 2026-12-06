"""Test the negative-X spring loop in the corrected vehicle USD using Isaac Sim 4.5."""

import math
from pathlib import Path

from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdUtils

# 输入是仓库根目录的本机 USD，使用前一批校过的关节轴。
ASSET = Path(__file__).resolve().parents[2] / 'isaac_preview/rp26_leg_axes.usda'
ROD_PIVOT = 'neg_spring_rod_pivot_joint'
KNEE = 'neg_knee_joint'
SLIDE = 'neg_spring_slide_joint'
X = Gf.Vec3d(1, 0, 0)
STEPS = 500
DT = 0.002
TARGET_KNEE_DEG = 5.0
TARGET_STROKE_MM = 15.954


def local_frame(joint, index):
    pos = getattr(joint, f'GetLocalPos{index}Attr')().Get()
    rot = getattr(joint, f'GetLocalRot{index}Attr')().Get()
    return Gf.Matrix4d(Gf.Rotation(Gf.Quatd(rot).GetNormalized()), Gf.Vec3d(pos))


def set_local_frame(joint, index, frame):
    getattr(joint, f'CreateLocalPos{index}Attr')(Gf.Vec3f(frame.ExtractTranslation()))
    getattr(joint, f'CreateLocalRot{index}Attr')(Gf.Quatf(frame.ExtractRotationQuat().GetNormalized()))


def build_stage():
    if not ASSET.is_file():
        raise FileNotFoundError(f'Generate the corrected leg USD first: {ASSET}')
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1)
    robot = UsdGeom.Xform.Define(stage, '/rp26_full_vehicle').GetPrim()
    stage.SetDefaultPrim(robot)
    robot.GetReferences().AddReference(str(ASSET), robot.GetPath())
    joints = {
        prim.GetName(): UsdPhysics.Joint(prim)
        for prim in robot.GetChild('LegJoints').GetChildren()
    }
    if len(joints) != 24:
        raise ValueError(f'Expected 24 leg joints, found {len(joints)}')

    scene = UsdPhysics.Scene.Define(stage, '/PhysicsScene')
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    scene.CreateGravityMagnitudeAttr(0.0)
    cache = UsdGeom.XformCache()
    base = robot.GetChild('base_link')
    base.RemoveAPI(UsdPhysics.ArticulationRootAPI)
    fixed = UsdPhysics.FixedJoint.Define(stage, robot.GetPath().AppendChild('FixedBase'))
    fixed.CreateBody1Rel().SetTargets([base.GetPath()])
    set_local_frame(fixed, 0, cache.GetLocalToWorldTransform(base))
    set_local_frame(fixed, 1, Gf.Matrix4d(1))
    UsdPhysics.ArticulationRootAPI.Apply(fixed.GetPrim())
    for name in ('neg_hip_primary_joint', 'neg_hip_secondary_joint'):
        joints[name].GetPrim().SetTypeName('PhysicsFixedJoint')

    pivot = joints[ROD_PIVOT]
    shank = robot.GetChild('neg_shank')
    dummy_path = pivot.GetBody1Rel().GetTargets()[0]
    if dummy_path != robot.GetPath().AppendChild(ROD_PIVOT + '_closure'):
        raise ValueError('Unexpected original rod-pivot endpoint')
    # Preserve the common hinge frame when changing its second body.
    hinge_world = local_frame(pivot, 1) * cache.GetLocalToWorldTransform(stage.GetPrimAtPath(dummy_path))
    pivot.GetBody1Rel().SetTargets([shank.GetPath()])
    set_local_frame(pivot, 1, hinge_world * cache.GetLocalToWorldTransform(shank).GetInverse())
    pivot.CreateExcludeFromArticulationAttr(True)

    for name, joint in joints.items():
        endpoint = robot.GetChild(name + '_closure')
        if endpoint:
            endpoint.SetActive(False)
            if name != ROD_PIVOT:
                joint.GetPrim().SetActive(False)

    drive = UsdPhysics.DriveAPI.Apply(joints[KNEE].GetPrim(), 'angular')
    drive.CreateTypeAttr('force')
    drive.CreateStiffnessAttr(20.0)
    drive.CreateDampingAttr(2.0)
    drive.CreateMaxForceAttr(25.0)
    drive.CreateTargetPositionAttr(TARGET_KNEE_DEG)

    gauges = {}
    for name in (KNEE, SLIDE, ROD_PIVOT):
        joint = joints[name]
        paths = [joint.GetBody0Rel().GetTargets()[0], joint.GetBody1Rel().GetTargets()[0]]
        gauges[name] = [(path, local_frame(joint, i)) for i, path in enumerate(paths)]
    poses = {
        path: cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path))
        for frames in gauges.values() for path, _ in frames
    }
    a, b = (frame * poses[path] for path, frame in gauges[ROD_PIVOT])
    if not Gf.IsClose(a, b, 2e-6):
        raise ValueError('Rod and shank hinge frames do not match at CAD zero')
    reference_stroke = -UsdPhysics.PrismaticJoint(joints[SLIDE].GetPrim()).GetLowerLimitAttr().Get()
    return stage, scene, fixed, gauges, poses, reference_stroke


def measure(poses, gauges, reference_stroke):
    def world_frames(name):
        return (frame * poses[path] for path, frame in gauges[name])

    a, b = world_frames(KNEE)
    rotation = (b * a.GetInverse()).ExtractRotationQuat().GetNormalized()
    knee_deg = math.degrees(2 * math.atan2(rotation.GetImaginary()[0], rotation.GetReal()))
    knee_deg = (knee_deg + 180) % 360 - 180
    a, b = world_frames(SLIDE)
    stroke = reference_stroke + Gf.Dot(b.ExtractTranslation() - a.ExtractTranslation(), a.TransformDir(X))
    a, b = world_frames(ROD_PIVOT)
    gap = (b.ExtractTranslation() - a.ExtractTranslation()).GetLength()
    return knee_deg, stroke * 1000, gap * 1000


def run():
    import omni.physx
    import omni.timeline
    from pxr import PhysxSchema

    if not omni.timeline.get_timeline_interface().is_stopped():
        raise RuntimeError('Stop the Isaac Sim timeline, then run the test again')
    physics = omni.physx.get_physx_interface()
    simulation = omni.physx.get_physx_simulation_interface()
    if physics.is_running() or simulation.get_attached_stage() != 0:
        raise RuntimeError('PhysX is already running a scene. Stop it before starting the test')

    stage, scene, fixed, gauges, poses, reference_stroke = build_stage()
    config = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
    config.CreateEnableGPUDynamicsAttr(False)
    config.CreateBroadphaseTypeAttr('MBP')
    solver = PhysxSchema.PhysxArticulationAPI.Apply(fixed.GetPrim())
    solver.CreateSolverPositionIterationCountAttr(32)
    solver.CreateSolverVelocityIterationCountAttr(8)

    cache = UsdUtils.StageCache.Get()
    stage_id = cache.Insert(stage)
    max_gap_mm = 0.0
    try:
        if not simulation.attach_stage(stage_id.ToLongInt()):
            raise RuntimeError('PhysX could not load the vehicle spring test')
        for step in range(STEPS):
            simulation.simulate(DT, step * DT)
            simulation.fetch_results()
            for path in poses:
                state = physics.get_rigidbody_transformation(str(path))
                if not state['ret_val']:
                    raise RuntimeError(f'PhysX could not read {path}')
                x, y, z, w = state['rotation']
                poses[path] = Gf.Matrix4d(Gf.Rotation(Gf.Quatd(w, x, y, z)), Gf.Vec3d(*state['position']))
            knee_deg, stroke_mm, gap_mm = measure(poses, gauges, reference_stroke)
            if not all(math.isfinite(value) for value in (knee_deg, stroke_mm, gap_mm)):
                raise RuntimeError(f'Non-finite measurement at step {step + 1}')
            max_gap_mm = max(max_gap_mm, gap_mm)
    finally:
        if simulation.get_attached_stage() == stage_id.ToLongInt():
            simulation.detach_stage()
        cache.Erase(stage_id)

    print(f'Vehicle spring loop test ({STEPS} steps)')
    print(f'Knee angle: {knee_deg:.3f} deg (target {TARGET_KNEE_DEG:.1f})')
    print(f'Spring stroke: {reference_stroke * 1000:.3f} -> {stroke_mm:.3f} mm')
    print(f'Max rod-to-shank hinge gap: {max_gap_mm:.4f} mm')
    if (abs(knee_deg - TARGET_KNEE_DEG) <= 0.5
            and abs(stroke_mm - TARGET_STROKE_MM) <= 0.6
            and max_gap_mm <= 0.5):
        print('PASS: vehicle spring loop')
    else:
        print('FAIL: vehicle spring loop')


if __name__ == '__main__':
    run()
