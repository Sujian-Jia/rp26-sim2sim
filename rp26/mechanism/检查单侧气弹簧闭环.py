"""Run from the Isaac Sim 4.5 Script Editor with the timeline stopped."""

from pathlib import Path
import math
from xml.etree import ElementTree as ET

from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdUtils


# 本文件在 rp26/mechanism/ 下，向上两层取仓库根目录。USD 和 URDF 仍从根目录的 isaac_preview/ 读取。
PROJECT = Path(__file__).resolve().parents[2]
PREVIEW = PROJECT / 'isaac_preview'
EXPORT = Path('/media/jsj/E0FED58CFED55AFC/Project/RP_26_Final/机械图纸/轮腿导出/整车修订')
CLOSURE = 'neg_spring_rod_pivot_joint'
SLIDE = 'neg_spring_slide_joint'
KNEE = 'neg_knee_joint'
LINKS = ('neg_thigh', 'neg_shank', 'neg_spring_cylinder', 'neg_spring_rod')
TARGET_DEG = 5.0


def vector(text):
    return Gf.Vec3d(*(float(value) for value in text.split()))


def origin(element):
    roll, pitch, yaw = vector(element.get('rpy', '0 0 0'))
    rotate = Gf.Rotation(Gf.Vec3d(1, 0, 0), math.degrees(roll))
    rotate *= Gf.Rotation(Gf.Vec3d(0, 1, 0), math.degrees(pitch))
    rotate *= Gf.Rotation(Gf.Vec3d(0, 0, 1), math.degrees(yaw))
    return Gf.Matrix4d(rotate, vector(element.get('xyz', '0 0 0')))


def build_stage():
    reference = Usd.Stage.Open(str(PREVIEW / 'rp26_reference_pose.usda'))
    imported = Usd.Stage.Open(str(PREVIEW / 'rp26_full_vehicle/rp26_full_vehicle.usd'))
    cache = UsdGeom.XformCache()
    poses = {name: cache.GetLocalToWorldTransform(reference.GetDefaultPrim().GetChild(name)) for name in LINKS}
    joints = {joint.get('name'): joint for joint in ET.parse(PREVIEW / 'rp26_full_vehicle.urdf').getroot().findall('joint')}
    closure = ET.parse(EXPORT / 'wheelleg_urdf/urdf/rp26_full_vehicle.loop-closures.xml').getroot().find(f"closure[@joint='{CLOSURE}']")
    cad = ET.parse(EXPORT / 'wheelleg_mjcf/rp26_full_vehicle.swmechanism.xml').getroot()
    cad_joints = {joint.get('name'): joint for joint in cad.find('joints')}
    cad_to_stage = cache.GetLocalToWorldTransform(reference.GetDefaultPrim())
    target = closure.get('target_link')
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1)
    root = UsdGeom.Xform.Define(stage, '/SpringTest').GetPrim()
    stage.SetDefaultPrim(root)
    scene = UsdPhysics.Scene.Define(stage, '/SpringTest/PhysicsScene')
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    scene.CreateGravityMagnitudeAttr(0.0)

    bodies = {}
    for name in LINKS:
        body = UsdGeom.Xform.Define(stage, root.GetPath().AppendChild(name))
        bodies[name] = body.GetPath()
        body.AddTransformOp().Set(poses[name])
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        source_mass = UsdPhysics.MassAPI(imported.GetDefaultPrim().GetChild(name))
        mass = UsdPhysics.MassAPI.Apply(body.GetPrim())
        for getter in ('GetMassAttr', 'GetCenterOfMassAttr', 'GetDiagonalInertiaAttr', 'GetPrincipalAxesAttr'):
            getattr(mass, getter)().Set(getattr(source_mass, getter)().Get())
        if mass.GetMassAttr().Get() <= 0 or min(mass.GetDiagonalInertiaAttr().Get()) <= 0:
            raise ValueError(f'无效的质量或惯量 {name}')

    def set_frames(joint, parent, child, world):
        joint.CreateBody1Rel().SetTargets([bodies[child]])
        if parent is not None:
            joint.CreateBody0Rel().SetTargets([bodies[parent]])
        frames = {}
        for index, name in enumerate((parent, child)):
            local = world if name is None else world * poses[name].GetInverse()
            getattr(joint, f'CreateLocalPos{index}Attr')(Gf.Vec3f(local.ExtractTranslation()))
            getattr(joint, f'CreateLocalRot{index}Attr')(Gf.Quatf(local.ExtractRotationQuat().GetNormalized()))
            if name is not None:
                frames[name] = local
        return frames

    fixed = UsdPhysics.FixedJoint.Define(stage, '/SpringTest/FixedThigh')
    set_frames(fixed, None, LINKS[0], poses[LINKS[0]])
    UsdPhysics.ArticulationRootAPI.Apply(fixed.GetPrim())
    gauges = {}
    reference_stroke = None
    for name in (KNEE, 'neg_spring_cylinder_pivot_joint', SLIDE, CLOSURE):
        spec = joints[name]
        parent = spec.find('parent').get('link')
        child = target if name == CLOSURE else spec.find('child').get('link')
        # Use the CAD reference axes. Two URDF hinge axes disagree by 90 degrees.
        axis = cad_to_stage.TransformDir(vector(cad_joints[name].get('axis'))).GetNormalized()
        cad_frame = [float(value) for value in cad_joints[name].get('jointFrame').split()]
        cad_anchor = cad_to_stage.Transform(Gf.Vec3d(*(cad_frame[index] for index in (3, 7, 11))))
        center = (origin(spec.find('origin')) * poses[parent]).ExtractTranslation()
        if name != SLIDE and (center - cad_anchor).GetLength() > 1e-6:
            raise ValueError(f'关节中心与 CAD 不一致 {name}')
        world = Gf.Matrix4d(Gf.Rotation(Gf.Vec3d(1, 0, 0), axis), center)
        joint_path = root.GetPath().AppendChild(name)
        if name == SLIDE:
            travel = poses[child].ExtractTranslation() - world.ExtractTranslation()
            world_axis = world.TransformDir(Gf.Vec3d(1, 0, 0))
            reference_stroke = Gf.Dot(travel, world_axis)
            if abs(reference_stroke - 0.01188) > 1e-6 or (travel - reference_stroke * world_axis).GetLength() > 1e-6:
                raise ValueError('气弹簧参考滑动位置与 CAD 导出不一致')
            if (cad_anchor - poses[child].ExtractTranslation()).GetLength() > 1e-6:
                raise ValueError('气弹簧参考滑动中心与 CAD 不一致')
            world.SetTranslateOnly(cad_anchor)
            joint = UsdPhysics.PrismaticJoint.Define(stage, joint_path)
            limit = spec.find('limit')
            joint.CreateLowerLimitAttr(float(limit.get('lower')) - reference_stroke)
            joint.CreateUpperLimitAttr(float(limit.get('upper')) - reference_stroke)
        else:
            joint = UsdPhysics.RevoluteJoint.Define(stage, joint_path)
        joint.CreateAxisAttr('X')
        gauges[name] = set_frames(joint, parent, child, world)
        if name == CLOSURE:
            target_world = origin(closure.find('target_frame')) * poses[target]
            if (world.ExtractTranslation() - target_world.ExtractTranslation()).GetLength() > 1e-6:
                raise ValueError('杆端和小腿的闭合点在参考姿态未对齐')
            joint.CreateExcludeFromArticulationAttr(True)
        if name == KNEE:
            drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), 'angular')
            drive.CreateTypeAttr('force')
            drive.CreateStiffnessAttr(20.0)
            drive.CreateDampingAttr(2.0)
            drive.CreateMaxForceAttr(25.0)
            drive.CreateTargetPositionAttr(TARGET_DEG)
    return stage, bodies, gauges, reference_stroke


def measure(poses, gauges, reference_stroke):
    knee0, knee1 = (frame * poses[name] for name, frame in gauges[KNEE].items())
    knee = (knee1 * knee0.GetInverse()).ExtractRotationQuat().GetNormalized()
    angle = math.degrees(2 * math.atan2(knee.GetImaginary()[0], knee.GetReal()))
    angle = (angle + 180) % 360 - 180
    slide0, slide1 = (frame * poses[name] for name, frame in gauges[SLIDE].items())
    stroke = reference_stroke + Gf.Dot(slide1.ExtractTranslation() - slide0.ExtractTranslation(), slide0.TransformDir(Gf.Vec3d(1, 0, 0)))
    end0, end1 = (frame * poses[name] for name, frame in gauges[CLOSURE].items())
    gap = (end0.ExtractTranslation() - end1.ExtractTranslation()).GetLength()
    return angle, stroke, gap


def run():
    import omni.physx
    import omni.timeline
    from pxr import PhysxSchema

    if not omni.timeline.get_timeline_interface().is_stopped():
        raise RuntimeError('先按左侧 Stop 停止当前场景，再运行脚本')
    physics = omni.physx.get_physx_interface()
    simulation = omni.physx.get_physx_simulation_interface()
    if physics.is_running() or simulation.get_attached_stage() != 0:
        raise RuntimeError('PhysX 当前正在运行，请先停止仿真')

    stage, bodies, gauges, reference_stroke = build_stage()
    scene = PhysxSchema.PhysxSceneAPI.Apply(stage.GetPrimAtPath('/SpringTest/PhysicsScene'))
    scene.CreateEnableGPUDynamicsAttr(False)
    scene.CreateBroadphaseTypeAttr('MBP')
    solver = PhysxSchema.PhysxArticulationAPI.Apply(stage.GetPrimAtPath('/SpringTest/FixedThigh'))
    solver.CreateSolverPositionIterationCountAttr(32)
    solver.CreateSolverVelocityIterationCountAttr(8)
    cache = UsdUtils.StageCache.Get()
    stage_id = cache.Insert(stage)
    worst_gap = 0.0
    try:
        if not simulation.attach_stage(stage_id.ToLongInt()):
            raise RuntimeError('PhysX 无法加载单侧测试场景')
        for step in range(500):
            simulation.simulate(0.002, step * 0.002)
            simulation.fetch_results()
            poses = {}
            for name, body in bodies.items():
                state = physics.get_rigidbody_transformation(str(body))
                if not state['ret_val']:
                    raise RuntimeError(f'PhysX 无法读取刚体 {name}')
                x, y, z, w = state['rotation']
                poses[name] = Gf.Matrix4d(Gf.Rotation(Gf.Quatd(w, x, y, z)), Gf.Vec3d(*state['position']))
            angle, stroke, gap = measure(poses, gauges, reference_stroke)
            if not all(map(math.isfinite, (angle, stroke, gap))):
                raise RuntimeError(f'第 {step + 1} 步出现非有限数值')
            worst_gap = max(worst_gap, gap)
    finally:
        if simulation.get_attached_stage() == stage_id.ToLongInt():
            simulation.detach_stage()
        cache.Erase(stage_id)

    passed = (
        abs(angle - TARGET_DEG) <= 0.5
        and abs(stroke - 0.015954) <= 0.0006
        and worst_gap <= 0.0005
    )
    print('单侧气弹簧闭环测试')
    print(f'膝关节实际转角 {angle:.3f}°，目标 {TARGET_DEG:.1f}°')
    print(f'气弹簧行程 {reference_stroke * 1000:.3f} → {stroke * 1000:.3f} mm')
    print(f'杆端闭合点最大间隙 {worst_gap * 1000:.4f} mm（500 步）')
    print('结果 通过' if passed else '结果 待排查')


if __name__ == '__main__':
    run()
