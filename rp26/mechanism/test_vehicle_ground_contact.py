"""Check both wheels support a short free-base drop in Isaac Sim 4.5."""

import math
from pathlib import Path
import runpy

from pxr import Gf, PhysxSchema, PhysicsSchemaTools, Usd, UsdGeom, UsdPhysics, UsdShade, UsdUtils

# 同目录的机构脚本提供上一层验收用的模型和闭环定义。
loops = runpy.run_path(str(Path(__file__).with_name('test_vehicle_leg_loops.py')))
ASSET = loops['OUTPUT']
IMPORTED = ASSET.parent / 'rp26_full_vehicle/rp26_full_vehicle.usd'
SIDES = loops['SIDES']
DT = loops['DT']
STEPS = 125
FLOOR = '/Ground'
RADIUS = 0.058
TIRE_WIDTH = 0.030
DROP = 0.020
UP = Gf.Vec3d(0, 0, 1)
AXLE = Gf.Vec3d(1, 0, 0)
PAYLOAD = ('gimbal_yaw', 'gimbal_pitch', 'gimbal_pitch_crank', 'gimbal_pitch_coupler')


def cylinder_bottom(pose):
    center = pose.ExtractTranslation()[2]
    axial_z = min(1.0, abs(pose.TransformDir(AXLE).GetNormalized()[2]))
    return center - TIRE_WIDTH / 2 * axial_z - RADIUS * math.sqrt(1.0 - axial_z**2)


def add_fixed_payload(stage, robot, base):
    # Retain the imported masses and CAD poses of the four gimbal bodies.
    source_stage = Usd.Stage.Open(str(IMPORTED))
    source = source_stage.GetDefaultPrim()
    cache = UsdGeom.XformCache()
    base_inverse = cache.GetLocalToWorldTransform(base).GetInverse()
    for name in PAYLOAD:
        body = robot.GetChild(name)
        source_mass = UsdPhysics.MassAPI(source.GetChild(name))
        UsdPhysics.RigidBodyAPI.Apply(body)
        mass = UsdPhysics.MassAPI.Apply(body)
        for getter in ('GetMassAttr', 'GetCenterOfMassAttr', 'GetDiagonalInertiaAttr', 'GetPrincipalAxesAttr'):
            getattr(mass, getter)().Set(getattr(source_mass, getter)().Get())
        if mass.GetMassAttr().Get() <= 0 or min(mass.GetDiagonalInertiaAttr().Get()) <= 0:
            raise ValueError(f'Invalid imported payload mass or inertia for {name}')
        mount = UsdPhysics.FixedJoint.Define(stage, robot.GetPath().AppendChild('Mount_' + name))
        mount.CreateBody0Rel().SetTargets([base.GetPath()])
        mount.CreateBody1Rel().SetTargets([body.GetPath()])
        loops['set_local_frame'](mount, 0, cache.GetLocalToWorldTransform(body) * base_inverse)
        loops['set_local_frame'](mount, 1, Gf.Matrix4d(1))


def add_collision(prim, material):
    UsdPhysics.CollisionAPI.Apply(prim)
    collider = PhysxSchema.PhysxCollisionAPI.Apply(prim)
    collider.CreateContactOffsetAttr(0.002)
    collider.CreateRestOffsetAttr(0.0)
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, UsdShade.Tokens.weakerThanDescendants, 'physics')


def build_scene(*, tire_clearance=DROP):
    if not ASSET.is_file():
        raise FileNotFoundError(f'Expected the verified loop asset at {ASSET}')
    stage, robot = loops['reference_stage'](ASSET)
    base = robot.GetChild('base_link')
    joints = loops['leg_joints'](robot)
    add_fixed_payload(stage, robot, base)

    scene = UsdPhysics.Scene.Define(stage, '/PhysicsScene')
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    scene.CreateGravityMagnitudeAttr(9.81)
    settings = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
    settings.CreateEnableGPUDynamicsAttr(False)
    settings.CreateBroadphaseTypeAttr('MBP')
    settings.CreateTimeStepsPerSecondAttr(round(1 / DT))
    solver = PhysxSchema.PhysxArticulationAPI.Apply(base)
    solver.CreateSolverPositionIterationCountAttr(64)
    solver.CreateSolverVelocityIterationCountAttr(4)
    solver.CreateEnabledSelfCollisionsAttr(False)
    PhysxSchema.PhysxContactReportAPI.Apply(base).CreateThresholdAttr(0.0)

    material = UsdShade.Material.Define(stage, robot.GetPath().AppendChild('ContactMaterial'))
    physics_material = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    physics_material.CreateStaticFrictionAttr(0.8)
    physics_material.CreateDynamicFrictionAttr(0.7)
    physics_material.CreateRestitutionAttr(0.0)
    floor = UsdGeom.Cube.Define(stage, FLOOR)
    floor.CreateSizeAttr(1.0)
    floor.AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.05))
    floor.AddScaleOp().Set(Gf.Vec3f(4.0, 4.0, 0.1))
    add_collision(floor.GetPrim(), material)

    tires = {}
    for side in SIDES:
        wheel = robot.GetChild(f'{side}_wheel')
        PhysxSchema.PhysxContactReportAPI.Apply(wheel).CreateThresholdAttr(0.0)
        tire = UsdGeom.Cylinder.Define(stage, wheel.GetPath().AppendChild('TireCollider'))
        tire.CreateAxisAttr('X')
        tire.CreateRadiusAttr(RADIUS)
        tire.CreateHeightAttr(TIRE_WIDTH)
        sign = -1 if side == 'neg' else 1
        tire.AddTranslateOp().Set(Gf.Vec3d(sign * 0.01825, 0, 0))
        tire.MakeInvisible()
        add_collision(tire.GetPrim(), material)
        tires[side] = tire.GetPrim()
        for name in loops['INPUTS']:
            joint = joints[loops['joint_name'](side, name)].GetPrim()
            drive = UsdPhysics.DriveAPI.Apply(joint, 'angular')
            drive.CreateTypeAttr('force')
            drive.CreateStiffnessAttr(10.0)
            drive.CreateDampingAttr(1.0)
            drive.CreateMaxForceAttr(120.0)
            drive.CreateTargetPositionAttr(0.0)
            drive.CreateTargetVelocityAttr(0.0)

    cache = UsdGeom.XformCache()
    lowest = min(cylinder_bottom(cache.GetLocalToWorldTransform(tire)) for tire in tires.values())
    root = UsdGeom.Xformable(robot)
    matrix = cache.GetLocalToWorldTransform(robot)
    matrix.SetTranslateOnly(matrix.ExtractTranslation() + UP * (tire_clearance - lowest))
    root.MakeMatrixXform().Set(matrix)
    cache.Clear()
    heights = {side: cylinder_bottom(cache.GetLocalToWorldTransform(tire)) for side, tire in tires.items()}
    pairs, poses = loops['collect_frames'](stage, joints)
    closures = {name: pair for name, pair in pairs.items() if joints[name].GetExcludeFromArticulationAttr().Get()}
    if len(closures) != 6:
        raise ValueError(f'Expected six closures, found {len(closures)}')
    return stage, base.GetPath(), tires, heights, closures, poses


def current_poses(physics, paths):
    for path in paths:
        state = physics.get_rigidbody_transformation(str(path))
        if not state['ret_val']:
            raise RuntimeError(f'PhysX could not read {path}')
        position, rotation = state['position'], state['rotation']
        if not all(math.isfinite(v) for v in (*position, *rotation)):
            raise RuntimeError(f'Non-finite state for {path}')
        x, y, z, w = rotation
        yield path, Gf.Matrix4d(Gf.Rotation(Gf.Quatd(w, x, y, z)), Gf.Vec3d(*position))


def wheel_impulses(simulation, tire_paths):
    headers, points = simulation.get_contact_report()
    impulses = dict.fromkeys(SIDES, 0.0)
    for header in headers:
        if not header.num_contact_data:
            continue
        paths = {str(PhysicsSchemaTools.intToSdfPath(handle)) for handle in (header.collider0, header.collider1)}
        for side, path in tire_paths.items():
            if paths == {path, FLOOR}:
                points_for_pair = points[header.contact_data_offset:header.contact_data_offset + header.num_contact_data]
                impulses[side] += sum(abs(point.impulse[2]) for point in points_for_pair)
    return impulses


def run():
    import omni.physx
    import omni.timeline

    physics = omni.physx.get_physx_interface()
    simulation = omni.physx.get_physx_simulation_interface()
    if (not omni.timeline.get_timeline_interface().is_stopped()
            or physics.is_running() or simulation.get_attached_stage() != 0):
        raise RuntimeError('Stop the Isaac Sim timeline, then run again')

    print('Vehicle ground contact test', flush=True)
    stage, base, tires, heights, closures, reference = build_scene()
    paths = {side: str(tire.GetPath()) for side, tire in tires.items()}
    wheel_paths = {side: tire.GetParent().GetPath() for side, tire in tires.items()}
    tire_frames = {side: UsdGeom.Xformable(tire).GetLocalTransformation() for side, tire in tires.items()}
    observed_paths = {base, *wheel_paths.values(), *(path for pair in closures.values() for path, _ in pair)}
    up_local = reference[base].GetInverse().TransformDir(UP)
    cache = UsdUtils.StageCache.Get()
    stage_id = cache.Insert(stage)
    first_load = dict.fromkeys(SIDES)
    max_gap = 0.0
    deepest = 0.0
    max_tilt = 0.0
    dual_steps = 0
    try:
        if not simulation.attach_stage(stage_id.ToLongInt()):
            raise RuntimeError('PhysX could not attach the drop scene')
        for step in range(STEPS):
            simulation.simulate(DT, step * DT)
            simulation.fetch_results()
            poses = dict(current_poses(physics, observed_paths))
            impulses = wheel_impulses(simulation, paths)
            loaded = {side for side in SIDES if impulses[side] > 1e-5}
            dual_steps += len(loaded) == 2
            for side in loaded:
                if first_load[side] is None:
                    first_load[side] = (step + 1) * DT
            for side in SIDES:
                bottom = cylinder_bottom(tire_frames[side] * poses[wheel_paths[side]])
                deepest = max(deepest, -bottom)
            for pair in closures.values():
                a, b = loops['world_frames'](poses, pair)
                max_gap = max(max_gap, (a.ExtractTranslation() - b.ExtractTranslation()).GetLength())
            cosine = Gf.Dot(poses[base].TransformDir(up_local).GetNormalized(), UP)
            max_tilt = max(max_tilt, math.degrees(math.acos(min(1.0, max(-1.0, cosine)))))
    finally:
        if simulation.get_attached_stage() == stage_id.ToLongInt():
            simulation.detach_stage()
        cache.Erase(stage_id)

    for side in SIDES:
        time = 'none' if first_load[side] is None else f'{first_load[side]:.3f} s'
        print(f'{side}: initial clearance {heights[side] * 1000:.1f} mm, first load {time}')
    print(f'Both wheels loaded: {dual_steps}/{STEPS} steps')
    print(f'Max tire penetration: {deepest * 1000:.3f} mm')
    print(f'Max loop anchor gap: {max_gap * 1000:.3f} mm')
    print(f'Max chassis tilt: {max_tilt:.2f} deg')
    passed = (dual_steps >= 10 and deepest <= 0.005 and max_gap <= 0.001 and max_tilt <= 12.0)
    print(f'{"PASS" if passed else "FAIL"}: vehicle ground contact')


if __name__ == '__main__':
    run()
