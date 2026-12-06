"""将原车导出件中选定的粗碰撞盒复用于 Recover 派生资产。"""
from dataclasses import dataclass
import hashlib
from pathlib import Path
import xml.etree.ElementTree as ET


@dataclass(frozen=True)
class SupportBox:
    body: str
    source_name: str
    center_m: tuple[float, ...]
    half_size_m: tuple[float, ...]

    @property
    def name(self):
        return f'RecoverContact_{self.body}'


def load_boxes(source: Path, sha256: str):
    if hashlib.sha256(source.read_bytes()).hexdigest() != sha256:
        raise ValueError('Recover collision source SHA-256 mismatch')
    root = ET.parse(source).getroot().find('./worldbody/body')
    # 只取车架和八个承力连杆。导出盒是 CAD 零姿态下的包围盒，坐标与尺寸单位均为 m。
    names = {'base_link': '切拨英雄底盘框架'}
    for side, shank in (('neg', '左小腿'), ('pos', '右小腿')):
        names.update({f'{side}_thigh': '新碳板大腿', f'{side}_shank': shank,
                      f'{side}_coupler': '116mm_75mm连杆', f'{side}_parallel_rod': '平四连杆_140mm'})
    boxes = []
    for body in root.iter('body'):
        name = body.get('name')
        if name not in names:
            continue
        candidates = [g for g in body.findall('geom') if g.get('type') == 'box' and
                      names[name] in g.get('name', '') and g.get('name', '').endswith('_collision')]
        if len(candidates) != 1:
            raise ValueError(f'Expected one CAD collision box for {name}, found {len(candidates)}')
        geom = candidates[0]
        if geom.get('quat', '1 0 0 0') != '1 0 0 0':
            raise ValueError(f'Unexpected CAD box axes on {name}')
        if any(float(x) != 0.0 for x in body.get('pos', '0 0 0').split()) or body.get('quat', '1 0 0 0') != '1 0 0 0':
            raise ValueError(f'MJCF link no longer uses CAD-frame coordinates at rest: {name}')
        boxes.append(SupportBox(name, geom.get('name'), tuple(map(float, geom.get('pos').split())),
                                tuple(map(float, geom.get('size').split()))))
    if sorted(box.body for box in boxes) != sorted(names):
        raise ValueError('Incomplete Recover collision export')
    return boxes


def add_mjcf_collision(path, boxes):
    tree = ET.parse(path)
    base = tree.getroot().find('./worldbody/body')
    links = {b.get('name'): b for b in base.iter('body')}
    for box in boxes:
        body = links[box.body]
        if body.find('inertial') is None:
            raise ValueError(f'Recover requires an explicit frozen inertia for {box.body}')
        # 与轮胎同组，只接触场地。使用原刚体显式惯量，盒子不贡献质量。
        ET.SubElement(body, 'geom', name=box.name, type='box', mass='0',
                      size=' '.join(map(str, box.half_size_m)), pos=' '.join(map(str, box.center_m)),
                      contype='1', conaffinity='2', friction='0.8 0.005 0.0001', rgba='0 0 0 0')
    tree.write(path, encoding='utf-8', xml_declaration=True)


def add_usd_collision(stage, robot, boxes):
    from pxr import Gf, PhysxSchema, UsdGeom, UsdShade
    from rp26.mechanism.test_vehicle_ground_contact import add_collision

    cache = UsdGeom.XformCache()
    # 整车 USD 根节点已经将 CAD +Y 朝上转成世界 +Z 朝上。各关节刚体用各自铰点作原点。
    # 先从导出盒的 CAD 坐标到世界，再从世界到对应刚体局部坐标。Gf 使用行向量乘法顺序。
    cad_to_world = cache.GetLocalToWorldTransform(robot)
    material = UsdShade.Material(robot.GetChild('ContactMaterial'))
    for box in boxes:
        body = robot.GetChild(box.body)
        box_to_cad = Gf.Matrix4d(1).SetTranslate(Gf.Vec3d(*box.center_m))
        cad_to_body = cad_to_world * cache.GetLocalToWorldTransform(body).GetInverse()
        shape = UsdGeom.Cube.Define(stage, body.GetPath().AppendChild(box.name))
        shape.CreateSizeAttr(2.0)
        shape.AddTransformOp().Set(Gf.Matrix4d(1).SetScale(Gf.Vec3d(*box.half_size_m)) * box_to_cad * cad_to_body)
        shape.MakeInvisible()
        add_collision(shape.GetPrim(), material)
        PhysxSchema.PhysxContactReportAPI.Apply(body).CreateThresholdAttr(0.0)
