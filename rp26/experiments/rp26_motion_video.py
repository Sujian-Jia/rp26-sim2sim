"""把 USD 网格和固定步长的 PhysX 姿态绘成视频。只用 CPU，坐标单位为米。"""

import csv
from pathlib import Path
import sys

import numpy as np


def export_geometry(asset, body_names, output):
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(asset))
    robot = stage.GetDefaultPrim()
    cache = UsdGeom.XformCache()
    all_triangles, owners = [], []
    for index, name in enumerate(body_names):
        body = robot.GetChild(name)
        if not body:
            raise RuntimeError(f'USD rigid body not found: {name}')
        world_to_body = cache.GetLocalToWorldTransform(body).GetInverse()
        for prim in Usd.PrimRange(body, Usd.TraverseInstanceProxies()):
            if not prim.IsA(UsdGeom.Mesh):
                continue
            mesh = UsdGeom.Mesh(prim)
            if mesh.ComputeVisibility() == UsdGeom.Tokens.invisible:
                continue
            if mesh.ComputePurpose() not in (UsdGeom.Tokens.default_, UsdGeom.Tokens.render):
                continue
            points = np.asarray(mesh.GetPointsAttr().Get())
            indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
            n_vertices = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
            if not len(n_vertices):
                continue
            if np.all(n_vertices == 3):
                triangles = indices.reshape(-1, 3)
            else:
                # 一般 CAD 导入后已是三角面。遇到多边形时，从第一个顶点扇形拆成三角面。
                triangles = []
                offset = 0
                for count in n_vertices:
                    triangles.extend((indices[offset], indices[i], indices[i + 1])
                                     for i in range(offset + 1, offset + count - 1))
                    offset += count
                triangles = np.asarray(triangles, dtype=np.int32).reshape(-1, 3)
            # USD 使用行向量，把网格放进所属连杆的局部坐标。逐帧只改变刚体位姿。
            transform = np.asarray(cache.GetLocalToWorldTransform(prim) * world_to_body)
            points = points @ transform[:3, :3] + transform[3, :3]
            if len(triangles) > 180:
                # 用约 2 mm 的立方格合并邻近顶点。降面仅作用于视频，原 USD 仍用于仿真。
                _, first, inverse = np.unique(np.rint(points / 0.002).astype(np.int32), axis=0,
                                               return_index=True, return_inverse=True)
                points = points[first]
                triangles = inverse[triangles]
                ordered = np.sort(triangles, axis=1)
                valid = (ordered[:, 0] != ordered[:, 1]) & (ordered[:, 1] != ordered[:, 2])
                _, unique_faces = np.unique(ordered[valid], axis=0, return_index=True)
                triangles = triangles[valid][unique_faces]
            if len(triangles):
                all_triangles.append(points[triangles].astype(np.float32))
                owners.append(np.full(len(triangles), index, dtype=np.int32))
    faces, body_ids = np.concatenate(all_triangles), np.concatenate(owners)
    represented = set(np.asarray(body_names)[np.unique(body_ids)])
    if not {'base_link', 'neg_wheel', 'pos_wheel', 'neg_shank', 'pos_shank'} <= represented:
        raise RuntimeError(f'Incomplete visual geometry: {sorted(represented)}')
    if not np.isfinite(faces).all():
        raise RuntimeError('Non-finite mesh vertices')
    np.savez_compressed(output, triangles=faces, body_ids=body_ids)
    print(f'CAD display: {len(faces)} triangles across {len(represented)} bodies', flush=True)


def rotation_matrices(quaternions):
    # PhysX 的四元数已统一成 w,x,y,z。把它转成 3×3 矩阵，便于对每个顶点批量旋转。
    w, x, y, z = quaternions.T
    values = (1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
              2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
              2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y))
    return np.stack(values, axis=-1).reshape(-1, 3, 3)


def rasterize(image, screen, colors):
    # 每个像素记录最近的三角面深度。有遮挡时只显示离相机最近的那一层。
    height, width = image.shape[:2]
    depth = np.full((height, width), -np.inf, dtype=np.float32)
    for triangle, color in zip(screen, colors):
        ax, ay, az = triangle[0]
        bx, by, bz = triangle[1]
        cx, cy, cz = triangle[2]
        ux, uy = bx - ax, by - ay
        vx, vy = cx - ax, cy - ay
        area = ux * vy - uy * vx
        if abs(area) < 1e-6:
            continue
        x_min = max(0, int(np.floor(min(ax, bx, cx))))
        x_max = min(width - 1, int(np.ceil(max(ax, bx, cx))))
        y_min = max(0, int(np.floor(min(ay, by, cy))))
        y_max = min(height - 1, int(np.ceil(max(ay, by, cy))))
        for y in range(y_min, y_max + 1):
            for x in range(x_min, x_max + 1):
                dx, dy = x + 0.5 - ax, y + 0.5 - ay
                u = (dx * vy - dy * vx) / area
                v = (ux * dy - uy * dx) / area
                if u >= 0 and v >= 0 and u + v <= 1:
                    z = az + u * (bz - az) + v * (cz - az)
                    if z > depth[y, x]:
                        depth[y, x] = z
                        image[y, x] = color


def make_video(output):
    import imageio_ffmpeg
    from numba import njit
    from PIL import Image, ImageDraw, ImageFont

    with (output / 'trace.csv').open(encoding='utf-8', newline='') as stream:
        log = list(csv.DictReader(stream))
    with np.load(output / 'poses.npz') as recording:
        poses = recording['poses']
        body_names = recording['body_names']
    with np.load(output / 'geometry.npz') as geometry:
        triangles = geometry['triangles']
        body_ids = geometry['body_ids']
    if len(poses) != len(log) or not np.any(np.ptp(poses, axis=0) > 0.001):
        raise RuntimeError('Pose recording does not match the telemetry or contains no motion')

    width, height, panel_width, panel_height = 1024, 512, 480, 330
    fps = 25  # 先记录 50 Hz 仿真，再以 25 FPS 播放，所以视频以 0.5 倍速展示。
    font_path = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
    font = {size: ImageFont.truetype(font_path, size) for size in (16, 20, 28)}
    raster = njit(rasterize)
    palette = []
    for name in body_names:
        if 'wheel' in name:
            palette.append((88, 104, 128))
        elif name.startswith('neg_'):
            palette.append((69, 197, 213))
        elif name.startswith('pos_'):
            palette.append((239, 166, 82))
        else:
            palette.append((204, 217, 225))
    palette = np.asarray(palette)[body_ids]

    def world_mesh(pose):
        rotations = rotation_matrices(pose[:, 3:7])[body_ids]
        return np.einsum('tij,tvj->tvi', rotations, triangles) + pose[body_ids, None, :3]

    initial = world_mesh(poses[0]).reshape(-1, 3)
    center = (initial.min(axis=0) + initial.max(axis=0)) / 2
    # 固定相机和地面网格。直行或转向时保留世界坐标参考，画面不会跟着车漂移。
    cameras = []
    for viewing_axis in ((0.95, 0.58, 0.48), (1.0, 0.0, 0.11)):
        toward = np.array(viewing_axis) / np.linalg.norm(viewing_axis)
        right = np.cross([0, 0, 1], toward)
        right /= np.linalg.norm(right)
        up = np.cross(toward, right)
        camera = np.stack([right, -up, toward], axis=1).astype(np.float32)
        scale = min(420, 0.78 * panel_height / max(np.ptp((initial @ camera)[:, 1]), 0.30))
        offset = np.array((panel_width / 2, panel_height / 2 + 6, 0)) - center @ camera * scale
        background = Image.new('RGB', (panel_width, panel_height), '#152230')
        grid = ImageDraw.Draw(background)
        for tick in range(-12, 13):
            k = tick * 0.10
            for endpoints in (((k, -1.2, 0), (k, 1.2, 0)), ((-1.2, k, 0), (1.2, k, 0))):
                p, q = np.array(endpoints) @ camera * scale + offset
                grid.line((*p[:2], *q[:2]), fill='#26394a' if tick else '#466378', width=1)
        p, q = np.array(((0, 0, 0.001), (0, 0.25, 0.001))) @ camera * scale + offset
        grid.line((*p[:2], *q[:2]), fill='#79c8a4', width=3)
        grid.text(q[:2], '+Y', font=font[16], fill='#a8ddc7', anchor='lm')
        cameras.append((camera, scale, offset, np.asarray(background)))

    labels = {'zero': '零动作对照', 'stand': '策略 · 原地站立',
              'forward': '策略 · 向前直行', 'turn': '策略 · 原地转向'}
    target = output / 'rp26_motion.mp4'
    temporary = output / 'rp26_motion.rendering.mp4'
    writer = imageio_ffmpeg.write_frames(str(temporary), (width, height), fps=fps,
                                         codec='libx264', quality=8, macro_block_size=1,
                                         output_params=['-threads', '2', '-movflags', '+faststart'])
    writer.send(None)
    try:
        for index, (pose, row) in enumerate(zip(poses, log)):
            mesh = world_mesh(pose)
            normals = np.cross(mesh[:, 1] - mesh[:, 0], mesh[:, 2] - mesh[:, 0])
            length = np.linalg.norm(normals, axis=1)
            illumination = np.abs(normals @ np.array([0.31, -0.38, 0.87], dtype=np.float32))
            shade = 0.43 + 0.57 * illumination / np.maximum(length, 1e-10)
            colors = (palette * np.clip(shade[:, None], 0, 1)).astype(np.uint8)
            frame = Image.new('RGB', (width, height), '#0b1520')
            for x, (camera, scale, offset, background) in zip((24, 520), cameras):
                screen = (mesh @ camera * scale + offset).astype(np.float32)
                panel = background.copy()
                raster(panel, screen, colors)
                frame.paste(Image.fromarray(panel), (x, 114))
            draw = ImageDraw.Draw(frame)
            draw.text((24, 16), f"RP26 / {labels[row['case']]}", font=font[28], fill='#eef6ff')
            draw.text((24, 62), f"前速指令 {float(row['target_m_s']):.2f} m/s  ·  转向指令 "
                      f"{float(row['target_rad_s']):.2f} rad/s", font=font[16], fill='#afc4d5')
            draw.text((1000, 62), 'Isaac Lab 姿态回放 · 0.5 倍速', font=font[16], fill='#afc4d5', anchor='ra')
            draw.text((24, 88), '斜视', font=font[16], fill='#afc4d5')
            draw.text((520, 88), '侧视', font=font[16], fill='#afc4d5')
            draw.text((24, 464), f"仿真 {float(row['t_s']):.2f} s    俯仰 {float(row['pitch_deg']):+.1f}°"
                      f"    前速 {float(row['measured_m_s']):+.2f} m/s", font=font[20], fill='#eef6ff')
            if row['fell'] == '1':
                draw.text((1000, 464), '触发跌倒判据', font=font[20], fill='#ffc083', anchor='ra')
            if index == 0:
                frame.save(output / 'poster.png')
            writer.send(frame.tobytes())
            # 段落最后停留半秒，让人看清跌倒判据触发时车身的姿态。
            if index == len(log) - 1 or log[index + 1]['case'] != row['case']:
                for _ in range(fps // 2):
                    writer.send(frame.tobytes())
    finally:
        writer.close()
    video = imageio_ffmpeg.read_frames(str(temporary), pix_fmt='rgb24')
    try:
        metadata = next(video)
        if metadata['size'] != (width, height) or metadata['duration'] < len(log) / fps - 0.1:
            raise RuntimeError(f'Incomplete rendered video: {metadata}')
        next(video)
    finally:
        video.close()
    temporary.replace(target)
    print(f'Video: {target} | {metadata["duration"]:.2f} s', flush=True)


if __name__ == '__main__':
    make_video(Path(sys.argv[1]))
