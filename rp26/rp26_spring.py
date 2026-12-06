"""RP26 两端共用的轴向力表与录制配置校验。"""
import json
import math
from hashlib import sha256
from pathlib import Path

# 表格和验收证据一起留在仓库根目录的 logs/，从包目录向上一级定位。
PROFILE_ROOT = Path(__file__).resolve().parents[1] / 'logs/agent_goal'
SPRING_PROFILE = PROFILE_ROOT / 'spring_v2/profile.json'
LEGACY = 'constant_500n'
V2 = 'equivalent_v2'
BASE_FORCE_N = 410.0
PASSIVE_RATIOS = {'passive_410_1p2': 1.2, 'passive_410_1p3': 1.3, 'passive_410_1p5': 1.5}
PASSIVE_BASELINE = 'passive_410_1p3'
SPRING_MODES = (LEGACY, V2, *PASSIVE_RATIOS)


def profile_path(mode):
    if mode == V2:
        return SPRING_PROFILE
    if mode in PASSIVE_RATIOS:
        return PROFILE_ROOT / 'spring_passive_410' / f'{mode}.json'
    raise ValueError(f'Unknown spring lookup profile {mode}')


def load_profile(mode=V2):
    # 两列对应 X 负侧和 X 正侧。表横轴是物理伸出行程 m，值是正向轴力 N。
    with profile_path(mode).open() as stream:
        profile = json.load(stream)
    if profile['mode'] != mode or profile['side_order'] != ['neg', 'pos']:
        raise ValueError(f'Unexpected spring profile {mode}')
    if mode in PASSIVE_RATIOS:
        ratio = PASSIVE_RATIOS[mode]
        left, right = profile['axial_extension_force_n']
        step = profile['step_m']
        if (profile['base_force_n'] != BASE_FORCE_N or profile['progression_ratio'] != ratio
                or profile['measurement_status'] != 'assumed_pending_measurement'
                or not (len(left) >= 2 and step > 0 and math.isclose((len(left) - 1) * step, 0.09))
                or left != right):
            raise ValueError(f'Inconsistent passive spring grid or metadata: {mode}')
        # 整条曲线逐点核对，在 0 mm 是 F2，90 mm 是 F1，两点之间线性下降。
        for index, force in enumerate(left):
            expected = BASE_FORCE_N * (1 + (ratio - 1) * (1 - index / (len(left) - 1)))
            if not math.isclose(force, expected, rel_tol=0, abs_tol=1e-9):
                raise ValueError(f'Unexpected passive axial force in {mode} at index {index}')
        if [ref['side'] for ref in profile['references']] != ['neg', 'pos']:
            raise ValueError(f'Unexpected CAD spring references in {mode}')
    return profile


def profile_record(mode):
    # 历史记录字段原样保留，让现有 V2/500 N 旁车文件仍可逐字段复核。
    if mode == LEGACY:
        return dict(mode=mode, constant_force_n=500.0)
    record = dict(mode=mode, base_force_n=BASE_FORCE_N,
                  table_sha256=sha256(profile_path(mode).read_bytes()).hexdigest())
    if mode in PASSIVE_RATIOS:
        record.update(progression_ratio=PASSIVE_RATIOS[mode], measurement_status='assumed_pending_measurement')
    return record


def replay_profile(requested, commands):
    # 明确指定时允许把同一命令用于新旧物理 A/B。省略参数时，按记录过的力表复放。
    if requested:
        return requested
    if commands is None:
        return PASSIVE_BASELINE
    metadata = commands.with_name('spring_profile.json')
    if not metadata.is_file():
        return LEGACY
    with metadata.open() as stream:
        recorded = json.load(stream)
    if profile_record(recorded['mode']) != recorded:
        raise ValueError(f'Recorded spring configuration differs from local profile: {metadata}')
    return recorded['mode']
