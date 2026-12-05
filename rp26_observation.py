"""Isaac 训练与双端运行共用的 27 维观测顺序和缩放。"""
from math import radians

HIP_SCALE = radians(4.0)
WHEEL_SCALE = 8.0


def observation_parts(velocity, angular, gravity, commands, hip_position, hip_velocity,
                      wheel_velocity, wheel_forward_signs, previous_action):
    """输入均已对齐车体系与策略关节顺序。保留调用者的 Torch 或 NumPy 类型。"""
    # 3+3+3+2+4+4+2+6=27。角度以 rad 传入，轮速以 rad/s 传入。
    # 两侧轮轴安装方向相反，乘符号后都以向前滚动为正。
    return (velocity, angular, gravity, commands, hip_position / HIP_SCALE, hip_velocity,
            wheel_velocity * wheel_forward_signs / WHEEL_SCALE, previous_action)

# 新接口的动作仍按 RP26 执行顺序保存。观测内部按复旦的腿轮交错顺序编码。
DIRECT_HEIGHT_DIM = 28
FRAME_DIM = 25
HISTORY_FRAMES = 5
HISTORY_DIM = FRAME_DIM * HISTORY_FRAMES
ACTION_DIM = 6
COMMAND_DIM = 3
HEIGHT_MIN_M = 0.10
HEIGHT_MAX_M = 0.14
HEIGHT_DEFAULT_M = 0.12
STABLE_COMMAND_SCALE = (3.0, 0.25, 5.0)


def sequence_parts(angular, gravity, scaled_commands, hip_position_error, hip_velocity,
                   wheel_velocity, previous_action):
    """NumPy 和 Torch 共用的单帧切片，支持一台车或多台车。"""
    # 机体角速度输入 rad/s；重力为单位向量。指令依次是 m/s、rad/s、m，先按策略缩放一次。
    # 髋角误差输入 rad，轮子输入已统一前滚为正的 rad/s，按左右每侧两髋一轮交错。
    # 下一帧看到的上一动作也是交错顺序。控制数组本身仍旧是四髋在前、双轮在后。
    return (angular * 0.25, gravity, scaled_commands, hip_position_error,
            hip_velocity[..., :2] * 0.05, wheel_velocity[..., :1] * 0.05,
            hip_velocity[..., 2:] * 0.05, wheel_velocity[..., 1:] * 0.05,
            previous_action[..., :2], previous_action[..., 4:5],
            previous_action[..., 2:4], previous_action[..., 5:6])
