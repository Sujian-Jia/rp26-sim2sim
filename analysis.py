"""Summarize the three RP26 replay cases from the given replay.csv files."""

"""
1.  用 `sys.argv[1:]` 取传进来的 CSV 路径，用 `csv.DictReader` 按列名读每一行。
2.  每行打印 `case`、`elapsed_s`、`fell`、`rmse_m_s` 和 `rmse_rad_s`。
    用 `float()` 转换时间和误差，用 `int()` 转换跌倒标记。
3.  满足 `fell == 0` 且 `elapsed_s >= 4.0` 时记为完整完成，最后打印完成了几项。
    比较直行主要看 `rmse_m_s`，比较转向主要看 `rmse_rad_s`。
"""

import csv
from pathlib import Path
import sys

def summarize(path):
    with path.open(newline='', encoding='utf-8') as file:
        # 按行提取
        rows = list(csv.DictReader(file))
    if [row['case'] for row in rows] != ['stand', 'forward', 'turn']:
        raise ValueError(f'Expected stand, forward and turn in {path}')
    survived = 0
    print(path)
    for row in rows:
        elapsed = float(row['elapsed_s'])
        completed = int(row['fell']) == 0 and elapsed >= 4.0
        survived += completed
        print(f"{row['case']}: {elapsed:.2f} s, fall={row['fell']}, "
              f"speed RMSE {float(row['rmse_m_s']):.3f} m/s, "
              f"yaw RMSE {float(row['rmse_rad_s']):.3f} rad/s")
    print(f'Completed without falling: {survived}/{len(rows)}')

# 传入路径
if __name__ == '__main__':
    if len(sys.argv) < 2:
        raise SystemExit('Usage: python3 analyze_replay.py PATH_TO_REPLAY_CSV [...]')
    for argument in sys.argv[1:]:
        summarize(Path(argument))
