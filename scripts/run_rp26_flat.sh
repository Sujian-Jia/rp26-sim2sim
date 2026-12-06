#!/usr/bin/env bash
set -eo pipefail

# 从 scripts/ 回到仓库根目录，资产和本机日志路径仍相对仓库根目录。
project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
lab="$(dirname -- "$project")/IsaacLab-2.1.0"
sim="$HOME/isaacsim-4.5"
conda_root="$HOME/miniconda3"
train_env="$conda_root/envs/rp26-isaaclab21"

if [[ "$(git -C "$lab" rev-parse HEAD)" != 21f7136325136ca3f6ca4e0a8125edffe5c24f7e ]]; then
    printf 'Expected Isaac Lab v2.1.0 at the verified commit.\n' >&2
    exit 1
fi
if [[ ! -x "$train_env/bin/python" ]]; then
    printf 'Run run_isaaclab_ppo_smoke.sh successfully before this batch.\n' >&2
    exit 1
fi

run_dir="$project/logs/rp26_flat/$(date +%Y%m%d_%H%M%S)_$$"
mkdir -p "$run_dir"
printf 'Log: %s\n' "$run_dir/run.log"
source "$conda_root/etc/profile.d/conda.sh"
conda activate "$train_env"
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
source "$sim/setup_conda_env.sh"
cd "$project"
statuses=(0 0)
"$train_env/bin/python" -m rp26.rp26_flat --run-dir "$run_dir" "$@" 2>&1 | tee "$run_dir/run.log" || statuses=("${PIPESTATUS[@]}")
if (( statuses[1] != 0 )); then
    printf 'FAIL: Could not write %s (tee exit %s)\n' "$run_dir/run.log" "${statuses[1]}" >&2
    exit "${statuses[1]}"
fi
printf 'RP26 Python exit: %s\n' "${statuses[0]}" | tee -a "$run_dir/run.log"
if (( statuses[0] != 0 )); then
    exit "${statuses[0]}"
fi
if ! grep -qEx 'PASS: RP26 (flat PPO pipeline|replay)' "$run_dir/run.log"; then
    printf 'FAIL: RP26 exited before completing the batch.\n' | tee -a "$run_dir/run.log"
    exit 1
fi
