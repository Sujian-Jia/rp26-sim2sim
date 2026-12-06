#!/usr/bin/env bash
set -Eeo pipefail

# 从 scripts/ 回到仓库根目录，资产和本机日志路径仍相对仓库根目录。
project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
lab="$(dirname -- "$project")/IsaacLab-2.1.0"
sim="$HOME/isaacsim-4.5"
conda_root="$HOME/miniconda3"
train_env="$conda_root/envs/rp26-isaaclab21"
expected_lab_commit=21f7136325136ca3f6ca4e0a8125edffe5c24f7e
train="$lab/scripts/reinforcement_learning/rsl_rl/train.py"
run_name="rp26_smoke_$(date +%Y%m%d_%H%M%S)_$$"
log_dir="$project/logs/isaaclab_smoke"
mkdir -p "$log_dir"
log="$log_dir/$run_name.log"
exec > >(tee "$log") 2>&1

stage='local prerequisites'
on_err() {
    code=$?
    printf '\nFAIL at %s (exit %s)\nLog: %s\n' "$stage" "$code" "$log"
    exit "$code"
}
trap on_err ERR
cd "$lab"
[[ "$(git rev-parse --verify HEAD)" == "$expected_lab_commit" ]]
[[ -f "$train" && -r "$sim/setup_conda_env.sh" && -r "$conda_root/etc/profile.d/conda.sh" ]]
printf 'Isaac Lab %s\nIsaac Sim %s\n' "$expected_lab_commit" "$(<"$sim/VERSION")"
if ! nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv; then
    printf 'CUDA availability will be checked in PyTorch.\n'
fi
df -h "$lab"
free -h

# Prefer the working terminal proxy when it is already set. Otherwise probe the
# same loopback endpoint used for the successful git clone.
if [[ -z "${https_proxy:-${HTTPS_PROXY:-}}" ]] &&
    curl --proxy http://127.0.0.1:7890 --noproxy '' --connect-timeout 4 --max-time 10 \
        --silent --fail --output /dev/null https://pypi.org/simple/pip/; then
    export https_proxy=http://127.0.0.1:7890
    export http_proxy="${http_proxy:-${HTTP_PROXY:-$https_proxy}}"
fi

stage='Conda Python 3.10'
source "$conda_root/etc/profile.d/conda.sh"
if [[ ! -x "$train_env/bin/python" ]]; then
    conda create -y --prefix "$train_env" \
        --override-channels -c conda-forge python=3.10 pip
fi
conda activate "$train_env"
python="$train_env/bin/python"

unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1

# Build flatdict with Conda's setuptools before loading Isaac Sim's Python packages.
stage='flatdict 4.0.1 build and import'
"$python" -m pip install --retries 2 --timeout 30 'setuptools<82' wheel
"$python" -m pip install --retries 2 --timeout 30 --no-build-isolation --no-deps 'flatdict==4.0.1'
"$python" - <<'PY'
from importlib.metadata import version

from flatdict import FlatDict

flatdict_version = version('flatdict')
assert flatdict_version == '4.0.1', flatdict_version
assert FlatDict({'outer': {'value': 1}})['outer:value'] == 1
print('FlatDict OK:', flatdict_version)
PY

# Keep the paths to the PyTorch and other packages bundled with Isaac Sim.
stage='Isaac Sim Python and CUDA'
source "$sim/setup_conda_env.sh"
"$python" - <<'PY'
import sys
import torch
import torchvision
assert sys.version_info[:2] == (3, 10), sys.version
assert torch.__version__ == '2.5.1+cu118', torch.__version__
assert torchvision.__version__ == '0.20.1+cu118', torchvision.__version__
print('Python', sys.version.split()[0], 'PyTorch', torch.__version__, 'CUDA', torch.version.cuda)
print('PyTorch path:', torch.__file__)
if not torch.cuda.is_available():
    raise SystemExit('CUDA is unavailable in this environment')
if torch.ones(1, device='cuda:0').item() != 1:
    raise SystemExit('CUDA tensor check failed')
print('CUDA device:', torch.cuda.get_device_name(0))
PY

stage='Isaac Lab and RSL-RL packages'
"$python" -m pip install --retries 2 --timeout 30 \
    --prefer-binary \
    'torch==2.5.1+cu118' 'torchvision==0.20.1+cu118' 'gymnasium==0.29.1' \
    'transformers<5' \
    -e "$lab/source/isaaclab" -e "$lab/source/isaaclab_assets" \
    -e "$lab/source/isaaclab_tasks" -e "$lab/source/isaaclab_mimic" \
    -e "$lab/source/isaaclab_rl[rsl_rl]"

"$python" -c 'from importlib.metadata import version; v = version("rsl-rl-lib"); print("RSL-RL", v); assert v == "2.3.1", v'

stage='Cartpole PPO CLI check'
"$python" "$train" --help > "$log_dir/$run_name-help.txt"

stage='Cartpole PPO on GPU'
"$python" "$train" --task Isaac-Cartpole-Direct-v0 \
    --headless --device cuda:0 --num_envs 16 --max_iterations 5 --seed 42 \
    --logger tensorboard --run_name "$run_name"

stage='checkpoint check'
checkpoint=$(find "$lab/logs/rsl_rl/cartpole_direct" -mindepth 2 -maxdepth 2 -path "*_$run_name/model_*.pt" -type f -size +0c -print | sort -V | tail -n 1)
[[ -n "$checkpoint" ]]
printf '\nCheckpoint: %s\nPASS: Isaac Lab PPO smoke test\nLog: %s\n' "$checkpoint" "$log"
