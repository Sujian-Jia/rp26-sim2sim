#!/usr/bin/env bash
# Fetch the two upstream checkouts and print the local training prerequisites.
set -u

# 从 scripts/ 回到仓库根目录，资产和本机日志路径仍相对仓库根目录。
project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd) || exit 1
projects=$(dirname -- "$project")
conda_root="$HOME/miniconda3"
sim="$HOME/isaacsim-4.5"
lab="$projects/IsaacLab-2.1.0"
scut="$projects/wheeled-legged_RL"
git_options=(-c http.version=HTTP/1.1 -c http.sslVerify=true -c http.lowSpeedLimit=1 -c http.lowSpeedTime=30)

clone_with() {
    env -u GIT_SSL_NO_VERIFY GIT_TERMINAL_PROMPT=0 git "${git_options[@]}" "$@"
}

prepare_source() {
    local label=$1 target=$2 ref=$3 url=$4 entry=$5 head
    if [[ ! -e "$target" && ! -L "$target" ]]; then
        printf '\n[%s] Clone over HTTPS (HTTP/1.1)\n' "$label"
        if ! clone_with clone --depth 1 --branch "$ref" "$url" "$target"; then
            if [[ ! -e "$target" && ! -L "$target" ]]; then
                printf '[%s] Retry via Ubuntu proxy 127.0.0.1:7890\n' "$label"
                (unset no_proxy NO_PROXY; clone_with -c http.proxy=http://127.0.0.1:7890 clone --depth 1 --branch "$ref" "$url" "$target") || return 1
            else
                printf '[%s] Existing directory preserved: %s\n' "$label" "$target" >&2
                return 1
            fi
        fi
    fi

    if [[ ! -e "$target/.git" || $(git -C "$target" config --get remote.origin.url) != "$url" ]]; then
        printf '[%s] Existing directory is not the expected checkout; preserved: %s\n' "$label" "$target" >&2
        return 1
    fi
    head=$(git -C "$target" rev-parse --verify HEAD) || return 1
    if [[ "$ref" == v* ]] && [[ $(git -C "$target" rev-parse --verify "refs/tags/$ref^{commit}") != "$head" ]]; then
        printf '[%s] HEAD is not %s; checkout left unchanged\n' "$label" "$ref" >&2
        return 1
    fi
    if [[ ! -r "$target/README.md" || ! -r "$target/$entry" ]]; then
        printf '[%s] Missing expected README.md or training entry; checkout left unchanged\n' "$label" >&2
        return 1
    fi
    printf '%s %s\n' "$label" "$head"
}

lab_status=READY
scut_status=READY
# 两个上游在各自的目录下维护训练入口，所以分别核对。
prepare_source 'Isaac Lab' "$lab" v2.1.0 https://github.com/isaac-sim/IsaacLab.git scripts/reinforcement_learning/rsl_rl/train.py || lab_status=NEEDS_DOWNLOAD
prepare_source 'SCUT RL' "$scut" main https://github.com/scutrobotlab/wheeled-legged_RL.git scripts/rsl_rl/train.py || scut_status=NEEDS_DOWNLOAD

printf '\n=== Training preflight ===\n'
printf 'Isaac Lab source: %s\nSCUT RL reference: %s\n' "$lab_status" "$scut_status"
if [[ -r "$sim/VERSION" && -x "$sim/kit/python/bin/python3" ]]; then
    printf 'Isaac Sim build: %s\n' "$(<"$sim/VERSION")"
    "$sim/kit/python/bin/python3" --version
else
    printf 'Isaac Sim build: not found at %s\n' "$sim"
fi
if [[ -x "$conda_root/bin/conda" ]]; then
    "$conda_root/bin/conda" --version
fi
if ! git lfs version 2>/dev/null; then
    printf 'Git LFS: not available (check whether the selected task needs it)\n'
fi
df -h "$projects"
free -h
if ! nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv; then
    printf 'GPU query failed; keep the error above.\n'
fi
printf '=== End training preflight ===\n'
[[ "$lab_status" == READY && "$scut_status" == READY ]]
