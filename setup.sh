#!/usr/bin/env bash
# Install into this checkout only. --check never downloads or installs anything.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if (( $# > 1 )) || [[ $# == 1 && $1 != --check ]]; then
    echo "Usage: ./setup.sh [--check]" >&2
    exit 2
fi

(cd assets/robot && sha256sum --check --quiet SHA256SUMS)
echo "Robot files verified."
nvidia-smi -L
python="${ISAAC_PY:-$PWD/.venv/bin/python}"
if [[ ${1:-} != --check ]]; then
    if [[ $python != "$PWD/.venv/bin/python" ]]; then
        echo 'ISAAC_PY 指向外部环境。请按 README 安装项目依赖，再运行 ./setup.sh --check。' >&2
        exit 2
    fi
    command -v uv >/dev/null || { echo "请先安装 uv，见 README。" >&2; exit 1; }
    if [[ ! -x .venv/bin/python ]]; then
        uv venv --python 3.12 --seed .venv
    fi
    source .venv/bin/activate
    "$python" -c 'import sys; assert sys.version_info[:2] == (3, 12), "Requires Python 3.12"'
    lab=build/IsaacLab
    if [[ ! -d $lab ]]; then
        git clone --depth 1 --branch v3.0.0 https://github.com/isaac-sim/IsaacLab.git "$lab"
    fi
    if [[ ! -f $lab/isaaclab.sh || $(git -C "$lab" describe --tags --exact-match HEAD) != v3.0.0 ]]; then
        echo "请确认 $lab 是 Isaac Lab v3.0.0 源码目录。" >&2
        exit 1
    fi
    uv pip install --python "$python" "isaacsim[all,extscache]==6.2.0.0" \
        --extra-index-url https://pypi.nvidia.com --index-strategy unsafe-best-match --prerelease=allow
    uv pip install --python "$python" torch==2.11.0 torchvision==0.26.0 \
        --index-url https://download.pytorch.org/whl/cu130
    (cd "$lab" && ./isaaclab.sh -i)
    uv pip install --python "$python" -r requirements.txt
fi

"$python" - <<'PY'
import sys
from importlib.metadata import version

if sys.version_info[:2] != (3, 12):
    raise SystemExit(f"Expected Python 3.12, got {sys.version}")
import cv2, evdev, fastapi, h5py, numpy, PIL, scipy, torch, uvicorn, websockets, yaml
for package in ("isaacsim", "isaaclab", "isaaclab_physx", "isaaclab_rl", "isaaclab_visualizers", "rsl-rl-lib", "torch"):
    print(f"{package}: {version(package)}")
if not torch.cuda.is_available():
    raise SystemExit("PyTorch cannot access CUDA. Check your NVIDIA driver and PyTorch build.")
print("GPU:", torch.cuda.get_device_name())
print("Ready. Run ./start.sh")
PY
