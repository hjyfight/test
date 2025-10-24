#!/usr/bin/env bash
set -euo pipefail

# This script bootstraps a Python virtual environment pre-configured
# for running Cascade R-CNN inference with pre-trained weights.
#
# Usage:
#   bash scripts/setup_cascade_rcnn_env.sh [optional/path/to/venv]
#
# Environment variables:
#   PYTHON   - Python interpreter to use (default: python3)
#   TORCH_INDEX_URL - Override default torch index URL
#   TORCH_VERSION   - Pin a specific torch version (default: 2.1.2)
#   TORCHVISION_VERSION - Pin torchvision version (default: 0.16.2)

ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")"/.. && pwd)
DEFAULT_VENV_PATH="$ROOT_DIR/.venv-cascade-rcnn"
VENV_PATH=${1:-$DEFAULT_VENV_PATH}
PYTHON_BIN=${PYTHON:-python3}
TORCH_VERSION=${TORCH_VERSION:-2.1.2}
TORCHVISION_VERSION=${TORCHVISION_VERSION:-0.16.2}
TORCH_INDEX_URL=${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cpu}

printf '\n[Cascade R-CNN] Creating virtual environment at %s\n' "$VENV_PATH"
if [ ! -d "$VENV_PATH" ]; then
  "$PYTHON_BIN" -m venv "$VENV_PATH"
fi

# shellcheck disable=SC1090
source "$VENV_PATH/bin/activate"

printf '\n[Bootstrap] Upgrading pip, setuptools, and wheel...\n'
pip install --upgrade pip setuptools wheel

printf '\n[Bootstrap] Installing PyTorch (%s) and torchvision (%s)...\n' "$TORCH_VERSION" "$TORCHVISION_VERSION"
pip install "torch==${TORCH_VERSION}" "torchvision==${TORCHVISION_VERSION}" --index-url "$TORCH_INDEX_URL"

printf '\n[Bootstrap] Installing OpenMMLab tooling...\n'
pip install --upgrade "openmim>=0.3.9"

if ! command -v mim >/dev/null 2>&1; then
  echo "[Error] The 'mim' CLI was not installed correctly. Aborting." >&2
  exit 1
fi

printf '\n[Bootstrap] Installing mmengine, mmcv, and mmdet with OpenMIM...\n'
mim install "mmengine>=0.10.3" "mmcv>=2.0.1" "mmdet>=3.1.0"

printf '\n[Bootstrap] Installing auxiliary utilities...\n'
pip install --upgrade opencv-python matplotlib tqdm

printf '\nSuccess! Activate the environment with:\n  source "%s/bin/activate"\n' "$VENV_PATH"
printf 'Then run the inference helper script via:\n  python scripts/run_cascade_rcnn_inference.py\n\n'
