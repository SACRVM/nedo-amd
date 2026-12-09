#!/usr/bin/env bash
# Sets up NeDO on an AMD GPU (ROCm): a Python venv with AMD's ROCm SDK and PyTorch wheels,
# and AMD's ROCm port of NVIDIA Warp built from source for your GPU architecture.
# Tested on a Radeon RX 9070 XT (gfx1201) under Linux. Other RDNA/CDNA archs are untested.
#
# Usage (from the repository root):  GFX=gfx1201 amd/setup-rocm.sh
# Needs: uv (https://docs.astral.sh/uv/), git, a C++ compiler (g++), and an amdgpu kernel driver.
# The system ROCm install is not used: the SDK comes from AMD's pip index into the venv.
set -euo pipefail

GFX="${GFX:-gfx1201}"
WARP_BRANCH="${WARP_BRANCH:-release/1.16.1.amd0}"
INDEX="https://stable.repo.amd.com/rocm/whl-next/"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORK="${WORK:-$ROOT/../nedo-rocm-work}"

mkdir -p "$WORK"
uv venv --python 3.12 "$WORK/venv"
export VIRTUAL_ENV="$WORK/venv"
PY="$WORK/venv/bin/python"

# ROCm SDK, PyTorch and Triton for ROCm from AMD's index; the per-arch packages carry the GPU code.
# Versions are pinned to the tested set: unpinned, the resolver can pick placeholder packages.
ROCM_VER="${ROCM_VER:-10.2.0}"
TORCH_VER="${TORCH_VER:-2.15.0+rocm10.2.0}"
uv pip install --index "$INDEX" --default-index https://pypi.org/simple \
  "rocm[devel,libraries]==$ROCM_VER" "rocm-sdk-device-$GFX==$ROCM_VER" \
  "torch==$TORCH_VER" "amd-torch-device-$GFX==$TORCH_VER"
uv pip install numpy scipy pyyaml trimesh pyvista imageio-ffmpeg

# AMD's ROCm port of Warp, built for this architecture (about 4 minutes).
if [ ! -d "$WORK/rocm-warp" ]; then
  git clone --branch "$WARP_BRANCH" https://github.com/ROCm/warp.git "$WORK/rocm-warp"
fi
# Always build against the SDK in the venv, never a system ROCm (a set ROCM_PATH would win otherwise).
SDK_ROOT="$("$WORK/venv/bin/rocm-sdk" path --root)"
(cd "$WORK/rocm-warp" && ROCM_PATH="$SDK_ROOT" "$PY" build_lib.py --hip-arch "$GFX" --rocm-path "$SDK_ROOT" && uv pip install -e .)

"$PY" - <<'PY'
import torch, warp as wp
wp.init()
print("torch", torch.__version__, "hip", torch.version.hip, "gpu", torch.cuda.is_available())
print("warp", wp.config.version, "devices", [str(d) for d in wp.get_devices()])
PY
echo "Done. Activate with: source $WORK/venv/bin/activate"
