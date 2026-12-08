#!/usr/bin/env bash
# @copyright (c) 2022-present Skolkovo Institute of Science and Technology
#                              (Skoltech), Russia. All rights reserved.
#                 2023-2026    Artificial Intelligence Research Institute
#                              (AIRI), Russia. All rights reserved.
#
# NNTile is software framework for fast training of big neural networks on
# distributed-memory heterogeneous systems with GPU acceleration.
#
# @file torch_nntile/tools/ensure_torch_cuda.sh
# NNTile 2.0 file.
#
# @version 2.0.0

# Ensure torch is importable in the current Python (cibuildwheel hooks):
# the CUDA stack for the CUDA wheel (the default), CPU-only torch for the
# simulation wheel (NNTILE_WHEEL_VARIANT=sim, installed from the CPU index
# the job names in TORCH_CUDA_INDEX, without torchvision). Skips reinstall
# when before-all already installed the same stack into this interpreter —
# avoids a second multi-GB download on the runner disk.
set -euo pipefail

variant="${NNTILE_WHEEL_VARIANT:-cuda}"
torch_version="${TORCH_VERSION:-2.9.1}"
torchvision_version="${TORCHVISION_VERSION:-0.24.1}"
case "${variant}" in
    cuda) torch_cuda_index="${TORCH_CUDA_INDEX:-https://download.pytorch.org/whl/cu128}" ;;
    sim) torch_cuda_index="${TORCH_CUDA_INDEX:-https://download.pytorch.org/whl/cpu}" ;;
    *) echo "NNTILE_WHEEL_VARIANT=${variant}: expected cuda or sim" >&2; exit 1 ;;
esac
python="${WHEEL_PYTHON:-python}"

# need_cuda: 1 when the wheel links the CUDA torch, 0 when it must not.
need_cuda=0
[ "${variant}" = "cuda" ] && need_cuda=1
if "${python}" - "${torch_version}" "${need_cuda}" <<'PY'
import sys

try:
    import torch
except ImportError:
    sys.exit(1)
version, need_cuda = sys.argv[1], sys.argv[2] == "1"
if torch.__version__.split("+", 1)[0] != version:
    sys.exit(1)
# The CUDA wheel needs a CUDA build; the simulation wheel is built against
# a CPU build, so that it links no CUDA library of torch.
if need_cuda != bool(torch.version.cuda):
    sys.exit(1)
print(f"torch {torch.__version__} (CUDA {torch.version.cuda}) already present")
PY
then
    exit 0
fi

echo "Installing torch==${torch_version} from ${torch_cuda_index}" >&2
# Fresh cibuildwheel test venvs reinstall ~2.5GB CUDA torch while the
# build tree is still on disk; reclaim cache/tmp before the download.
"${python}" -m pip cache purge 2>/dev/null || true
rm -rf /root/.cache/pip "${TMPDIR:-/tmp}/pip-"* 2>/dev/null || true
# Drop the unrepaired intermediate only. Do NOT remove
# /tmp/cibuildwheel/repaired_wheel: cibuildwheel's test phase still
# pip-installs the repaired artifact from that path (before-test also
# invokes this script).
rm -rf /tmp/cibuildwheel/built_wheel 2>/dev/null || true
# Shared libs are already linked into the repaired wheel; the cmake tree
# is several GB and is the usual disk-full culprit on GHA runners.
if [ -n "${NNTILE_BUILD_DIR:-}" ]; then
    rm -rf "${NNTILE_BUILD_DIR}" 2>/dev/null || true
fi
rm -rf /tmp/nntile-build 2>/dev/null || true
df -h / /tmp 2>/dev/null || df -h / || true
if [ "${variant}" = "sim" ]; then
    # A CUDA torch of the same version would satisfy the pin below and
    # stay; it must go, or the simulation wheel links against it.
    "${python}" -m pip uninstall -y torch torchvision >/dev/null 2>&1 || true
    "${python}" -m pip install --no-cache-dir \
        "torch==${torch_version}" \
        --index-url "${torch_cuda_index}"
else
    "${python}" -m pip install --no-cache-dir \
        "torch==${torch_version}" \
        "torchvision==${torchvision_version}" \
        --index-url "${torch_cuda_index}"
fi
"${python}" -m pip cache purge 2>/dev/null || true
