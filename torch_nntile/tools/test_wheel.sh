#!/usr/bin/env bash
# @copyright (c) 2022-present Skolkovo Institute of Science and Technology
#                              (Skoltech), Russia. All rights reserved.
#                 2023-2026    Artificial Intelligence Research Institute
#                              (AIRI), Russia. All rights reserved.
#
# NNTile is software framework for fast training of big neural networks on
# distributed-memory heterogeneous systems with GPU acceleration.
#
# @file torch_nntile/tools/test_wheel.sh
# NNTile 2.0 file.
#
# @version 2.0.0

# cibuildwheel's test-command, for both wheels built from this source:
# the smoke test, then, for the simulation wheel, the sim tests against
# the checked-in cost profile. The variant is read from the installed
# wheel, not from a variable: the artifact under test decides.
#
# usage: test_wheel.sh <package directory>   (default: this script's parent)

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
package="${1:-$(cd "${script_dir}/.." && pwd)}"
python="${WHEEL_PYTHON:-python}"

"${python}" "${package}/tools/smoke_test_wheel.py"

if "${python}" -c 'import torch_nntile, sys; sys.exit(0 if torch_nntile.built_with_cuda() else 1)'; then
    # The CUDA wheel's leg stays what it was, the smoke test alone. Its
    # real-mode tests need a GPU, which the hosted wheel job has none of,
    # and the sim selection below is the simulation wheel's leg.
    exit 0
fi

# The simulation wheel links no CUDA library, neither torch's nor the
# toolkit's (the ldd check core.yml makes of the core libraries).
so="$("${python}" -c 'import os, torch_nntile; print(os.path.join(os.path.dirname(torch_nntile.__file__), "_C.so"))')"
deps="$(ldd "${so}")"
for forbidden in libcudart libcublas libcuda; do
    if named="$(printf '%s\n' "${deps}" | grep -m1 "${forbidden}")"; then
        echo "torch_nntile: the simulation wheel's _C.so names ${forbidden}: ${named}" >&2
        exit 1
    fi
done
echo "torch_nntile: the simulation wheel's _C.so names no CUDA library"

# The selection collects every test module, so the summary also counts
# the modules skipped at collection for want of an optional package the
# sim venv does not install (torchvision, diffusers). The sim tests
# themselves need neither.
echo "== the simulation wheel: pytest -m 'sim and not slow' over ${package}/tests"
NNTILE_TEST_MODE=sim "${python}" -m pytest -q -rs -p no:cacheprovider \
    -m "sim and not slow" "${package}/tests"
