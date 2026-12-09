<!--
 @copyright (c) 2022-present Skolkovo Institute of Science and Technology
                              (Skoltech), Russia. All rights reserved.
                2023-2026    Artificial Intelligence Research Institute
                              (AIRI), Russia. All rights reserved.

 NNTile is software framework for fast training of big neural networks on
 distributed-memory heterogeneous systems with GPU acceleration.

 @file CONTRIBUTING.md
 @version 2.0.0
-->

# Contributing to NNTile

NNTile 2.0 has one runtime, NNHaul, and one device kind that executes
today, CUDA. Contributions must keep that contract: no alternate runtime,
no torch-native/ATen-on-nntile family, and chunked kernels only. A new
device kind is a worker module (`nnhaul/worker.hh`), registered or
loaded; the core build and the simulation wheel keep the tree honest
about it, and a change that makes either need a CUDA toolkit is a
regression.

## Build and test

```bash
TORCH_PREFIX=$(python3 -c 'import torch; print(torch.utils.cmake_prefix_path)')
cmake --preset nnhaul -DCMAKE_PREFIX_PATH="$TORCH_PREFIX"
cmake --build --preset nnhaul -j

NNHAUL_CHUNK_SIZE_MB=1 sh tools/run_chunked_suite.sh build-nnhaul
NNHAUL_CHUNK_SIZE_MB=2 sh tools/run_chunked_suite.sh build-nnhaul
```

Every build option is `AUTO` by default, and deduces its value from the
machine and the other options (`docs/build/README.md`).
`NNTILE_ENABLE_CUDA` is the CUDA switch: `AUTO` (the default) builds the
CUDA kind when a CUDA compiler is found, with a toolkit of 12.0 or newer
and cuBLAS (a toolkit found but unfit stops the configure), `ON` requires
one, and `OFF` builds the core, the part of the tree that needs no CUDA
toolkit (the
`core` presets:
`libnnhaul` with no device kind linked, `libnntile` and the test tree;
it plans, checks and simulates). `core.yml` builds and tests it on a
hosted runner.

## Python product

`torch_nntile` exposes `torch_nntile.nn` only. Stock `torch.nn` / HuggingFace
models on `device="nntile"` are out of scope for 2.0.

Two wheels come from the one package: the CUDA wheel, `torch_nntile-2.0.0`,
which runs on a GPU, and the simulation wheel, `torch_nntile-2.0.0+sim`,
built without CUDA against CPU-only torch. It replays a workload from the
cost profile at `NNHAUL_PROFILE_PATH` and executes nothing (in the CUDA
wheel, `init_context(simulate=True)` starts the same simulation);
`torch_nntile.built_with_cuda()` tells the two apart.

```bash
export LD_LIBRARY_PATH="$PWD/build-nnhaul/nntile:$PWD/build-nnhaul/nnhaul:$PWD/build-nnhaul/torch_nntile:${LD_LIBRARY_PATH:-}"
python3 -m pip install build-nnhaul/wheelhouse/torch_nntile-*.whl
python3 torch_nntile/tools/smoke_test_wheel.py
```

`bash torch_nntile/tools/test_wheel.sh torch_nntile` is the wheel workflow's
test: the smoke test, and for a build without CUDA also the sim tests
(`pytest -m "sim and not slow"`), which need no GPU in either build. To run
that selection by hand on the CUDA wheel without a GPU, run that pytest
command with `NNTILE_TEST_MODE=sim` set, as the script does for the
simulation wheel (the script itself stops at the smoke test for a CUDA
wheel): the variable makes the test session's own context simulated.

### Wheel smoke (no GPU; before a release)

`pip install` the wheel in a clean venv, then:

```bash
nntile-executiond --help              # 0, prints the usage line
nntile-executiond                     # 64
python -c "import torch_nntile; assert torch_nntile.is_remote() is False"
```

The remote engine is experimental; see `docs/remote-engine.md`.

## Style

Follow `STYLE_GUIDE.md` and `.clang-format`.

## Compatibility

NNTile 1.x (CPU, macOS, stock-torch-on-nntile) remains at the `1.1.0`
tag. Changes that require those products belong there.
