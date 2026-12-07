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

NNTile 2.0 is CUDA-only and NNHaul-only. Contributions must keep that
contract: no alternate runtime, no CPU backend, no torch-native/ATen-on-nntile
family, and chunked kernels only.

## Build and test

```bash
TORCH_PREFIX=$(python3 -c 'import torch; print(torch.utils.cmake_prefix_path)')
cmake --preset nnhaul -DCMAKE_PREFIX_PATH="$TORCH_PREFIX"
cmake --build --preset nnhaul -j

NNHAUL_CHUNK_SIZE_MB=1 sh tools/run_chunked_suite.sh build-nnhaul
NNHAUL_CHUNK_SIZE_MB=2 sh tools/run_chunked_suite.sh build-nnhaul
```

`NNTILE_ENABLE_CUDA` (ON by default) is the CUDA switch. OFF builds the
core, the part of the tree that needs no CUDA toolkit (the `core` presets:
`libnnhaul` with no device kind linked, `libnntile` and the test tree; it
plans, checks and simulates, and executes no device codelet). `core.yml`
builds and tests it on a hosted runner.

## Python product

`torch_nntile` exposes `torch_nntile.nn` only. Stock `torch.nn` / HuggingFace
models on `device="nntile"` are out of scope for 2.0.

```bash
export LD_LIBRARY_PATH="$PWD/build-nnhaul/nntile:$PWD/build-nnhaul/nnhaul:$PWD/build-nnhaul/torch_nntile:${LD_LIBRARY_PATH:-}"
python3 -m pip install build-nnhaul/wheelhouse/torch_nntile-*.whl
python3 torch_nntile/tools/smoke_test_wheel.py
```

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
