<!--
 @copyright (c) 2022-present Skolkovo Institute of Science and Technology
                              (Skoltech), Russia. All rights reserved.
                2023-2026    Artificial Intelligence Research Institute
                              (AIRI), Russia. All rights reserved.

 NNTile is software framework for fast training of big neural networks on
 distributed-memory heterogeneous systems with GPU acceleration.

 @file AGENTS.md
 @version 2.0.0
-->

# NNTile Development Guide

NNTile 2.0 has one runtime, **NNHaul**, and one compute kind, CUDA.
Every tile is chunk-backed; there is no CPU backend, and no
torch-native/ATen-on-nntile path. The tree also builds without a CUDA
toolkit, as the core (see *Build*): no device kind is linked there, and
it plans, checks and simulates.

## Environment

- CUDA toolkit with `nvcc` and cuBLAS (none for the core build).
- PyTorch matching `torch_nntile` (2.9.x), CMake >= 3.24, Ninja, g++.

## Build

```bash
TORCH_PREFIX=$(python3 -c 'import torch; print(torch.utils.cmake_prefix_path)')
cmake --preset nnhaul -DCMAKE_PREFIX_PATH="$TORCH_PREFIX"
cmake --build --preset nnhaul -j
```

Libnntile only:

```bash
cmake -S . -B build -GNinja \
  -DBUILD_LIBTORCH_NNTILE=OFF -DBUILD_TORCH_NNTILE=OFF
cmake --build build -j
```

Core build, with no CUDA toolkit: `NNTILE_ENABLE_CUDA` (ON by default) is
the CUDA switch, and the `core` preset turns it off.

```bash
cmake --preset core
cmake --build --preset core -j
ctest --preset core   # the tier0 and tier1 suites, the ones that need no device
```

## Tests

```bash
cmake -S . -B build -GNinja -DBUILD_TESTING=ON \
  -DBUILD_LIBTORCH_NNTILE=OFF -DBUILD_TORCH_NNTILE=OFF
cmake --build build -j
NNHAUL_CHUNK_SIZE_MB=1 sh tools/run_chunked_suite.sh build
NNHAUL_CHUNK_SIZE_MB=2 sh tools/run_chunked_suite.sh build
```

Both groups run at the requested chunk class; the memory caps apply only to
the nntile group.

## Layout

- `nntile/src/kernel` — raw CPU/CUDA kernels, including chunked entry points
- `nntile/src/nnhaul` — NNHaul codelets and chunk-pointer transport
- `nntile/src/{core,tile,tensor}` and `nntile/src/runtime.cc` — graph stack on NNHaul
- `nnhaul/` — vendored runtime/engine + planner API
- `torch_nntile/` — PrivateUse1 backend, classic `torch_nntile.nn` only

## Rules

- No alternate runtime option and no torch-native code path.
- CUDA and chunked-only; one GPU per process (`ncuda=1`).
- Stock `torch.nn` / HF on `device="nntile"` is out of scope for 2.0;
  use `torch_nntile.nn`.
