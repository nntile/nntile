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

NNTile 2.0 has one runtime, **NNHaul**. A device kind is a module: the
tree ships one that executes, CUDA; a kind registers itself or is loaded
from a library (`nnhaul/worker.hh`), and the engine runs whichever kinds a
runtime names. Every tile is chunk-backed. There is no CPU worker kind in
the tree yet, and no torch-native/ATen-on-nntile path.

The tree builds in three shapes:

- with CUDA (the `nnhaul` preset): the CUDA device kind, the CUDA kernels,
  the torch products and the CUDA wheel `torch_nntile-2.0.0`;
- the **core** (the `core` presets), with no CUDA toolkit: no device kind
  is linked; it plans, checks and simulates;
- the **simulation wheel** `torch_nntile-2.0.0+sim`: the torch products
  built over the core, for a machine without CUDA. It replays a workload
  from a cost profile and executes nothing.

Vendor declarations live behind two header families. The public headers
of the two libraries need no CUDA toolkit: a vendor include sits inside a
`NNTILE_USE_CUDA` (nntile) or `NNHAUL_CUDA_BACKEND` (nnhaul) conditional.
The vendor headers themselves, `nntile/cuda.hh` and `nnhaul/cuda.hh`, are
included by CUDA sources only, and `tools/check_vendor_includes.py` (the
invariants job) holds every include of them to its allowlist.

## Environment

- CUDA toolkit with `nvcc` and cuBLAS (none for the core build or the
  simulation wheel).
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

Simulation wheel, against CPU-only torch. Like the local CUDA wheel, it
is not self-contained: keep the build-tree libraries on `LD_LIBRARY_PATH`.

```bash
TORCH_PREFIX=$(python3 -c 'import torch; print(torch.utils.cmake_prefix_path)')
cmake -S . -B build-sim -GNinja -DNNTILE_ENABLE_CUDA=OFF \
  -DCMAKE_PREFIX_PATH="$TORCH_PREFIX" -DTORCH_NNTILE_WHEEL_VERSION=2.0.0+sim
cmake --build build-sim -j --target torch_nntile_wheel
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

- One runtime, NNHaul, and no torch-native code path. A new device kind
  is a worker module, not an engine option.
- Chunked kernels only; one compute worker per process (`ncuda=1`). CUDA
  is the kind that executes today.
- Stock `torch.nn` / HF on `device="nntile"` is out of scope for 2.0;
  use `torch_nntile.nn`.
