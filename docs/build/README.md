<!--
 @copyright (c) 2022-present Skolkovo Institute of Science and Technology
                              (Skoltech), Russia. All rights reserved.
                2023-2026    Artificial Intelligence Research Institute
                              (AIRI), Russia. All rights reserved.

 NNTile is software framework for fast training of big neural networks on
 distributed-memory heterogeneous systems with GPU acceleration.

 @file docs/build/README.md
 @version 2.0.0
-->

# Building NNTile 2.0

NNTile 2.0 is NNHaul-only and chunked-only: CUDA is the one device kind
that executes. There is no product that executes on a CPU, and no macOS
product. The tree builds without a CUDA toolkit in two shapes: the core
(see *Core build*), which plans, checks and simulates, and the simulation
wheel built over it.

## Requirements

- CMake >= 3.24, Ninja, a C++17 compiler
- CUDA toolkit with `nvcc` and cuBLAS (not for the core build or the
  simulation wheel)
- LibTorch (PyTorch) when building `torch_nntile`: a CUDA build for the
  CUDA wheel, a CPU build for the simulation wheel
- Python 3.12 for the wheel

## Product build

```bash
TORCH_PREFIX=$(python3 -c 'import torch; print(torch.utils.cmake_prefix_path)')
cmake --preset nnhaul -DCMAKE_PREFIX_PATH="$TORCH_PREFIX"
cmake --build --preset nnhaul -j
```

This produces `libnnhaul.so`, `libnntile.so`, `libtorch_nntile.so`, and a
local `torch_nntile-2.0.0` wheel under `build-nnhaul/wheelhouse`.

With `NNTILE_ENABLE_CUDA` ON (the default) and no toolkit found, the
configure stops and names the switch.

## Core build (no CUDA toolkit)

```bash
cmake --preset core
cmake --build --preset core -j
ctest --preset core
```

The `core` preset sets `NNTILE_ENABLE_CUDA=OFF` and builds no torch
product: `libnnhaul` and `libnntile` with no CUDA library, and the test
tree. Such a build plans, checks and simulates: no device kind is
linked, until one is registered or loaded. `ctest --preset core` runs
the tier0 and tier1 suites, the tests that need no device.

## Simulation wheel (no CUDA toolkit)

The torch products over the core, against CPU-only torch: the same
`torch_nntile` package, as the wheel `torch_nntile-2.0.0+sim`. It replays a
workload from a cost profile and executes nothing.

```bash
TORCH_PREFIX=$(python3 -c 'import torch; print(torch.utils.cmake_prefix_path)')
cmake -S . -B build-sim -GNinja -DNNTILE_ENABLE_CUDA=OFF \
  -DCMAKE_PREFIX_PATH="$TORCH_PREFIX" -DTORCH_NNTILE_WHEEL_VERSION=2.0.0+sim
cmake --build build-sim -j --target torch_nntile_wheel
```

The wheel workflow builds it on a hosted runner with
`NNTILE_WHEEL_VARIANT=sim` (`torch_nntile/tools/build_wheel_deps.sh`) and
tests it there with `torch_nntile/tools/test_wheel.sh`. Like the local
CUDA wheel below, the local one is not self-contained.

## Libnntile only

```bash
cmake -S . -B build -GNinja \
  -DBUILD_LIBTORCH_NNTILE=OFF -DBUILD_TORCH_NNTILE=OFF
cmake --build build -j
```

## Tests

```bash
cmake -S . -B build -GNinja -DBUILD_TESTING=ON \
  -DBUILD_LIBTORCH_NNTILE=OFF -DBUILD_TORCH_NNTILE=OFF
cmake --build build -j
NNHAUL_CHUNK_SIZE_MB=1 sh tools/run_chunked_suite.sh build
NNHAUL_CHUNK_SIZE_MB=2 sh tools/run_chunked_suite.sh build
```

Both the engine and nntile groups run at the requested chunk class; the
memory caps apply only to the nntile group.

## Tests-only build against an installed prefix

```bash
cmake -S . -B build-tests -GNinja -DBUILD_TESTING=ON \
  -DBUILD_LIBNNTILE=OFF -DBUILD_LIBTORCH_NNTILE=OFF -DBUILD_TORCH_NNTILE=OFF \
  -DCMAKE_PREFIX_PATH=/path/to/nntile/install
cmake --build build-tests -j
ctest --test-dir build-tests
```

The test tree links the installed libnntile and adopts its CUDA toolkit.

## Wheel

`cmake --build build-nnhaul` builds a local wheel. By default it is not
self-contained: keep the build-tree libraries on `LD_LIBRARY_PATH`, or build
with `-DTORCH_NNTILE_WHEEL_REPAIR=ON` to bundle them (requires `auditwheel`).

## Docker

```bash
docker build -t nntile:2.0 .
docker run --gpus all -it --rm nntile:2.0
```

The image ships the toolchain and Python environment but does not build
NNTile; mount the repository and configure inside it, for example
`docker run --gpus all -v "$PWD":/workspace/nntile -w /workspace/nntile ...`
followed by the usual `cmake -S . -B build ...`.
