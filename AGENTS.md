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
from a library (`nnhaul/worker.hh`), and the engine runs the kinds a
runtime names: for now at most one real kind in a runtime, with kinds
flagged test-only beside it. Every tile is chunk-backed. There is no CPU
worker kind in the tree yet, and no torch-native/ATen-on-nntile path.

The tree builds in three shapes:

- with CUDA (the `nnhaul` preset): the CUDA device kind, the CUDA kernels,
  the torch products and the CUDA wheel `torch_nntile-2.0.0`;
- the **core** (the `core` presets), with no CUDA toolkit: no device kind
  is linked; it plans, checks and simulates;
- the **simulation wheel** `torch_nntile-2.0.0+sim`: the torch products
  built over the core, for a machine without CUDA. It replays a workload
  from a cost profile and executes nothing.

Vendor declarations live behind header guards. The public headers of the
two libraries need no CUDA toolkit, `nntile/cuda.hh` among them: a vendor
include sits inside a `NNTILE_USE_CUDA` (nntile) or `NNHAUL_CUDA_BACKEND`
(nnhaul) conditional. The exception is the engine's `nnhaul/cuda.hh`,
which holds the toolkit's own headers. A source reaches a vendor header,
that one included, only when the source exists for CUDA alone or the
include sits inside a CUDA conditional; `tools/check_vendor_includes.py`
(the invariants job) holds every include of the tree to that rule.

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

Libnntile only (the wheel needs the bridge, and where the machine has an
installed `libtorch_nntile` the wheel at `AUTO` would stop the configure
over the library built here, so the wheel is given `OFF` too):

```bash
cmake -S . -B build -GNinja -DBUILD_LIBTORCH_NNTILE=OFF -DBUILD_TORCH_NNTILE=OFF
cmake --build build -j
```

Every build option defaults to `AUTO`: a switch resolves to `ON` or `OFF`,
a parameter to a value ([build options](docs/build/README.md#build-options)).
`AUTO` builds what
the option's needs allow and says why not otherwise; `ON` with a need
missing stops the configure; `OFF` is honoured, and the options at `AUTO`
that need it follow. Nothing is forced over a value given, and no
environment variable is written into an option's cache entry. `AUTO` is
the default of a plain configure: the `nnhaul` preset and the workflows
pass `ON` for every option a product needs. A new option is declared
with `nntile_option` of `cmake/NNTileOptions.cmake`, with what it needs,
after the options it reads, and with its scenarios in
`tools/test_cmake_options.sh` (the invariants job). The
engine's own suites follow `BUILD_TESTING`: `NNHAUL_BUILD_TESTS` is not an
option of this tree.

Core build, with no CUDA toolkit: `NNTILE_ENABLE_CUDA` builds the CUDA
device kind and kernels (`AUTO`: when a CUDA compiler is found, with a
toolkit of 12.0 or newer and cuBLAS; a toolkit found but unfit stops the
configure), and the `core` preset sets it to `OFF`.

```bash
cmake --preset core
cmake --build --preset core -j
ctest --preset core   # the tier0 and tier1 suites, the ones that need no device
```

Simulation wheel, against CPU-only torch. Like the local CUDA wheel, it
is not self-contained: keep the build-tree libraries on `LD_LIBRARY_PATH`.
Its version is the tree's where none is given: `2.0.0+sim` for a build
without the device kind, `2.0.0` with it.

```bash
TORCH_PREFIX=$(python3 -c 'import torch; print(torch.utils.cmake_prefix_path)')
cmake -S . -B build-sim -GNinja -DNNTILE_ENABLE_CUDA=OFF \
  -DCMAKE_PREFIX_PATH="$TORCH_PREFIX"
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
- A build option of the tree is one cache entry whose default is `AUTO`:
  a switch (`BUILD_LIBNNTILE`, `NNTILE_ENABLE_CUDA`, ...) is `ON` or `OFF`,
  a parameter (`NNHAUL_ROOT`, `TORCH_NNTILE_WHEEL_VERSION`, ...) is a value.
  Both are declared with `nntile_option` of `cmake/NNTileOptions.cmake`: a
  switch with what it needs, a parameter with the code that deduces its
  value at `AUTO` and the code that examines a value given. `AUTO` deduces
  from the options resolved before and from what the machine has. Never
  force one over a value given: the value is honoured, or the configure
  says why it cannot be. A preset or a workflow that builds a product
  passes `ON` for each switch the product needs: a product build that
  loses one stops, it is never built as something else.
- A test plants device memory only through the helpers that join the
  legacy stream (`nnhaul/tests/sync_plant.hh`; `wrap::plant_*` of
  `nntile/tests/nnhaul/harness.hh`), under the device that owns the
  memory. The kernel tests of `nntile/tests/kernel/` are outside the
  rule: they launch on the legacy stream or on blocking streams, which
  wait for it. A synchronous `cudaMemcpy` or `cudaMemset` can return
  before the device holds the bytes, and the engine's non-blocking streams
  do not wait for it: on a shared GPU a later copy reads the bytes from
  before the plant. An asynchronous form on a default stream
  (`cudaMemsetAsync(..., 0)`, or with its stream argument left out, which
  C++ takes as the legacy stream) is such a plant too, joined by a wait of
  the stream it names or of the device; a copy whose kind is
  `cudaMemcpyDeviceToHost` is not, it returns once the copy completed
  (`cudaMemcpyToSymbol` writes a symbol, so it is one whatever kind it
  names).
  `tools/check_sync_plants.py` (the invariants job) holds the tree to the
  helper and the join; which device is current it does not see, nor a
  stream argument that is a macro or a variable.
