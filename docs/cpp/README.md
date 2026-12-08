<!--
 @copyright (c) 2022-present Skolkovo Institute of Science and Technology
                              (Skoltech), Russia. All rights reserved.
                2023-2026    Artificial Intelligence Research Institute
                              (AIRI), Russia. All rights reserved.

 NNTile is software framework for fast training of big neural networks on
 distributed-memory heterogeneous systems with GPU acceleration.

 @file docs/cpp/README.md
 @version 2.0.0
-->

# C++ implementation overview

NNTile 2.0 has one backend, NNHaul, and one kernel layout, chunk-addressable.

## Layers

### kernel

**Namespace:** `nntile::kernel`

Raw CPU/CUDA kernels. Every active kernel family (62) has a dedicated
one-launch chunked entry. No family uses a chunk-aware piecewise driver; the
driver mode remains only as a CPU-reference path (see
`docs/chunked-tiles.md`).

CPU kernels are **contiguous-only** (`void cpu(...)` taking plain pointers).
They are kept in the source tree as reference implementations for the kernel
A/B tests. NNHaul's host lane exists, but the NNTile product submits no CPU
compute codelets. The reference kernels stay because a future NNHaul release
is expected to enable CPU workers, and chunked CPU kernels are planned for
that future enablement; none exist yet.

A build without a CUDA toolkit (`NNTILE_ENABLE_CUDA=OFF`) compiles the CPU
kernels and the whole graph stack: every CUDA half sits behind its
library's switch, `NNTILE_USE_CUDA` (nntile) or `NNHAUL_CUDA_BACKEND`
(nnhaul), and a source reaches a vendor header, the engine's
`nnhaul/cuda.hh` included, only when it exists for CUDA alone or the
include sits inside a conditional on one of them.
`tools/check_vendor_includes.py` keeps it so.

### nnhaul

**Namespace:** `nntile::nnhaul`

NNHaul codelets wrapping the chunked kernel entry points, plus the chunk
pointer transport. Every tile is chunk-backed. `libnntile` links the shared
`libnnhaul` runtime.

### core / tile / tensor / runtime

`core` submits one codelet for a tile; `tile` lowers tensor operations to
tile operations; `tensor` records the autograd-facing graph; `runtime`
executes compiled tile graphs on NNHaul, or simulates them when the runtime
is simulate-only (`NNHAUL_SIMULATE`, `nntile::simulation_result()`), which
is also what a build without a device kind can do.

There is no separate codelet runtime layer in NNTile 2.0.

## Libraries

- `libnnhaul.so` — runtime engine, with the CUDA device kind or without
  one (the core build)
- `libnntile.so` — kernel → NNHaul → core → tile → tensor → runtime
- `libtorch_nntile.so` — PrivateUse1 bridge and classic models

See [../backends.md](../backends.md) and [../graph.md](../graph.md).
