<!--
 @copyright (c) 2022-present Skolkovo Institute of Science and Technology
                              (Skoltech), Russia. All rights reserved.
                2023-2026    Artificial Intelligence Research Institute
                              (AIRI), Russia. All rights reserved.

 NNTile is software framework for fast training of big neural networks on
 distributed-memory heterogeneous systems with GPU acceleration.

 @file docs/backends.md
 @version 2.0.0
-->

<!-- SPDX-License-Identifier: MIT -->
# Backend: NNHaul (NNTile 2.0)

NNTile 2.0 has one execution backend: **NNHaul**. There is no second runtime
and no CPU backend. The optional out-of-process `nntile-executiond` (see
`docs/unused-code.md`) runs this same backend on another host; it is a
transport, not a second backend.

| Property | Value |
|---|---|
| Runtime | NNHaul, in-tree `nnhaul/` or `NNHAUL_ROOT` |
| Device | one CUDA GPU per process (`ncuda=1`) |
| Tile memory | every tile is chunk-backed |
| Kernels | CUDA: chunk-addressable entry points; CPU: contiguous reference kernels |
| torch_nntile | classic `torch_nntile.nn` kernels and models |
| Stock `torch.nn` / HF on `device="nntile"` | not supported |
| CPU / macOS | not supported |
| Flash SDPA | not built |

## Build

```bash
TORCH_PREFIX=$(python3 -c 'import torch; print(torch.utils.cmake_prefix_path)')
cmake --preset nnhaul -DCMAKE_PREFIX_PATH="$TORCH_PREFIX"
cmake --build --preset nnhaul -j

# both groups at the requested chunk class; nntile tests also get the caps
sh tools/run_chunked_suite.sh build-nnhaul
```

Configure always enables CUDA; a CUDA-free build is a hard error.
There is no backend-selection option.

In this product `libnntile.so` links a shared `libnnhaul.so` (installed beside
it, found through `$ORIGIN`), so a consumer that links both sees one engine
instance. A standalone NNHaul build still produces a static archive.

`NNHAUL_ROOT=<prefix-or-build-dir>` links an external NNHaul instead of the
vendored `nnhaul/` subproject. That external tree must be built with
`-DNNHAUL_LIBRARY_TYPE=SHARED`; a static archive is refused. The resulting
nntile install still `find_dependency(nnhaul)`: keep that external prefix on
`CMAKE_PREFIX_PATH` for consumers, or install nntile with the in-tree nnhaul
for a self-contained prefix.

When configuring the test tree against an installed prefix, put it on
`CMAKE_PREFIX_PATH`. `NNTILE_PREFIX` (and `TORCH_NNTILE_PREFIX` for the
bridge) also work: the top-level CMake appends both to `CMAKE_PREFIX_PATH`
and uses them as `find_package` hints. The tests-only tree adopts the
installed library's CUDA configuration.

## Planner

The lowering planner is replaceable through the public NNHaul planner API
(`nnhaul/docs/planner-api.md`, `NNHAUL_PLANNER`). The in-tree LRU planner is
the default implementation.
