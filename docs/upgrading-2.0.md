<!--
 @copyright (c) 2026-present Skolkovo Institute of Science and Technology
                              (Skoltech), Russia. All rights reserved.

 NNTile is software framework for fast training of big neural networks on
 distributed-memory heterogeneous systems with GPU acceleration.

 @file docs/upgrading-2.0.md
 @version 2.0.0
-->

<!-- SPDX-License-Identifier: MIT -->
# Upgrading to NNTile 2.0

NNTile 2.0 is a breaking release. There is one backend (NNHaul, CUDA-only),
one CUDA worker per process, and no disk out-of-core path.

## Context / init_context arguments were removed

The CPU-worker count and the disk out-of-core arguments no longer exist:

```cpp
// 1.x
nntile::Context ncpu, ncuda, ooc, ooc_path, ooc_size, verbose, ...;

// 2.0
nntile::Context ncuda, verbose, cpu_cap_bytes, cuda_cap_bytes_each;
```

```python
# 1.x
torch_nntile.init_context(ncpu=0, ncuda=1, ooc_enabled=0, ...)

# 2.0
torch_nntile.init_context(ncuda=1, verbose=0)
```

**Positional calls are the hazard.** The removed leading parameters were
integers, so an old positional call can still compile and silently bind to a
different parameter. For example `Context(2, 1)` used to mean "two (ignored)
CPU workers, one CUDA worker" and now means `ncuda=2, verbose=1`, which is
rejected at runtime. Update call sites to the new signature instead of relying
on the compiler to catch this:

- `Context(ncpu, ncuda, ...)` / `init_context(ncpu, ncuda, ...)`: drop `ncpu`;
  pass `ncuda` as the first argument.
- Drop `ooc`, `ooc_path`, `ooc_size`; disk OOC is gone.
- `init_context` accepts `ncuda`, `verbose`, and the keyword-only
  `cpu_fallback`/`account_id`.

The Python signature no longer accepts `ncpu`/`ooc_*` keywords at all, so
keyword callers get a `TypeError`. C++ keyword-less callers must be audited
manually.

## `cuda_stream()` and `cublas_handle()` moved to `nnhaul/cuda.hh`

`nnhaul/nnhaul.hh` includes no CUDA header: the engine's public header now
builds without the CUDA toolkit. The two accessors a codelet calls inside
its CUDA body keep their names and are declared in `nnhaul/cuda.hh`:

```cpp
// before: one header for the engine and its CUDA accessors
#include <nnhaul/nnhaul.hh>

// now: the engine API, and the vendor accessors where CUDA is compiled in
#include <nnhaul/nnhaul.hh>
#ifdef NNTILE_USE_CUDA
#include <nntile/cuda.hh> // nnhaul/cuda.hh and the kernel-side CUDA helpers
#endif
```

`nnhaul::workspace_ptr()`, `nnhaul::workspace_bytes()` and
`nnhaul::device_index()` stay in `nnhaul/nnhaul.hh`; they return no vendor
type. A caller of `nnhaul::cuda_stream()` or `nnhaul::cublas_handle()` that
does not include `nnhaul/cuda.hh` fails to compile ("`cuda_stream` is not a
member of `nnhaul`"). `tools/check_vendor_includes.py` keeps the vendor
headers inside an explicit allowlist.

## Other removals

- `NNTILE_DISABLED_KERNELS`, kernel-family scopes, and the seven deleted
  families (see `docs/unused-code.md`).
- The logger service and `log_scalar` ops.
- The 1.x distributed runtime and the CPU/macOS backends.
- The `nntile` CUDA-free configure and `USE_CUDA` switch.

The full retained/deleted inventory is in `docs/unused-code.md`.
