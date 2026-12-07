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

NNTile 2.0 is a breaking release. There is one backend (NNHaul), one
compute worker per process (CUDA is the one device kind that executes), and
no disk out-of-core path.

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
  `cpu_fallback`/`simulate`/`account_id`.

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

## Worker kinds: a codelet supports kinds and binds a body for each

A device kind implements the provider interface of `nnhaul/worker.hh`
and registers itself with `nnhaul::register_worker()`, or is loaded from a
library by `NNHAUL_WORKERS`. The CUDA kind is registered by a build that has
it. A runtime's device nodes are described by kind:

```cpp
// before: the CUDA count alone
nnhaul::init(0, ncuda, cpu_cap_bytes, cuda_cap_bytes_each);

// now: the same inventory, by kind (the form above is kept)
nnhaul::Workers workers;
workers.devices.push_back(
    nnhaul::WorkerSpec{nnhaul::kind_cuda, ncuda, cuda_cap_bytes_each, ""});
workers.host_cap_bytes = cpu_cap_bytes;
nnhaul::init(workers);
```

`nntile::Context` takes the same description (`Context(workers, verbose)`;
`Context(ncuda, ...)` is kept). One spec per kind, and at most one real kind
per runtime for now.

A codelet's constructor binds the CPU and the CUDA bodies as before. A
further kind's body is bound by `Codelet::set_body(kind, body)`, and a kind
a build has no bodies for is declared by `Codelet::declare_kind(kind)`:
a simulated runtime checks plans against the kinds a codelet supports, an
executing one against the kinds it has a body for. Bind and declare before
the first `insert()` of a task of the codelet: a task symbol takes its
runnable-node set when it is first seen. In an executing runtime a task
symbol's registration on a node is final, with the body bound at it or with
none, so from the codelet's first registration on a node of a kind until
`nnhaul::shutdown()`, `set_body()` for that kind is refused with an error. A
simulated runtime keeps no body and refuses nothing.

- `nnhaul::Kind` gains `Other`, for any kind beyond the two built-in names.
  A `switch` over it needs the new value or a `default`; the kind's name is
  in `TaskView::kind_name` and from `nnhaul::current_kind_name()`.
- `NodePoolStats` gains `kind`; `nnhaul::kind_of(node)`,
  `nnhaul::is_compute_node(node)` and `nnhaul::set_default_worker(kind,
  node)` are new. Both structs and the enum changed layout: rebuild every
  reader of `nnhaul/test_hooks.hh` and of `Kind`.

## Other removals

- `NNTILE_DISABLED_KERNELS`, kernel-family scopes, and the seven deleted
  families (see `docs/unused-code.md`).
- The logger service and `log_scalar` ops.
- The 1.x distributed runtime and the CPU/macOS backends.
- The 1.x CPU product configure and the `USE_CUDA` switch. (The tree
  builds without a CUDA toolkit again: the `core` presets and
  `NNTILE_ENABLE_CUDA=OFF` build no device kind, and the torch products
  over such a build are the simulation wheel, below.)

## For a machine without a GPU: the simulation wheel

The 1.x CPU wheels executed on the CPU; 2.0 has no wheel that does. The
wheel made for a machine without CUDA is the simulation wheel,
`torch_nntile-2.0.0+sim`, built from the same source without CUDA against
CPU-only torch, and it brings no CUDA package. It records and compiles the
same graphs, and its runtime
plans and times them from the cost profile at `NNHAUL_PROFILE_PATH`
without executing anything: `torch_nntile.simulation_result()` holds the
estimate. The CUDA wheel has the same simulation, started there by
`init_context(simulate=True)`, so a workload can be simulated on either.

The full retained/deleted inventory is in `docs/unused-code.md`.
