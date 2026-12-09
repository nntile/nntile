<!--
@copyright (c) 2026-present Skolkovo Institute of Science and Technology
                            (Skoltech), Russia. All rights reserved.

NNHaul is a task-based dynamic execution engine over N memory nodes:
a virtual planner builds one plan per batch from a drained snapshot,
and a literal executor issues exactly the planned operations on the
lanes of the node inventory.

@file README.md
Repository overview: purpose, architecture, build and installation,
usage, environment knobs, tests, and the documentation index.

@version 2.0.0
-->

<!-- SPDX-License-Identifier: MIT -->

# NNHaul

Task-based dynamic execution engine — a C++17 **chunk-graph
multi-device executor** over k device nodes plus one host node. CUDA is
the device kind this tree has; others register or load (see *Worker
kinds* below).

> NNTile 2.0 pins `ncuda=1` (one CUDA device per process). The multi-device
> executor described below is a standalone NNHaul capability and is not used
> by the NNTile product.

## General purpose

NNHaul executes task graphs on **an inventory of memory nodes**: k
device nodes plus the host. Tasks are submitted in topological order
with an explicit node assignment, and nothing launches at submit —
submission is fast bookkeeping onto a pending chain. When the producer
closes a batch (`signal_graph_end()`), the **LRU lowering planner**
builds ONE plan of exactly four op kinds — `LINK`, `UNLINK`, `COPY`,
`TILE_OP` — over the per-node chunk pools, from a binding-table seed;
the **stateless plan checker** verifies the plan by one full fold
(fault names verbatim, a census on failure, nothing serviced); and the
**literal executor** issues exactly the planned operations on the
lane set — one execution lane per node plus one transfer lane per
connected node pair. `planned == issued` is a run invariant and a
witness in every trace.

Every tile decomposes, by the **one runtime chunk class**, into
`ceil(nbytes / chunk_class_bytes())` whole-class chunks (a runtime
power of two, default 4 MiB, initialized from `NNHAUL_CHUNK_SIZE_MB`); a `COPY` moves exactly its chunk's
occupied span — byte-exact, tail chunks move only their payload.
Residency is the ONE binding table: per node, chunk → (logical chunk,
actual/outdated). When a node's free list runs out the planner evicts
LRU (the victim order is fixed), rescues the last actual
replica of a live tile, and stages two-hop copies through the host
when no direct device channel exists.

Pipelining is depth-2: `signal_graph_end()` issues a batch without
waiting, `join_predecessor()` joins the older of two in-flight
batches, `wait()` is the wholesale barrier. The plan format and the
lane model are summarised above; the trace format is documented in
[docs/traces.md](docs/traces.md).

`nnhaul::cuda_stream()`, `nnhaul::cublas_handle()`,
`nnhaul::workspace_ptr()` and
`nnhaul::device_index()` are valid inside a codelet body and name the
RUNNING node. The first two are declared in `nnhaul/cuda.hh`, the one public
NNHaul header that includes CUDA headers; `nnhaul/nnhaul.hh` needs no CUDA
toolkit. CPU kernels are first-class TILE_OPs on the host node: a
two-body codelet's TILE_OP node selects the body (the host node
dispatches the CPU body, a device node the body bound for the node's
kind). The `Kind` enum is a diagnostic label only. Worker ids ARE node
ids — devices 0..k-1, host k (`nnhaul::host_worker()`); `insert()` with
`worker_unspecified` resolves to the default node of the first kind the
codelet supports that has a node here — cuda, then cpu, then the further
kinds. For a CUDA body that is node 0 unless `set_default_cuda_worker`
changed it; a CPU-only body goes to the host node; a further kind's
default node is moved by `set_default_worker(kind, node)`.
There is no MPI, no distributed layer, no disk spill.

## Use cases

- **The NNTile 2.0 runtime.** NNTile links `libnnhaul` as its only
  backend; the NNTile core/tile/tensor/kernel suites
  and the kernel-vs-wrapper comparisons backed by the core suites run
  on it (the chunked classic-stack kernel decomposition is described in
  [docs/chunk-model.md](docs/chunk-model.md); the NNTile-side
  decomposition is documented in the NNTile backend docs).
- **Training with a VRAM budget.** Under `NNHAUL_LIMIT_CUDA_MEM` the
  planner spills whole class chunks to the host pool and refetches
  them batch by batch — transparently, as planned COPYs.
- **One runtime over several GPUs.** `init(0, k, ...)` with
  `NNHAUL_DEVICES` selects k devices; peer-probed channels carry
  device-to-device COPYs directly, and pairs without a hardware path
  stage through the host.
- **Worker kinds.** A device kind provides device nodes through the
  provider interface of `nnhaul/worker.hh`. The CUDA kind is built in
  when the build has it; `nnhaul::init(const Workers&)` describes the
  device nodes by kind, and `NNHAUL_WORKERS` loads further kinds from
  libraries. One spec per kind, and one real kind per runtime for now
  (a kind flagged `test_only` may join it); devices of different kinds
  exchange tiles through the host. A lane waits the events of its own
  kind: the CUDA kind waits CUDA events only, so in a runtime of two
  kinds every wait it would owe the other kind is a loud refusal,
  never a wrong order. A transfer between two kinds is the planner's
  host staging hop, which takes a free host chunk and neither evicts
  nor grows the host pool: on a fresh runtime, whose host pool starts
  empty, the first such transfer needs `NNHAUL_PREALLOC_CPU_MEM` or an
  earlier `acquire()`, and otherwise ends in the plan-time census
  `pool-exhaustion`.
- **Pipelined batch execution.** `signal_graph_end()` closes and
  issues a batch without waiting, so the next batch's host-side graph
  build overlaps this batch's device work (depth 2).
- **Research substrate for scheduling and eviction policy.** The
  plan / check / execute separation makes every placement decision a
  printable, checkable artifact (`NNHAUL_PLAN_DUMP`); a lane-clock
  simulator over the process-global cost profile predicts makespans
  (`nnhaul::set_duration` / `set_channel_rate` write profile entries);
  `init_simulated()` /
  `NNHAUL_SIMULATE=1` runs a whole program with no device, and
  `nnhaul::simulate::PlanSimulator` prices candidate plans for compilers
  without issuing anything (see [docs/simulation.md](docs/simulation.md));
  and the tracer 1.0
  timeline joins measured against simulated ops
  ([docs/traces.md](docs/traces.md)).

## A minimal example

```cpp
#include <nnhaul/cuda.hh>
#include <nnhaul/nnhaul.hh>

// A codelet carries its kernel bodies; the CUDA body runs on a
// device node's execution lane, where cuda_stream() names that node.
void write_val(void **buffers, void *cl_args) noexcept
{
    auto *v = static_cast<int *>(cl_args);
    auto *buf = static_cast<nnhaul::Buffer *>(buffers[0]);
    cudaMemcpyAsync(buf->get_ptr<int>(), v, sizeof(int),
        cudaMemcpyHostToDevice, nnhaul::cuda_stream());
}

void read_val(void **buffers, void *cl_args) noexcept
{
    auto *out = *static_cast<int **>(cl_args);
    auto *buf = static_cast<nnhaul::Buffer *>(buffers[0]);
    cudaMemcpyAsync(out, buf->get_ptr<int>(), sizeof(int),
        cudaMemcpyDeviceToHost, nnhaul::cuda_stream());
}

int main()
{
    // k = 1 device node (plus the host node); pools sized per the
    // knob precedence below. cl_args are copied at submit.
    nnhaul::init(0, 1, 1u << 20, 0);
    {
        nnhaul::Handle h(sizeof(int) * 1024); // one chunk (<= class)
        h.set_name("demo");
        int val = 42, out = 0;
        int *out_ptr = &out;
        nnhaul::Codelet writer("write_val", nullptr, write_val, nullptr);
        nnhaul::Codelet reader("read_val", nullptr, read_val, nullptr);
        // Submission order is the plan's queue order (topological).
        nnhaul::insert(writer, {{&h, nnhaul::Access::Write}},
            &val, sizeof(val));
        nnhaul::insert(reader, {{&h, nnhaul::Access::Read}},
            &out_ptr, sizeof(out_ptr));
        nnhaul::wait(); // out == 42
    } // Handle dtor retires the tile (it joins pending work first)
    nnhaul::shutdown();
}
```

Host-side reads and writes go through `handle.acquire(access)` — an
RAII `Acquired` pin of the tile's host-node bytes. A read acquire is
LINK plus per-chunk D2H COPYs into the pinned run (no host TILE_OP for a
contiguous gather); a Write acquire publishes through a host-node
TILE_OP at release. A
codelet with only a CPU body runs on the host node's lane
(`worker_unspecified` resolves it there); `NNHAUL_SIGNAL_GRAPH_END`
gates the pipelined close call for embedders. The full API is
documented in Doxygen comments in
[include/nnhaul/nnhaul.hh](include/nnhaul/nnhaul.hh); the CUDA accessors
of a running codelet in [include/nnhaul/cuda.hh](include/nnhaul/cuda.hh).

## Build and installation

Requirements: CMake ≥ 3.18, a C++17 compiler, the CUDA toolkit
(compiler and runtime; none for the build without a device kind, below).

### Building on a CUDA host

```bash
cmake -S . -B build -GNinja
cmake --build build
ctest --test-dir build --output-on-failure
```

The default arch is `sm_75`; pass `-DCMAKE_CUDA_ARCHITECTURES=...` to
target other ones. A container works
too (any image with the toolkit, CMake and Ninja); NNTile supplies
its own images for the parent build.

### Without a CUDA toolkit

```bash
cmake -S . -B build -GNinja -DNNHAUL_ENABLE_CUDA=OFF
cmake --build build
ctest --test-dir build -L "tier0|tier1" --output-on-failure
```

No device kind is linked in that build. It plans, checks and simulates
(`init_simulated()`, `NNHAUL_SIMULATE`); an executing `init()` is
refused until a kind is registered (`register_worker()`) or loaded
(`NNHAUL_WORKERS`). The suites that need a device are not selected: run
the ones that need none by their labels, as the parent tree's `core`
preset does. NNTile's simulation wheel is this build under the torch
products: it plans and times `torch_nntile` workloads from a cost profile
and executes nothing (the parent tree's `docs/build/README.md`).

### Standalone build and install

Prerequisites on `PATH`: `cmake` (≥ 3.18), `ninja`, a C++17 `g++`,
and `nvcc` from a CUDA toolkit (12.x). The build needs a CUDA GPU at
test time only.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo -GNinja
cmake --build build
ctest --test-dir build --output-on-failure   # the C++ and Python suites
cmake --install build --prefix /opt/nnhaul   # or --prefix /usr/local
```

If the toolkit or compilers are not on `PATH`, point CMake at them
(adjust to your installation):

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo -GNinja \
    -DCMAKE_CXX_COMPILER=/usr/bin/g++ \
    -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
    -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++ \
    -DCUDAToolkit_ROOT=/usr/local/cuda \
```

The GPU architecture defaults to `sm_75`: `CMAKE_CUDA_ARCHITECTURES` is
`AUTO` (the default) and takes `75` where the directory enables the CUDA
language; pass `-DCMAKE_CUDA_ARCHITECTURES=<list>` for other devices. The
chunk class is a RUNTIME value, read on first use from
`NNHAUL_CHUNK_SIZE_MB` (a power of two, default 4); the configure-time
option `-DNNHAUL_DEFAULT_CHUNK_SIZE_MB` fixes only the default. At `AUTO`
it is 4, the engine's own; a value given must be a power of two, up to
2^30 MiB.

Every option of the directory is one cache entry whose default is `AUTO`
(the options module is `cmake/NNTileOptions.cmake`, in the parent tree,
and the directory takes it from there). Four are switches, `ON` or `OFF`:
`NNHAUL_ENABLE_CUDA`, `NNHAUL_BUILD_TESTS`, `NNHAUL_INSTALL` and
`NNHAUL_BUILD_EXAMPLES`. Configured on its own, `AUTO` builds the CUDA
kind when a CUDA compiler is found, and the suites, their example
planner and the install rules; the configure prints one line per option.
`ON` with a need missing stops the configure and names it, and `OFF` is
honoured: the build without a device kind, above, needs no other flag.
The kind needs cuBLAS, and where none is found the configure stops: a
toolkit without it, and none in the pip `nvidia-*` packages either. Those
are linked from where their paths are set, by the parent tree's rule
(`cmake/NNTilePreferPipCuda.cmake`): its options, the four `NVIDIA_*`
paths and `NNTILE_CUDA_FROM_PIP` (the parent tree's
`docs/build/README.md`), are the directory's only where it builds the
kind, and only with CMake 3.24 and newer. No version of the toolkit is
asked here (the NNTile tree asks 12.0 or newer).
Three other parameters: `CMAKE_CUDA_ARCHITECTURES` and
`NNHAUL_DEFAULT_CHUNK_SIZE_MB`, as above, and `NNHAUL_LIBRARY_TYPE`,
below; the first is an option only where the directory enables the CUDA
language.

A standalone install delivers `libnnhaul.a`: `NNHAUL_LIBRARY_TYPE` is
`AUTO` (a static archive), `STATIC` or `SHARED`. The copy embedded in
NNTile is shared (`libnnhaul.so`) so both libraries carry one engine.
It ships the headers under `include/nnhaul/` and a CMake package under
`lib/cmake/nnhaul/`
(`nnhaulConfig.cmake`, exported target `nnhaul::nnhaul`).

### Consuming an installed NNHaul

```cmake
cmake_minimum_required(VERSION 3.18)
project(myapp LANGUAGES CXX)
find_package(nnhaul 2.0 REQUIRED)   # -DCMAKE_PREFIX_PATH=/opt/nnhaul
add_executable(myapp myapp.cc)
target_link_libraries(myapp PRIVATE nnhaul::nnhaul)
```

`find_package(nnhaul)` re-finds Threads and the CUDA toolkit,
so the consumer needs no CUDA language enabled and no manual include
paths.

### Building NNHaul as a subproject

The same CMakeLists works through `add_subdirectory` / FetchContent. It
includes the options module from the tree it sits in
(`../cmake/NNTileOptions.cmake`, as the directory is laid out in the
NNTile tree): a parent adds the directory from there, not a copy of
`nnhaul/` alone. At `AUTO`, the default of every switch, a subproject adds
no test suite, no install rule and no example planner to the parent's
build, and the CUDA device kind only where the parent enabled the CUDA
language:

```cmake
# Parent CMakeLists.txt (enable CUDA for the device kind,
# e.g. project(... LANGUAGES CUDA CXX))
add_subdirectory(nnhaul)                 # the nnhaul::nnhaul target only
target_link_libraries(myapp PRIVATE nnhaul::nnhaul)
```

Any switch can be asked for on the command line
(`-DNNHAUL_BUILD_TESTS=ON`, `-DNNHAUL_INSTALL=ON`,
`-DNNHAUL_BUILD_EXAMPLES=ON`, which needs the suites;
`-DNNHAUL_ENABLE_CUDA=ON`, and a CUDA compiler is looked for where the
parent has not enabled the language)
or given by the parent as a variable before `add_subdirectory`
(`set(NNHAUL_BUILD_TESTS ON)`). The library is a static archive unless
`-DNNHAUL_LIBRARY_TYPE=SHARED`.

Given `ON` where the parent enabled no CUDA language, the directory
enables it, with the architecture list of its own (`75`). CMake reads a
language's settings from the directory that enabled it, so the parent's
own CUDA sources do not compile there: a parent with CUDA sources of its
own enables the language in its top-level directory.

To configure the directory on its own, from the NNTile checkout
(`nnhaul/` takes the options module from the `cmake/` beside it):

```bash
cmake -S nnhaul -B build-nnhaul -GNinja
cmake --build build-nnhaul
```

The build-tree alias is `nnhaul::nnhaul`; the plain target name
`nnhaul` is also visible.

### Using NNHaul from NNTile

NNHaul is vendored in the NNTile repository as `nnhaul/` and is the
default backend there: `cmake --preset nnhaul`. For a standalone NNTile
build against a separate NNHaul tree, configure that NNHaul tree with
`-DNNHAUL_LIBRARY_TYPE=SHARED` and point `NNHAUL_ROOT` at its build
directory or install prefix, on the command line
(`-DNNHAUL_ROOT=<dir>`) or in the environment; at `AUTO` the option is
the environment's where it is set, and nothing, the in-tree engine,
elsewhere; a static `libnnhaul.a` is refused because it would give
consumers a second engine. When the in-tree subproject is used, NNTile's
`$<BUILD_INTERFACE:nnhaul>` link resolves to the subproject target
directly.

## The plan and the pools

Placement is a planning act, not a runtime reaction. At close, the
planner walks the batch's tasks in submit order and, per operand
chunk, ensures a binding with ACTUAL data on the task's node — a COPY
from the lowest-NodeId actual source when the binding is outdated,
host-staged in two hops when no direct channel exists, a bare LINK
for a Write. Eviction on an exhausted free list is LRU by last
planned touch (the order is fixed), with a data-survival rescue (the
last actual replica of a live tile never dies bare), dying-victim
frees (dead tiles freed at their last use), and slack-gated early
refetch fires (the batch's own prefetch COPYs). Pool exhaustion is a
plan-time census fault, never serviced.

Every pool follows the **memory manager pool rule**: it starts EMPTY
(no preallocated memory without an explicit ask) and grows during the
compilation phase — through the two-phase ladder below, so a chunk's
address is stable for the run's life and a multi-chunk acquire or
driver copy stays inside one allocation — until a wall: its soft limit (`NNHAUL_LIMIT_CUDA_MEM` /
`NNHAUL_LIMIT_CPU_MEM`, or the `init()` cap arguments) reached, or
the wall of the NON-ALLOCABLE mode (below). **Growth acts follow the
two-phase ladder**: every allocation event tries TILE-WISE first (one
allocation for the whole demanding tile, contiguous by construction)
and falls back to single chunks for that event only on failure —
success by either path stays allocable and tile-wise is tried again
next time; a failed SINGLE-chunk allocation flips the pool
non-allocable permanently (allocations off). A pool under a soft
limit takes the remaining budget as one more ladder event. All growth
happens at planning time; nothing is freed until the very end; the
steady run allocates nothing. Growth is a compilation-phase act
only; the run phase executes the plan as ordered. Per-device fixed
workspaces (the GEMM gather/scatter workspace via
`nnhaul::workspace_ptr()`, the cuBLAS workspace, copy descriptors)
are allocated at init beside the pools and never count against the
limit. Dependencies
and events are DERIVED (the owed derivation plus an event registry),
never plan fields; the engine never polls an event — completion is
the queue-close barrier over all lanes.

Timing is a fact, never an input: load duration-model entries
(`nnhaul::set_duration`, `nnhaul::set_channel_rate` write the global
profile) and the lane-clock simulator predicts the plan's makespan
(`simulate_makespan` in the diagnostics); the same folded owed
sets the executor issues drive both sides. The old `insert(...,
sim=true)` replay queue is deleted machinery and fails loudly.

### Environment knobs

Read once at `init()` unless noted. A malformed value is loud: a warning
plus a documented fallback where one exists, otherwise a thrown error at
init or at first use (never a silent substitution).

- `NNHAUL_DEVICES` — the CUDA ordinals behind device NodeIds 0..k-1
  (default: ordinals 0..k-1 ascending). A list naming a different
  count than `init()`'s k is a loud init error, and so is an inventory
  of several kinds: the list names the devices of one kind, and such
  an inventory has no single list to apply it to.
- `NNHAUL_LIMIT_CUDA_MEM` — per-device arena SOFT LIMIT in MiB (the
  pool rule: pools start empty and grow on demand — TILE-SIZED acts,
  one chunk at a time as the fallback — until this soft limit or a
  failed one-chunk act; after that wall the pool is a fixed budget,
  never another growth attempt). When set it wins absolutely;
  garbage, non-positive, and impossibly large values throw at init.
  Unset (and no `init()` cap argument): unlimited — the wall is the
  first failed `cudaMalloc`, and the engine sticks to whatever it
  accumulated.
- `NNHAUL_LIMIT_CPU_MEM` — the host (CPU-RAM) pool's SOFT LIMIT in
  MiB. Precedence: this knob, else the `init()` `cpu_cap_bytes`
  argument, else unlimited. A malformed or negative value warns once
  and falls back to 4096 MiB; `0` is one block.
- `NNHAUL_PREALLOC_CUDA_MEM` / `NNHAUL_PREALLOC_CPU_MEM` — explicit
  PREALLOCATION head starts in MiB (per device / for the host pool):
  that much is allocated at INIT, each CHECKED against its limit (a
  head start above the limit is a loud init error, never clamped).
  NO preallocation by default (the rule); the growth episode still runs
  at the first demand, past the head start, to the wall.
- `NNHAUL_WORKERS` — `:`-separated libraries, each exporting
  `nnhaul_worker_api_version()` and `nnhaul_create_worker()` (the
  provider interface of `nnhaul/worker.hh`), loaded once per process
  by `init(const Workers&)` in execute mode. A library that fails the
  API-version or the engine-identity check (the planner loader's
  checks) is a loud init error. A simulated inventory needs names,
  not libraries.
- `NNHAUL_SIMULATE` — `1` starts the whole runtime in simulate-only
  mode. `NNHAUL_SIM_PEERS` (`all` / `none` / `a>b,c>d`) selects the virtual
  peer matrix for that path (see `docs/simulation.md`).
- `NNHAUL_PROFILE_PATH` — profiling is always on and persists to
  `$HOME/.nnhaul`; a path selects another file. The file is loaded at init
  and saved at shutdown (a simulate-only run saves only if the user edited
  it). The profile is the simulator's only cost source; an unmodeled op has
  mean 0 and infinite rmse.
- `NNHAUL_WORKSPACE_MB` — the per-device GEMM gather/scatter
  workspace (default 1024), allocated at init outside the chunk
  pools.
- `NNHAUL_CUBLAS_WORKSPACE_MB` — per-device cuBLAS workspace (default
  8; negative means no workspace; clamped to 4 GiB; a non-integer warns
  once and falls back to 8).
- `NNHAUL_EVENT_POOL` — exact per-device event provision (unset uses the
  formula: pow2ceil(2 * max outstanding per device), floored at 1024).

- `NNHAUL_CHUNK_SIZE_MB` — the RUNTIME chunk class (see the build
  section); a power of two, default 4. Initialized on first use by
  nnhaul; a malformed value is a loud configuration fault.
- `NNHAUL_TRACE` — the measured trace (see
  [docs/traces.md](docs/traces.md)): unset or `0` = off (the
  default); `1` dumps `nnhaul-trace.json` at `shutdown()`; any other
  non-empty value is the dump path verbatim. Mid-run dumps:
  `nnhaul::trace_dump(path)`.
- Diagnostics: `NNHAUL_PLAN_DUMP` (print every op of the named plan
  sequences at queue close — the placement analysis reads it
  offline), `NNHAUL_SYMBOL_TRACE`, `NNHAUL_GATE_TRACE`,
  `NNHAUL_ISSUE_BREAKDOWN`, `NNHAUL_ALLOC_TRACE`.
- RETIRED — a set knob warns once and is ignored: `NNHAUL_CHUNK_SIZES`,
  `NNHAUL_CHUNK_POLICY`, `NNHAUL_CHUNK_MIN_COUNT` (the chunk class is a
  runtime value read from `NNHAUL_CHUNK_SIZE_MB`),
  `NNHAUL_PLAN_CHECK` (one check, always full), `NNHAUL_BATCH_FENCE`,
  and — deleted machinery of the previous single-GPU engine —
  `NNHAUL_OFFLOAD_POLICY` and `NNHAUL_LAUNCH_AHEAD`.
  (`NNHAUL_CHUNK_TILES` is NOT an NNHaul knob: it is NNTile's
  tile-handle gate in `nntile/include/nntile/nnhaul/chunk_gate.hh`, where `=0` is
  rejected because this backend has no unchunked tiles.)

## Tracing

`NNHAUL_TRACE` records the run as one swimlane per lane of the node
inventory — `exec(node)` per node, `chan(a,b)` per connected ordered
pair — as Chrome Trace Event JSON (`format_version` 1) that loads
as-is into Perfetto (ui.perfetto.dev) and `chrome://tracing`, with
the plan witness (`planned == issued`) in the metadata. The lanes,
the format, the issue-tile clocks (what the timestamps mean — and
what they do not), the overhead (one host clock read
per instrumented op, zero CUDA API), and the analyzer and viewers are
documented in [docs/traces.md](docs/traces.md); a worked example sits
in [docs/examples/](docs/examples/).

## Tests

`ctest` in this repository runs the runtime suite — C++ tests and two
Python tests: the unit suites over the plan-engine types — host
pool, binding table (including a 10k-transition churn against a
reference fold), plan checker (the full fault table), dependency, the
timing pass (hand-derived lane arithmetic), the tracer, the executor
over real CUDA lanes (including per-COPY realization scenarios compared
byte-for-byte), the LRU planner —
the engine suites (end-to-end smoke, depth-2 pipelining with the loud
third-batch abort, cross-batch survival/rescue round-trips, queue
admission, versioning, cap precedence, env-knob robustness, sgemm,
cpu_gpu_copy), and the trace pipeline (knob lifecycle, lane coverage
under pool pressure, plus two Python tests: the analyzer's numbers on
a hand-computed fixture and an end-to-end traced run cross-checked
against its sidecar). Multi-device and backend-conformance cases run
on real devices and skip loudly without them. When a `python3`
interpreter is not found, the two Python tests are not registered.

Tests that exercise NNTile on top of NNHaul — kernel-versus-wrapper
comparisons against the chunked classic stack — live in the NNTile tree
(`nntile/tests/nnhaul/`), not here. NNHaul's own suite has no NNTile
dependency.

## Documentation

- [docs/chunk-model.md](docs/chunk-model.md) — the chunk model: one
  chunk class, tile decomposition, tails, and what a codelet receives.
- [docs/planner-api.md](docs/planner-api.md) — the public planner
  interface and the example planner (`NNHAUL_PLANNER`).
- [docs/simulation.md](docs/simulation.md) — plan simulation: the cost
  profile, whole-program mode, the `PlanSimulator`, and replaying a
  workload from a harvested profile.
- [docs/traces.md](docs/traces.md) — the trace manual: lanes, format,
  enabling, clocks, overhead, analyzer and viewers.
- [docs/examples/](docs/examples/) — a worked trace and its offline
  HTML report.

## Versioning

Every file header carries the release version in its `@version` tag, and
`project(nnhaul VERSION ...)` in `CMakeLists.txt` is the single source of
truth for it. Versioning follows semver: major for incompatible API
changes, minor for features, patch for fixes. A release updates the tag in
all files, `project(VERSION)`, and the `find_package` minimum when the
major version changes; the change lands as one commit tagged `vX.Y.Z`.

## Copyright

Copyright (c) 2026-present Skolkovo Institute of Science and
Technology (Skoltech), Russia. All rights reserved.

NNHaul is released under the MIT license; see [LICENSE](LICENSE).
