<!--
@copyright (c) 2026-present Skolkovo Institute of Science and Technology
                            (Skoltech), Russia. All rights reserved.

NNHaul is a task-based dynamic execution engine over N memory nodes:
a virtual planner builds one plan per batch from a drained snapshot,
and a literal executor issues exactly the planned operations.

@file docs/simulation.md
Simulate-only mode and the public PlanSimulator: whole-program switch,
compiler candidate plans, products, and the fidelity boundary.

@version 2.0.0
-->

# Plan simulation (NNHaul 2.0)

Simulation builds the real plan, checks it with the real checker, derives
the dependency sets (including boundary acquire/publish ops), and prices it
with the lane-clock timing pass — without issuing any backend call. Boundary
plans emit UNLINK/COPY/publish ops through the same derivation, but are NOT
run through the checker (execute's boundary plan is); only the physical
allocation/eviction ladder is virtual. Two surfaces share one simulator:

1. **Whole-program mode** for a complete run (for example an entire
   PyTorch graph): `init_simulated()`, `NNHAUL_SIMULATE=1`, or
   `torch_nntile.init_context(simulate=True)`.
2. **`simulate::PlanSimulator`** for Tensor/TileGraph compilers: build a
   candidate plan, get its estimated makespan and swimlanes, discard or
   compare.

## Products

`nnhaul::SimulationResult` (`nnhaul/simulate.hh`):

- `run_makespan` — the maximum lane clock over the run; its rmse is
  the quadrature sum of the modeled per-op duration uncertainties over
  the run (each op contributes once; the plan-local rmse is the same
  sum over that plan's own ops).
- `plans` — per plan: `plan_seq`, local makespan, trace record count.
- `trace` — per timed op: plan, queue position, kind (`copy`/`tile_op`),
  lane, start/end.
- `lanes_full` / `lanes_touched` — one row per lane (execution worker or
  channel direction, named `exec(k)` / `chan(a,b)`) with its segments.
- `swimlanes_full` / `swimlanes_touched` — text renders.

LINK/UNLINK are lane-less and zero-duration, so they never appear in the
trace.

## Cost profile (the single source of costs)

Durations/rates come from the process-global `nnhaul::Profile`
(`nnhaul/profile.hh`), not from a uniform assumption:

- **Filled during execution:** profiling is always on and persists to
  `$HOME/.nnhaul`; `NNHAUL_PROFILE_PATH=<path>` selects another file. The
  configured file is loaded at init, updated during execution, and saved at
  shutdown; a simulate-only run saves only if the profile was edited. The
  file is human-readable tab-separated text.
  Each CUDA stream has its own profiling consumer thread: the submission
  side records one `cudaEventDisableTiming` completion event after its
  task or COPY, and the consumer blocks on each event and reads the
  HOST steady clock when it observes completion. The delta from the
  previous completion is the approximate duration. No timing-enabled
  CUDA event and no `cudaEventElapsedTime` is used. The consumer uses
  ordinary disable-timing events, so `cudaEventSynchronize` busy-waits
  in that dedicated thread. The resolution floor is the consumer's own
  observation cadence: if several completions are already pending when
  the thread drains them, the deltas shrink toward that cadence rather
  than the device interval. This is an accepted approximation, not a
  device timestamp. A transfer
  contributes `(bytes, microseconds)` to its channel. The host lane times its
  own body and publishes directly. Boundary events after inter-stream
  waits and at the start of each plan on a lane prevent wait and
  plan-start idle time from being charged to the following task. A
  residual issue gap between two back-to-back ops on a drained stream is
  still included in the later op's interval and is read as that op's
  lane occupancy. `NNHAUL_TRACE` is orthogonal: tracing keeps its lane
  stamps, while profiling keeps the per-stream pumps; the two do not
  feed each other. The measured GPT-2 loop cost on the 4 MiB cell was
  4.25 s OFF and 4.26 s ON; see the benchmark note below.
- **Read/edited by the user:** `nnhaul::profile_text()`,
  `nnhaul::save_profile(path)`, `nnhaul::load_profile(path)`,
  `nnhaul::set_profile_task(key, microsec)`,
  `nnhaul::set_profile_channel(lane, bytes_per_microsec)`,
  `nnhaul::clear_profile()`; torch exposes
  `profile_text/save_profile/load_profile/clear_profile`.
  Each entry carries running statistics: private sum, hypot and
  evaluation count; public mean and rmse. An empty entry has mean 0 and
  rmse infinity.
- **Used first by both simulators:** exact task keys `base@node=<n>`
  (a compiler maps its TaskIds with `PlanSimulator::set_task_key`; the
  harvested keys are enumerable via `profile_task_keys()`, and a key
  returned there may be passed to `set_task_key` verbatim — its node
  suffix is stripped and re-applied per occurrence)
  (`base` = codelet name + input shapes; raw scalar args are excluded
  because their struct padding is not reproducible) and channel keys
  `chan(a,b)`. `set_duration`/`set_channel_rate` write user entries.
  The simulators return both the mean makespan and its rmse, and each
  simulated op carries the rmse of its modeled duration.
- **Unmodeled entries:** there is no fallback override. A task/node or
  channel with no Profile entry has expected mean 0 and infinite rmse;
  this is not an error. The Profile is the only cost source.

The last overhead measurement ran on the final revision that still allowed
collection to be turned off (RTX 2080 Ti, `RelWithDebInfo`, GPT-2 small FP32,
`T=1024`, B=1, 32 steps, 4 MiB chunks, pipelined `join_predecessor` loop,
including the per-sample device bind):

| measurement | profiler OFF | profiler ON |
|---|---:|---:|
| pair 1 | 4.257 s | 4.267 s |
| pair 2 | 4.291 s | 4.275 s |

The difference is within run-to-run noise. Collection is now unconditional:
there is no off switch, so a built-in compiler always has measured costs.

The event itself carries no timestamp. Completion observation and the
host steady clock provide an approximate per-op duration; accuracy is
bounded by the consumer's observation cadence and wake-up latency, and
a drained backlog reports deltas near that cadence rather than the
device interval. The CUDA submission path sees only a disable-timing
event record, which we measured as effectively free. Profiling with
CUDA event timestamps was ~20% slower and is not used.

The on-disk format is tab-separated, line-oriented and editable:

```
# nnhaul profile 1
task	codelet=gemm;shapes=128:512:r,@node=0	1042	12.5	3	3126	1805.6
channel	chan(0,1)	512.0	4.0	2	1024	724.1
```

Task columns are `<mean_microsec> <rmse_microsec> <n> <sum> <hypot>`;
channel columns are `<mean_rate_bpus> <rmse_rate_bpus> <n> <sum>
<hypot>` (bytes per microsecond). All times are double microseconds.
On load `mean`, `rmse` and
`n` are authoritative and the private sum/hypot are rebuilt from them,
so a hand-edited public value stays consistent with later samples; the
public values must be finite. Every row must carry all seven columns,
so a truncated row is rejected. This is format version 1; all times are
microseconds and all rates are bytes per microsecond. A COPY is priced
as `occupied span / mean_rate` microseconds and its rmse is
`mean_duration * rmse_rate / mean_rate`.

## Whole-program mode

```cpp
nnhaul::init_simulated(1);          // no CUDA probe, no lanes
nnhaul::set_duration(w, nnhaul::host_worker(), 100);
// ... Handle / Codelet / insert / signal_graph_end as usual ...
nnhaul::SimulationResult r = nnhaul::simulation_result();
nnhaul::shutdown();
```

Equivalent triggers:

```bash
NNHAUL_SIMULATE=1 nntile-program
```

```python
import torch_nntile
torch_nntile.init_context(simulate=True)
# ... ordinary torch_nntile work (costs come from the cost profile) ...
print(torch_nntile.simulation_result()["run_makespan"])
```

`acquire()` returns a zero-filled virtual host buffer (values are
placeholders; no code is computed). A read acquire prices the D2H COPYs it
would issue (including a refresh when the host replica is outdated); a
read's gather IS those priced D2H copies. The write publish step (a no-op
host TILE_OP) is priced at zero and appears as a zero-duration trace
record. When the host pool must evict, victim-rescue
COPIES to a device chunk are priced. `simulation_result()` readouts are
therefore structural estimates, not values. `stats().simulated` is true.
`NNHAUL_SIM_PEERS` selects the virtual peer matrix for the **env/init()**
path: `all` (default), `none`, or `a>b,c>d`. An explicit
`init_simulated(k, peer, ...)` peer argument always wins; an empty explicit
vector means fully connected.

### Replaying a workload from a harvested profile

A profile comes from a real run. NNTile's GPU gate runs its GPT-2 smoke
workload with `NNHAUL_PROFILE_PATH` and `NNHAUL_TRACE` set and publishes
both files as an artifact. A replay is the same program, with the same
command line and no knob but `NNHAUL_PROFILE_PATH` naming a copy of that
profile. Keys are shape-exact and name nodes: another workload leaves
keys unmatched, and an unmatched key is silent (mean 0, an infinite
rmse). A key counts each buffer's chunks, and every buffer of the GPT-2
smoke workload is one chunk at the engine's default class, the one the
gate's smoke run uses: for it a chunk class changes no key until a tile
no longer fits one chunk. A memory cap too small for the workload ends
the simulated run instead of changing it.

So a replay that must be complete says so itself. NNTile's is
`torch_nntile/examples/train_gpt2.py train`, with the real run's arguments
and `--simulate --simulation-report PATH`: its report lists the acts
without a profile entry, by lane and
kind. `torch_nntile/tests/test_simulate_golden.py` runs it against the
profile checked in under `torch_nntile/tests/fixtures/sim/` and compares
the plan count, the op counts and the makespan with a golden file. The
test runs in a build with CUDA and in one without (NNTile's simulation
wheel), on a machine with a GPU and on one without: a simulated runtime
needs no device kind.

## Compiler use: PlanSimulator

`nnhaul/plan_simulator.hh` implements the planner `Sink` vocabulary:

```cpp
nnhaul::simulate::Inventory inv;
inv.device_count = 2;          // host is node 2
simulate::PlanSimulator p(inv);
p.add_tile(tile, nbytes);       // required for every referenced tile
p.grow(node, chunks);           // pools start at Inventory::pool_chunks
p.link(tile, chunk_index, node, chunk);
p.copy(tile, chunk_index, src, dst);
p.tile_op(task, node, operands);
p.set_entry(entry_bindings);    // predecessor exit (the plan's input)
p.set_task_key(task, "codelet=gemm;shapes=..."); // profile key (no args)

// Costs come from nnhaul::Profile::global(); set_profile_task/channel
// fills them (or NNHAUL_PROFILE_PATH loaded them).
nnhaul::SimulationResult r = p.run();  // runs check(), then timing
```

`run()` runs the plan-structure checker the engine would (entry state,
unknown tiles, chunk ranges, LINK/COPY/TILE_OP legality, TILE_OP
correspondence) before deriving and timing, so an illegal candidate
throws. This surface has no submitted task sequence, so the
task-sequence rows (task-invented/missing/order, per-launch
completeness) are vacuous: `run()` synthesizes the sequence from the
candidate's own TILE_OPs. Task executability is assumed for every named
node (no codelet table exists). It builds a
private `NodeInventory`/`Derivation`/`TimingPass`; it touches no global
runtime and no device. A candidate whose ops name chunks above its capacity
is rejected: the capacity is `max(pool_chunks, grow())`, and a soft limit
tops a grown pool up to the limit exactly as the engine's growth event does. One plan
per `run()`; use a fresh simulator (or `reset()` and re-seed) per candidate.

## Fidelity boundary

- Virtual pools follow the planner's growth law and the configured soft
  limits (`grow_to_wall`'s plan-visible result). Allocation failures, the
  non-allocable flip, fragmentation and hardware contention are not
  modelled.
- One in-order FIFO server per lane; LINK/UNLINK are free.
- Values are not simulated.

Whole-program simulation has **unlimited device pools** unless you set
`NNHAUL_LIMIT_CUDA_MEM`, which is also the execute-mode default: no
automatic fraction-of-free-VRAM cap exists. Set the limit to mirror a
real run with a budget.
The execute-mode `ManagerStats::simulate_makespan` diagnostic is
partial: a model/clock fault stops it; an unmodeled act contributes
mean 0 and infinite rmse and does not stop it. Whole-run simulate
prices unmodeled acts the same way.
The lane-clock products follow the engine's timing pass; see
`planner-api.md` for the plan vocabulary.

- With no channel Profile entry the planner topology treats the channel
  as neutral (1 B/microsecond), while the timing pass prices that COPY at
  mean 0 with infinite rmse. Profile the channels (or provide channel
  entries) when comparing candidate plans.
- The Profile is the sole simulator cost source. `set_duration` and
  `set_channel_rate` write wildcard/channel Profile entries; an exact
  measured key takes precedence over the wildcard, and both live in the
  same Profile, so `clear_profile()`/`load_profile()` fully determine
  what the simulator sees.
