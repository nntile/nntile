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

- `run_makespan` — the maximum lane clock over the run.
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

- **Filled during execution:** profiling is on by default and persists to
  `$HOME/.nnhaul`; `NNHAUL_PROFILE_PATH=<path>` overrides the file and
  `NNHAUL_PROFILE_PATH=0` disables collection. The old `NNHAUL_PROFILE`
  name is accepted as a deprecated alias. The configured file is loaded
  at init, updated during execution, and saved at shutdown; a
  simulate-only run saves only if the profile was edited. The file is
  human-readable tab-separated text.
  Each CUDA stream has its own profiling consumer thread: the submission
  side records one `cudaEventDisableTiming` completion event after its
  task or COPY run, and the consumer blocks on each event and reads the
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
  feed each other. The measured GPT-2 loop cost on the 4 MiB cell is
  4.25 s OFF and 4.26 s ON (under 1%); see the benchmark note below.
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
- **Fallback only when absent:** `NNHAUL_SIM_DEFAULT` /
  `set_simulation_default(microseconds)` supplies a constant interval for an
  unmodeled task and a full-chunk copy (rmse 0); without it a missing
  entry is the loud `duration-model-miss` census.

Measured overhead (RTX 2080 Ti, `RelWithDebInfo`, GPT-2 small FP32,
`T=1024`, B=1, 32 steps, uncapped, pipelined `join_predecessor` loop):

| chunk class | profiler OFF | profiler ON | delta |
|---|---:|---:|---:|
| 4 MiB | 4.25 s | 4.26 s | +0.01 s / <1% |

The difference is within run-to-run noise (second pair: 4.267 s OFF,
4.245 s ON). A 1 MiB class is slower on both sides (about 4.55 s
unprofiled) and is not the recommended configuration.

The event itself carries no timestamp. Completion observation and the
host steady clock provide an approximate per-op duration; accuracy is
bounded by the consumer's observation cadence and wake-up latency, and
a drained backlog reports deltas near that cadence rather than the
device interval. The CUDA submission path sees only a disable-timing
event record, which we measured as effectively free. Profiling with
CUDA event timestamps was ~20% slower and is not used.

The on-disk format is tab-separated, line-oriented and editable:

```
# nnhaul profile 3
task	codelet=gemm;shapes=128:512:r,@node=0	1042	12.5	3	3126	1805.6
channel	chan(0,1)	512.0	4.0	2	1024	724.1
```

Task columns are `<mean_microsec> <rmse_microsec> <n> <sum> <hypot>`;
channel columns are `<mean_rate_bpus> <rmse_rate_bpus> <n> <sum>
<hypot>` (bytes per microsecond). All times are double microseconds.
On load `mean`, `rmse` and
`n` are authoritative and the private sum/hypot are rebuilt from them,
so a hand-edited public value stays consistent with later samples; the
public values must be finite. Under the version-1 header the legacy
4-column task form and 4/6-column channel form (`rate samples total_bytes
total_time`) are accepted; the legacy sample count is honored and its
accumulated totals are validated but the rate statistics are rebuilt
from the rate and sample count. Version 2 and version 3 rows must carry
all seven columns, so a truncated row is rejected instead of being
reinterpreted as a legacy row. Versions 1 and 2 stored nanoseconds and
are scaled to microseconds on load. A COPY is priced as `occupied span /
mean_rate` microseconds and its rmse is `mean_duration * rmse_rate /
mean_rate`.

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
NNHAUL_SIMULATE=1 NNHAUL_SIM_DEFAULT=10 nntile-program
```

```python
import torch_nntile
torch_nntile.init_context(simulate=True)
torch_nntile.set_simulation_default(10)  # placeholder model
# ... ordinary torch_nntile work ...
print(torch_nntile.simulation_result()["run_makespan"])
```

`acquire()` returns a zero-filled virtual host buffer (values are
placeholders; no code is computed). A read acquire prices the D2H COPYs it
would issue (including a refresh when the host replica is outdated); a
read's gather IS those priced D2H copies. The write publish step (a no-op
host TILE_OP) is not priced. When the host pool must evict, victim-rescue
COPIES to a device chunk are priced. `simulation_result()` readouts are
therefore structural estimates, not values. `stats().simulated` is true.
`NNHAUL_SIM_PEERS` selects the virtual peer matrix for the **env/init()**
path: `all` (default), `none`, or `a>b,c>d`. An explicit
`init_simulated(k, peer, ...)` peer argument always wins; an empty explicit
vector means fully connected.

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
`NNHAUL_LIMIT_CUDA_MEM` (execute mode substitutes a ~90%-of-free-VRAM cap
when nntile configures the device). Set the limit to mirror a real run.
The execute-mode `ManagerStats::simulate_makespan` diagnostic is
partial: an unmodeled publish host act stops it, and later plans owing that
op are skipped; whole-run simulate prices that act at zero and continues.
The lane-clock products follow the engine's timing pass; see
`planner-api.md` for the plan vocabulary.

- With no channel Profile entry the planner topology treats the channel
  as neutral (1 B/microsecond). When `NNHAUL_SIM_DEFAULT` is set, the engine
  converts it to an equivalent full-chunk rate before planning, so the
  chosen topology and the timing pass agree for full-chunk COPYs. The
  two can still differ for partial spans when only the fallback is
  configured. Profile the channels (or provide channel entries) when
  comparing candidate plans.
- The Profile is the sole simulator cost source. `set_duration` and
  `set_channel_rate` write wildcard/channel Profile entries; they are
  not a second lookup tier, so `clear_profile()`/`load_profile()` fully
  determine what the simulator sees.
