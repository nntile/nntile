<!--
 @copyright (c) 2022-present Skolkovo Institute of Science and Technology
                              (Skoltech), Russia. All rights reserved.
                2023-2026    Artificial Intelligence Research Institute
                              (AIRI), Russia. All rights reserved.

 NNTile is software framework for fast training of big neural networks on
 distributed-memory heterogeneous systems with GPU acceleration.

 @file docs/graph.md
 @version 2.0.0
-->

# Execution pipeline

NNTile 2.0 records a deferred PyTorch autograd graph, lowers it to a tensor
graph, tiles it, and executes it on NNHaul.

```text
PyTorch autograd
      │ record
      ▼
TensorGraph  ── compile ──►  TileGraph  ── lower ──►  Runtime
                                                   │
                                                   ▼
                                              NNHaul engine
                                  (chunked tasks, one GPU, or simulated)
```

- `TensorGraph` stores shape/dtype/op nodes and is sealed per training phase.
- `TileGraph` splits tensor axes into tiles.
- `Runtime` submits tile operations to NNHaul. Every tile is chunk-backed;
  kernels are chunk-addressable.
- `torch_nntile.compile_graph()` / `run()` / `wait()` drive this pipeline.

## Choosing a compiler and a planner

Two decisions of a run can be taken out of the tree. Each sits behind a C++
interface, and each is selected in the same order: an object the host sets
in process, else a plugin the environment names, else the tree's own.

The **compiler** turns a sealed phase of the `TensorGraph` into tiles
(`nntile/tile/compiler.hh`, included by `<nntile/tile.hh>`): it chooses the
layout of the tensors the phase touches, then appends the phase's tile nodes
and tile ops to the `TileGraph`. The default compiler is the rule and the
lowering the tree always had. A host replaces it with

- an in-process object, `nntile::compiler::set_compiler(TensorToTileCompiler *)`:
  borrowed, never destroyed, taken by every compilation that follows, and
  kept alive for as long: a compilation that began earlier may still hold
  it on another thread; `nullptr` returns to the environment;
- or a plugin, `NNTILE_COMPILER=<path>`. The plugin is a shared library
  that links the same `libnntile` as its host (`find_package(nntile)`, link
  `nntile::nntile`) and exports

  ```cpp
  extern "C" std::uint32_t nntile_compiler_api_version();   // nntile::compiler::kApiVersion
  extern "C" nntile::compiler::TensorToTileCompiler *nntile_create_compiler();
  ```

  It is created once per path string and kept for the rest of the process.
  A library that does not open, carries a copy of `libnntile` of its own,
  lacks an entry point, reports another API version, throws or returns no
  compiler is refused with an error that names `NNTILE_COMPILER`, the path
  and the cause: nothing falls back to the default. A plugin whose static
  initializers throw is not refused: the open runs them before the loader
  asks anything, and catches nothing they throw. A copy of the library
  is told by its token, `nntile_library_identity`, which a copy exports as
  another one than the host's; a plugin that hides the token is outside
  that check. A plugin is opened, and the two entry points and the token
  the loader asks of it are called, under the loader's lock: a call into
  `load_compiler` from its static initializers or from one of those
  functions deadlocks, and so does a call into `compiler()` while the knob
  names a plugin and nothing is set in process.
  `nntile/tests/tile/compiler_plugin_module.cc` is written against this
  interface: one build of it is a working plugin, nine are the ones the
  loader refuses, and one it cannot refuse, whose static initializers
  throw. Two more are built for the suite, to ask of the loader what the
  paragraph above says of its lock and of a plugin that hides the token.

The knob is read at every compilation; set but empty, it is no value, and
the default compiles. In `torch_nntile` the recorder compiles only with
`NNTILE_ENABLE_LOCAL_COMPILER=1` set ([torch_nntile.md](torch_nntile.md)):
without it the first `compile_graph()` throws the gate's own error. The
upload of a new tensor (`.to("nntile")`) asks the compiler for its staging
layout ahead of that gate; after an upload that the selection refused, the
session needs no reset: the next upload asks the compiler selected then, and
what is recorded from there runs right. The overwrite of a view of an
uploaded tensor (`view.copy_(...)`) meets the gate first: the recorder reads
the tensor whole before it asks for the overwrite's staging layout, and a
read compiles, the work pending and then its own gather. A refusal inside
such a compile is a failed compile: the session refuses to compile again
until `reset_graph_session()`.

A compiler's contract: a tensor's tiling, once chosen, does not change in a
later phase. A buffer the engine stages for a host upload gets one tile, for
the engine stages a tensor in one piece, and a staging of several tiles, or
of none, is refused: it is asked for on its own, as a phase of no op that
carries that one tensor. A download buffer is laid out in the phase that
gathers into it, as any tensor is. And every tile op the compiler emits
executes through `Runtime` with tile-level ops that call `core::*`, the only
way tasks reach the planner. A compiler throws on a phase it cannot take,
whatever it throws: a session reports that as the phase's fault, and the
recorder's `compile_graph()` lets the error through to its caller.

What it can choose is bounded today. The one public rule for a layout is
the default's (`TensorGraphTiling::ensure_phase_layouts`, and its two
`from_` builders, which lay out by the same rule): a
`TensorGraphTiling` has no public way to take a layout of a compiler's
own, so a compiler with a tiling of its own needs a layout constructor
the tree does not have yet. The one public lowering of a whole phase,
which keeps the state and the map in sync, is
`append_tensor_graph_phase`.

The **planner** ([planner-api.md](../nnhaul/docs/planner-api.md)) is chosen
the same way. `nnhaul::set_planner(nnhaul::planner::Planner *)` names an
in-process object that the next `init` or `init_simulated` takes;
`NNHAUL_PLANNER` names a plugin and applies only while nothing was set;
with neither, the in-tree LRU planner plans.

## Simulation

The same pipeline can run without a device to estimate a plan or a whole
graph. Start the engine in simulate-only mode with
`torch_nntile.init_context(simulate=True)` or `NNHAUL_SIMULATE=1`: plans are
built, checked, derived and timed, but nothing is issued. Read the estimate
and swimlanes with `torch_nntile.simulation_result()`. Compilers can price a
single candidate plan through `nnhaul::simulate::PlanSimulator`
(`nnhaul/docs/simulation.md`). Durations come from the editable global cost
profile (filled by execution measurements and persisted at
`NNHAUL_PROFILE_PATH`; `nnhaul::set_duration`
and `set_channel_rate` write entries into it). An unmodeled entry has
mean 0 and infinite rmse; there is no fallback override. Python exposes
`torch_nntile.profile_text/save_profile/load_profile/clear_profile`.

A simulated run reads the profile at `NNHAUL_PROFILE_PATH`. A profile
entry is shape-exact, and a missing one is silent: the act is modeled at
zero. A replay that must be complete therefore says so itself:
`torch_nntile/examples/train_gpt2.py train`, with the real run's arguments
and `--simulate --simulation-report PATH`, writes what the simulation did
and the acts without a profile entry, and
`torch_nntile/tests/test_simulate_golden.py` checks the GPU gate's GPT-2
smoke workload against the cost profile checked in under
`torch_nntile/tests/fixtures/sim/` (harvested from that gate's run).

Simulation works in every build: the CUDA wheel, with or without a GPU
visible to it, and the simulation wheel `torch_nntile-2.0.0+sim`, built
without CUDA for a machine without one.

There is no second backend. See
[backends.md](backends.md) and [torch_nntile.md](torch_nntile.md).
