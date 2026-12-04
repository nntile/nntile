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
                                        (chunked tasks, one GPU)
```

- `TensorGraph` stores shape/dtype/op nodes and is sealed per training phase.
- `TileGraph` splits tensor axes into tiles.
- `Runtime` submits tile operations to NNHaul. Every tile is chunk-backed;
  kernels are chunk-addressable.
- `torch_nntile.compile_graph()` / `run()` / `wait()` drive this pipeline.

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
and `set_channel_rate` write entries into it), or from the constant
`torch_nntile.set_simulation_default(microseconds)` / `NNHAUL_SIM_DEFAULT`
fallback when an entry is absent. Python exposes
`torch_nntile.profile_text/save_profile/load_profile/clear_profile`.

There is no second backend. See
[backends.md](backends.md) and [torch_nntile.md](torch_nntile.md).
