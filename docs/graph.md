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
