<!--
 @copyright (c) 2026-present Skolkovo Institute of Science and Technology
                              (Skoltech), Russia. All rights reserved.

 @file torch_nntile/tests/fixtures/sim/README.md
 What the simulation fixtures are, and what the simulation of their
 workload does not reproduce.

 @version 2.0.0
-->

# The simulation fixtures

`<gpu>.profile` is the cost profile of the GPU gate's GPT-2 smoke run on
the GPU model of its name, as the harvest step of `nnhaul.yml` saved it.
`<gpu>.golden.json` is what `test_simulate_golden.py` compares that
workload's simulation against: the devices, the plan count, the op counts
by kind and by lane, the makespan, and the list of allowed unpriced acts
(empty).
`<gpu>.real.json` is what `torch_nntile/tools/trace_plan_stats.py` prints
for the trace of that run, which the harvest step saves beside the
profile: the real column of the table below. No test reads it.

Refresh the profile and the golden by hand from a harvest artifact: copy
the profile, add this header's equivalent as leading `#` lines, then run
the test once with `NNTILE_UPDATE_SIM_GOLDEN=1` and review the golden
file's diff. Run the tool on the harvest's trace for the `.real.json`.
With one profile in the directory the test takes it. A profile of
another GPU model goes beside it with its golden; the test then takes the
one `NNTILE_SIM_FIXTURE` names, and fails while none is named. No job
sets the variable: a second profile goes in together with the name, for
the two jobs that run the test (the simulation wheel's leg in
`torch_nntile/pyproject.toml`, the GPU gate's pytest step in
`nnhaul.yml`).

## What the simulation does not reproduce

Recorded when the first fixture was made: the trace of the real smoke
run beside the simulated report of the same command line. The test gates
on the simulation's own invariants only; this is a finding, not a check.
The real column is the `.real.json`. The simulation's totals are in the
golden; its counts per plan were read from the per-op trace of the
simulated run, which the report's file summarizes and no checked-in file
holds.

| | Real run | Simulation |
|---|---|---|
| Batches / plans | 94 batches, 91 with a timed op | 50 plans |
| Tile ops | 1013 (970 on the device, 43 on the host) | 1013 (970, 43) |
| Copies | 880 | 1231 |

- The real run uploads 41 tensors as two plans each: a host op, then one
  host-to-device copy. The simulation's first 41 plans hold the host op
  alone.
- The plans of a training step (two in the epoch, and the isolated one
  the example runs after the loss) have 123 to 145 more copies each in
  the simulation: 369, 388 and 386 against 224, 264 and 263.

So the simulation's makespan overstates the run's data movement. The
tile ops are the same. The cause of the missing uploads was not
investigated; the simulation's allocation and eviction ladder is virtual
(`nnhaul/docs/simulation.md`), and no job compares the two counts.
