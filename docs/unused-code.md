<!--
 @copyright (c) 2022-present Skolkovo Institute of Science and Technology
                              (Skoltech), Russia. All rights reserved.
                2023-2026    Artificial Intelligence Research Institute
                              (AIRI), Russia. All rights reserved.

 NNTile is software framework for fast training of big neural networks on
 distributed-memory heterogeneous systems with GPU acceleration.

 @file docs/unused-code.md
 @version 2.0.0
-->

<!-- SPDX-License-Identifier: MIT -->
# Unused and reference-only code in NNTile 2.0

NNTile 2.0 is a breaking release: it is NNHaul-only, and CUDA is the one
device kind that executes. Code that is no longer on the product path is
either **deleted** or **explicitly marked** here with the reason it is
retained. The rule is:

- **Delete** if it was 1.x-only and is *not* planned to return.
- **Keep and mark** if it is test/reference code, an optional deployment path,
  or is planned to be revived.
- **Keep active** if a product, test, tool, or optional service actually uses
  it.

This file is the registry of everything that is not obviously on the default
`torch_nntile` product path.

## Kept because it is planned to be revived

Nothing at present: the last placeholder kernel tests
(`sumprod_fiber`, `total_sum_accum`) were implemented, and the
`TESTS_NOT_IMPLEMENTED` registration and `NotImplemented` ctest label were
deleted with them.

## Kept as reference / non-product paths

### Contiguous CPU kernels

`nntile/include/nntile/kernel/*/cpu.hh` and `nntile/src/kernel/*/{cpu.cc,cpu.hh}`.

- **Status:** compiled into `libnntile`, used by the kernel A/B tests and by
  the CPU bodies of the NNHaul codelets, but no CPU worker kind exists, so
  the product runtime never schedules them.
- **Why kept:** reference implementations for the tests, and the basis for a
  future NNHaul CPU-worker enablement. Chunked CPU kernels are planned for
  that enablement; none exist yet.
- **Rule:** they are contiguous-only and must not be used as a product fallback.
  See [cpp/README.md](cpp/README.md).

### Optional remote execution transport

`nntile/src/remote_execution_driver.cc`,
`nntile/include/nntile/remote_execution_driver.hh`,
`nntile/src/phase_session.cc`, `nntile/include/nntile/phase_session.hh`, and
the tile tests `remote_execution_driver` / `execution_daemon` /
`phase_session`.

- **Status:** optional out-of-process transport (`nntile-executiond`); not used
  by the default in-process product path.
- **Why kept:** it replays recorded PhaseIR and runs the same NNHaul stack on a
  server and is exercised by the tile tests; it is not a second backend.

### PhaseIR codec

`nntile/include/nntile/tensor/phase_codec.hh`,
`nntile/src/tensor/phase_codec.cc`, `nntile/src/tensor/phase_record.cc`, and
`nntile/tests/tensor/phase_codec.cc`.

- **Status:** not on the local NNHaul execution path.
- **Why kept:** `encode_phase` is called by
  `torch_nntile/csrc/nntile_graph_recorder.cpp` when the platform flush hook
  is set, so this JSON is the wire format between the client and the platform
  server; `phase_record.cc` is the server-side decode/rebuild half.
- **Not the deleted replay feature:** replaying a previously compiled phase to
  skip compilation does not exist as a separate mechanism here. The remaining
  code is serialization only.

### Platform client bindings

`torch_nntile/torch_nntile/_platform.py` and
`torch_nntile/csrc/nntile_platform_bind.h`.

- **Status:** inactive unless `NNTILE_SERVER_SOCKET` is set.
- **Why kept:** closed-platform integration; it ships a TensorGraph to the
  server instead of running it locally.
- **Dependency:** it imports the platform-provided `nntile_protocol` package,
  which is not on PyPI and is therefore not declared in
  `torch_nntile/pyproject.toml`. Connecting without it raises a clear
  `NNTILE_SERVER_SOCKET is set but nntile_protocol is not installed` error.

## Development-only code

`nnhaul/examples/`, `nnhaul/tools/`, and `nnhaul/tests/` are engine development
and trace-analysis tooling. They are built only with `NNHAUL_BUILD_TESTS` /
`NNHAUL_BUILD_EXAMPLES` (in the embedded NNTile build the suites follow
`BUILD_TESTING`, and the examples are never built).

## Deleted in the 2.0 cleanup

These were 1.x or intermediate-2.0 code with no planned use; they were removed
rather than marked:

- The universal **staged fallback** in `nntile/include/nntile/nnhaul/stage.hh`
  and `nntile/src/nnhaul/stage.cc`: gather-into-contiguous-scratch /
  run / scatter machinery, its `StagedBuf` state, the scratch live set
  (`stash_scratches`, `drain_scratches`). The submit-path machinery is gone;
  the zero-engagement probe `staged_submit_count` is retained because the
  chunked-tile tests assert that it stays zero. Every product driver now has a
  chunk-aware path; the docs already described this fallback as removed.
  **This is not GEMM staging.** GEMM keeps its own dedicated workspace
  staging (`gemm_workspace_staged` in `nntile/src/nnhaul/gemm.cc` and the
  `Workspace` contract in `nntile/include/nntile/kernel/gemm/cuda.hh`,
  including C2W/W2C counters and the high-water mark); it was not touched.
- `core::Tile::acquire_async` — an alias of the blocking `acquire` with no
  callers.
- `cudnn_get_local_cudnn_handle` — only the deleted flash-SDPA path consumed
  it; NNTile and NNHaul have no cuDNN dependency now (the engine's unused
  handle creation was removed too).
- The `.cursor/skills/cpp-coding-style` skill: its rules moved into
  `STYLE_GUIDE.md`, and `.clang-format`/`.editorconfig` remain the
  machine-enforced profile.
- Manual 1.x/early-2.0 scripts `torch_nntile/tests/torch_{add_step,
  gemm_add_step,linear_step,linear_train}.py`; they were not collected by
  pytest and are superseded by the parity tests.
- Unreferenced benchmark images `images/gpt_short8_perf.*` and the five
  `torch_nntile/examples/overhead_gpt2/gpt2_{xs,s,m,l,xl}.json` sweep configs.
- `.github/scripts/deepen-pr-checkout.sh` — replaced by `fetch-depth: 0` in
  the lint workflow.
- The seven out-of-scope kernel families (`conv2d_inplace`,
  `conv2d_bwd_input_inplace`, `conv2d_bwd_weight_inplace`, `isfinite`, `pow`,
  `sqrt`, `sqrt_inplace`), their public ops, NNHaul codelets, tests, banners,
  and the `NNTILE_DISABLED_KERNELS` / `require_kernel_family()` /
  test-filter machinery. Git history is the archive.
- The `TESTS_NOT_IMPLEMENTED` list in `nntile/tests/kernel/CMakeLists.txt`
  and the corresponding `NotImplemented` ctest label filters, once the last
  placeholder test was written.
- The logger stack: the Python `logger/` service, the C++ websocket/logger
  thread, `log_scalar` ops, and the `logger` context arguments.
- `nntile/include/nntile/tensor/tiling_spec_json.hh` and
  `nntile/src/tensor/tiling_spec_json.cc` — the `tiling.json` loader/saver had
  no caller. The one helper still used by `torch_nntile`
  (`apply_tiling_to_axis`) moved to `axis_descriptor.{hh,cc}`.
- `nntile/include/nntile/kernel.hh` — legacy umbrella header with no include
  site anywhere in the tree.
- Zero-caller `Runtime` scheduling/reclaim variants
  (`apply_execution_schedule_from_file`, `clear_execution_schedule_file_cache`,
  `compile_with_round_robin_schedule`, `build_tile_last_consumer_map`,
  `release_dead_tiles_after_op`, `queue_dead_tiles_after_op`,
  `flush_queued_dead_tiles`, `invalidate_initialized`) and their private state.
- The 1.x static execution schedule: the schedule unit under `nntile/core`
  and its logical-worker helper, the `Runtime` schedule API with its JSON
  reader and writer, `nntile/include/nntile/backend_workers.hh`
  (`backend_worker_list()` and the `g_backend_*` globals; the daemon reads
  `nntile::context_initialized()` instead), and the
  `tests_tile_execution_schedule` suite. It ran on both compile paths but
  pinned nothing: NNTile 2.0 has one CUDA worker, and NNHaul's plan places
  every task. The worker hint is now always "unspecified".
- Zero-caller accessors: `TensorGraph::data_names`,
  `TileGraph::data_names`, `has_tiled_axis_group`, `num_untiled_groups`,
  `reset_phase_seal_cursor`, `TileNode::clear_tensor_info`,
  `TensorNode::is_compatible`, `AxisDescriptor::num_tiles`,
  `TensorAxisLayout::tile_nelems_at`.
- Removed compile switches and backend selection earlier in the 2.0 series:
  the 1.x distributed/CPU/macOS backends, `USE_CUDA`, `USE_CUDA_FP8`,
  `TORCH_NNTILE_USE_CUDA`, `NNTILE_FORCE_CHUNKED_KERNELS`, flash-SDPA,
  ATen-on-nntile dispatch.

## Re-auditing

Useful checks:

```bash
# Kernel-family coverage (chunked / driver / disabled)
python3 tools/chunked_coverage.py

# Admits no removed runtime identifier
git grep -inE 'star[-_]?pu|access[_-]?redux'

# Declarations with no in-tree caller (heuristic; verify before deleting)
git grep -n 'acquire_async\|staged_insert\|drain_scratches'
```
