#!/usr/bin/env python3
# @copyright (c) 2026-present Skolkovo Institute of Science and Technology
#                              (Skoltech), Russia. All rights reserved.
#
# @file torch_nntile/examples/train_gpt2.py
# Train NNTile-optimized GPT2LMHead on device="nntile" (HF-format checkpoints).
# @version 2.0.0

"""Train the NNTile-layout minimal GPT-2 on a tiny synthetic token stream.

Always uses ``device="nntile"`` (requires ``torch_nntile`` ops such as
``SDPA`` / ``gemm``). Init and checkpoints use HuggingFace GPT-2 weight
layout so losses and weights can be compared against a pure-CUDA PyTorch
baseline.

Torch cannot use CUDA and the PrivateUse1 ``nntile`` device in one process
(PyTorch >= 2.8). Train this script and a separate pure-CUDA PyTorch
baseline, then ``compare`` the two HF-format checkpoints.

Before training, all epoch batches (inputs + labels) and the model are moved
onto ``nntile``; the script prints prefetch time and wall training time.
Each iter is **recorded** and ``compile_graph``'d while the previous
``run()`` is in flight, then ``wait()`` joins that submit and
``run()`` starts the compiled step. A final ``wait()`` joins the last
submit. Cumulative record / compile / run / wait times are printed.
The final loss is read after that join.

No axis tiling yet - full tensors on nntile.

``train --simulate`` runs the same op sequence with NNHaul in simulate-only
mode: every plan is built and timed from a cost profile, no kernel runs and
no value is computed (the final loss line says so, and no checkpoint is
written). The profile comes from ``NNHAUL_PROFILE_PATH``, which a replay
sets: left unset, the engine reads its default profile file, and nothing
in the report says so. Leave the other ``NNHAUL_*`` variables unset, so
that the replay runs under the environment the profile was measured in
(the report echoes them). A key
of the profile is shape-exact: another workload leaves its acts unpriced,
modeled at zero. ``--simulation-report PATH`` writes what the simulation
did: the plan count, the op counts by kind and by lane, the acts the
profile does not price, the run's makespan and its rmse.

Modes:

* ``train`` - from scratch (``--seed`` required) or resume (``--checkpoint``).
* ``compare`` - print relative Frobenius norms of weight differences.

Dataset: a deterministic synthetic token stream generated from
``--data-seed`` (defaults to ``--seed``). No external corpus is downloaded
or stored in git.

Examples::

    # From scratch on nntile
    python torch_nntile/examples/train_gpt2.py train \\
        --seed 42 --config .../gpt2_hf_tiny_config.json \\
        --output-dir runs/nntile_minimal --epochs 2

    # Resume from an HF-format checkpoint
    python ... train --seed 42 \\
        --checkpoint runs/nntile_minimal/checkpoint.pt \\
        --output-dir runs/nntile_minimal --epochs 2

    # The first command again, simulated from a cost profile
    NNHAUL_PROFILE_PATH=gpu.profile python ... train \\
        --seed 42 --config .../gpt2_hf_tiny_config.json \\
        --output-dir runs/nntile_minimal --epochs 2 \\
        --simulate --simulation-report runs/nntile_minimal/simulated.json

    # Compare against HF CUDA training
    python ... compare --checkpoint-a runs/cuda/checkpoint.pt \\
        --checkpoint-b runs/nntile_minimal/checkpoint.pt

"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

# No CPU worker kind exists yet; PyTorch's CPU BLAS pool would only spin
# beside the single GPU issuer. Must be set before ``import torch``.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("NNTILE_ENABLE_LOCAL_COMPILER", "1")

import torch
from nntile_iter_phases import (compile_run_wait_iter, compile_wait_run_iter,
                                measure_isolated_nntile_iter,
                                print_nntile_iter_timings,
                                print_nntile_phase_timings,
                                print_nntile_prep_compute, wait_end,
                                wait_then_start_timer)
from transformers import GPT2Config, GPT2LMHeadModel

import torch_nntile


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _default_config_path() -> Path:
    return Path(__file__).resolve().parent / "gpt2_hf_tiny_config.json"


def load_gpt2_config(path: Path) -> GPT2Config:
    with path.open(encoding="utf-8") as handle:
        raw = json.load(handle)
    aliases = {
        "hidden_size": "n_embd",
        "num_hidden_layers": "n_layer",
        "num_attention_heads": "n_head",
        "max_position_embeddings": "n_positions",
        "intermediate_size": "n_inner",
    }
    fields = dict(raw)
    for src, dst in aliases.items():
        if src in fields and dst not in fields:
            fields[dst] = fields.pop(src)
        elif src in fields:
            fields.pop(src)
    for key in ("attn_pdrop", "resid_pdrop", "embd_pdrop"):
        fields.setdefault(key, 0.0)
    fields.setdefault("tie_word_embeddings", False)
    config = GPT2Config(**fields)
    config._attn_implementation = "sdpa"
    config.use_cache = False
    return config


def make_synthetic_tokens(
    vocab_size: int,
    *,
    num_tokens: int,
    seed: int,
) -> torch.Tensor:
    """Tiny deterministic token stream (no external dataset in git)."""
    if vocab_size < 2:
        raise ValueError("vocab_size must be >= 2")
    if num_tokens < 2:
        raise ValueError("num_tokens must be >= 2")
    generator = torch.Generator()
    generator.manual_seed(seed)
    return torch.randint(
        0,
        vocab_size,
        (num_tokens,),
        dtype=torch.long,
        generator=generator,
    )


def build_sequences(
    token_ids: torch.Tensor,
    *,
    example_len: int,
    max_sequences: int | None,
) -> torch.Tensor:
    """Pack 1-D token ids into ``[N, example_len]`` contiguous windows.

    ``example_len`` is the raw packed length (input tokens + one next-token
    target). Model ``--seq-len`` is ``example_len - 1`` after the causal split.
    """
    if example_len < 2:
        raise ValueError("example_len must be >= 2")
    n_tokens = int(token_ids.numel())
    n_seq = n_tokens // example_len
    if n_seq == 0:
        raise ValueError(
            f"not enough tokens ({n_tokens}) for example_len={example_len}"
        )
    if max_sequences is not None:
        n_seq = min(n_seq, max_sequences)
    usable = n_seq * example_len
    return token_ids[:usable].view(n_seq, example_len)


def ensure_seq_len_fits_positions(config: GPT2Config, seq_len: int) -> None:
    """``--seq-len`` is the input/label length (positions ``0 .. seq_len-1``)."""
    if seq_len < 1:
        raise SystemExit(f"--seq-len must be >= 1, got {seq_len}")
    n_positions = int(config.n_positions)
    if seq_len > n_positions:
        raise SystemExit(
            f"--seq-len={seq_len} needs positions up to {seq_len - 1}, but "
            f"config n_positions={n_positions}. Use --seq-len <= "
            f"{n_positions}."
        )


def make_batches(
    sequences: torch.Tensor,
    *,
    batch_size: int,
    seed: int,
    shuffle: bool,
) -> list[torch.Tensor]:
    """Return a list of ``[B, T]`` int64 batches (CPU)."""
    n = sequences.shape[0]
    order = torch.arange(n)
    if shuffle:
        generator = torch.Generator()
        generator.manual_seed(seed)
        order = order[torch.randperm(n, generator=generator)]
    batches: list[torch.Tensor] = []
    for start in range(0, n, batch_size):
        idx = order[start : start + batch_size]
        if idx.numel() == 0:
            continue
        batches.append(sequences[idx].contiguous())
    return batches


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def split_causal_batch(
    batch: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split packed ``[B, seq_len+1]`` into inputs/labels ``[B, seq_len]``.

    Uses ``clone()`` (not only ``contiguous()``): with ``B=1``,
    ``batch[:, 1:]`` can report ``is_contiguous()`` while keeping
    ``storage_offset != 0``, so ``contiguous()`` is a no-op.
    """
    if batch.ndim != 2 or batch.shape[1] < 2:
        raise ValueError("batch must be [B, T] with T >= 2")
    return batch[:, :-1].clone(), batch[:, 1:].clone()


def prepare_epoch_batches_cpu(
    sequences: torch.Tensor,
    *,
    batch_size: int,
    seed: int,
    start_epoch: int,
    epochs: int,
    shuffle: bool,
) -> list[list[tuple[torch.Tensor, torch.Tensor]]]:
    """Build CPU ``(inputs, labels)`` lists for every training epoch."""
    all_epochs: list[list[tuple[torch.Tensor, torch.Tensor]]] = []
    for epoch in range(start_epoch, start_epoch + epochs):
        batches = make_batches(
            sequences,
            batch_size=batch_size,
            seed=seed + epoch,
            shuffle=shuffle,
        )
        all_epochs.append([split_causal_batch(batch) for batch in batches])
    return all_epochs


def count_batch_elems(
    epoch_batches: list[list[tuple[torch.Tensor, torch.Tensor]]],
) -> tuple[int, int]:
    """Return ``(n_input_elems, n_label_elems)`` across all epoch batches."""
    n_inputs = 0
    n_labels = 0
    for epoch_data in epoch_batches:
        for inputs, labels in epoch_data:
            n_inputs += int(inputs.numel())
            n_labels += int(labels.numel())
    return n_inputs, n_labels


@torch.no_grad()
def preload_batches_to_nntile(
    epoch_batches: list[list[tuple[torch.Tensor, torch.Tensor]]],
) -> list[list[tuple[torch.Tensor, torch.Tensor]]]:
    """Copy every ``(inputs, labels)`` pair onto ``device='nntile'``."""
    return [
        [(inputs.to("nntile"), labels.to("nntile")) for inputs, labels in epoch]
        for epoch in epoch_batches
    ]


def load_checkpoint(path: Path) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "model_state_dict" not in payload:
        raise ValueError(f"invalid checkpoint format: {path}")
    return payload


def relative_frobenius(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    eps: float = 1e-12,
) -> float:
    """``||a - b||_F / max(||a||_F, ||b||_F, eps)``."""
    with torch.no_grad():
        diff = (a.float() - b.float()).norm().item()
        na = a.float().norm().item()
        nb = b.float().norm().item()
    return diff / max(na, nb, eps)


def compare_checkpoints(path_a: Path, path_b: Path) -> int:
    ckpt_a = load_checkpoint(path_a)
    ckpt_b = load_checkpoint(path_b)
    state_a = ckpt_a["model_state_dict"]
    state_b = ckpt_b["model_state_dict"]
    keys_a = set(state_a)
    keys_b = set(state_b)
    if keys_a != keys_b:
        only_a = sorted(keys_a - keys_b)
        only_b = sorted(keys_b - keys_a)
        print("WARNING: state_dict key mismatch")
        if only_a:
            print(f"  only in A ({len(only_a)}): {only_a[:8]}")
        if only_b:
            print(f"  only in B ({len(only_b)}): {only_b[:8]}")
    shared = sorted(keys_a & keys_b)
    print(f"Comparing {len(shared)} tensors")
    print(f"  A: {path_a}")
    print(f"  B: {path_b}")
    max_rel = 0.0
    worst = ""
    for name in shared:
        ta = state_a[name]
        tb = state_b[name]
        if ta.shape != tb.shape:
            print(
                f"  SKIP {name}: shape {tuple(ta.shape)} vs "
                f"{tuple(tb.shape)}"
            )
            continue
        rel = relative_frobenius(ta, tb)
        if rel > max_rel:
            max_rel = rel
            worst = name
        print(f"  {name}: relative_frobenius={rel:.6e}")
    print(f"max relative_frobenius={max_rel:.6e}  ({worst})")
    return 0


def build_train_sequences(
    config: GPT2Config,
    args: argparse.Namespace,
    data_seed: int,
) -> torch.Tensor:
    """Pack synthetic token ids after config is final (resume-safe).

    ``--seq-len`` is the model input/label length. Each packed example is
    ``seq_len + 1`` tokens so ``split_causal_batch`` yields length ``seq_len``.
    """
    ensure_seq_len_fits_positions(config, args.seq_len)
    example_len = args.seq_len + 1
    num_tokens = example_len * (
        args.max_sequences if args.max_sequences is not None else 64
    )
    return build_sequences(
        make_synthetic_tokens(
            config.vocab_size,
            num_tokens=num_tokens,
            seed=data_seed,
        ),
        example_len=example_len,
        max_sequences=args.max_sequences,
    )


def build_minimal_from_hf(
    config: GPT2Config,
    hf: GPT2LMHeadModel,
):
    """Construct ``GPT2LMHead`` and copy HF weights (CPU)."""
    from torch_nntile.nn.model.gpt2_hf_loader import load_hf_into_gpt2_lm_head
    from torch_nntile.nn.model.gpt2_minimal import GPT2LMHead

    model = GPT2LMHead(config).float()
    load_hf_into_gpt2_lm_head(model, hf)
    model.train()
    return model


def load_train_state(
    args: argparse.Namespace,
):
    """Load config / CPU minimal model / metadata for a train run.

    Init matches the pure-CUDA baseline: HF ``GPT2LMHeadModel`` is created with
    ``--seed`` (or loaded from an HF-format checkpoint), then converted into
    NNTile-layout ``GPT2LMHead``.

    Returns
    ``(config, cpu_model, seed, start_epoch, global_step, data_seed, ckpt)``.
    """
    start_epoch = 0
    global_step = 0
    ckpt = None
    if args.checkpoint:
        ckpt = load_checkpoint(Path(args.checkpoint))
        config = GPT2Config.from_dict(ckpt["config"])
        config._attn_implementation = "sdpa"
        config.use_cache = False
        hf = GPT2LMHeadModel(config).float()
        missing, unexpected = hf.load_state_dict(
            ckpt["model_state_dict"],
            strict=False,
        )
        if unexpected:
            print(f"WARNING: unexpected checkpoint keys: {unexpected[:8]}")
        if missing:
            print(f"WARNING: missing checkpoint keys: {missing[:8]}")
        hf.train()
        model = build_minimal_from_hf(config, hf)
        del hf
        start_epoch = int(ckpt.get("epoch", 0))
        global_step = int(ckpt.get("global_step", 0))
        print(
            f"Resumed from {args.checkpoint} "
            f"(epoch={start_epoch}, step={global_step})"
        )
    else:
        if args.seed is None:
            raise SystemExit("--seed is required when training from scratch")
        config = load_gpt2_config(Path(args.config))
        set_seed(args.seed)
        config.use_cache = False
        hf = GPT2LMHeadModel(config).float()
        hf.train()
        model = build_minimal_from_hf(config, hf)
        del hf

    seed = int(
        args.seed
        if args.seed is not None
        else (ckpt.get("seed", 0) if ckpt else 0)
    )
    data_seed = int(args.data_seed if args.data_seed is not None else seed)
    return config, model, seed, start_epoch, global_step, data_seed, ckpt


def causal_lm_loss_nntile(
    model,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
):
    """Next-token CE on nntile via ``torch_nntile.training.cross_entropy``."""
    from torch_nntile.training import cross_entropy

    logits = model(input_ids)
    return cross_entropy(logits, labels, reduction="mean")


def save_hf_checkpoint(
    path: Path,
    *,
    model,
    config: GPT2Config,
    seed: int,
    epoch: int,
    global_step: int,
) -> None:
    """Save NNTile model weights as an HF-format ``checkpoint.pt``."""
    from torch_nntile.nn.model.gpt2_hf_loader import \
        export_gpt2_lm_head_to_hf_state_dict
    from torch_nntile.nn.model.gpt2_minimal import GPT2LMHead
    from torch_nntile.training import clone_model_weights

    weights = clone_model_weights(model)
    cpu_model = GPT2LMHead(config).float()
    cpu_model.load_state_dict(weights)
    hf_state = export_gpt2_lm_head_to_hf_state_dict(cpu_model, config=config)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": hf_state,
        "config": config.to_dict(),
        "seed": seed,
        "epoch": epoch,
        "global_step": global_step,
        "device": "nntile",
        "optimizer_state_dict": None,
        "model_impl": "gpt2_minimal",
    }
    torch.save(payload, path)
    print(f"Saved HF-format checkpoint to {path}")


def inherited_nnhaul_env() -> dict[str, str]:
    """The ``NNHAUL_*`` variables the process was started with.

    A simulation report echoes them, so that a result is on record with
    the environment it ran in. The profile path is the one a replay must
    set; a replay leaves the others unset, as the harvested run did: a
    memory cap too small for the workload ends a simulated run, and a
    chunk class changes a key by the chunks it counts: those of the
    gate's profile, whose buffers are one chunk each, only once a tile
    stops fitting one chunk.
    """
    return {
        name: value
        for name, value in os.environ.items()
        if name.startswith("NNHAUL_")
    }


def simulation_report(
    result: dict,
    command_line: list[str],
    environment: dict[str, str],
    ncuda: int,
) -> dict:
    """Summarize :func:`torch_nntile.simulation_result` for a JSON file.

    Ops are counted by kind and by lane over the whole run. An act the
    profile has no entry for is modeled at zero with an infinite rmse,
    and nothing else says so: those acts are listed here, by lane and
    kind. Not listed are the host acts of a publish or a gather, which
    the engine prices at zero by protocol and the profile never names.
    A non-finite number is written as its name, since JSON has no
    literal for it.
    """
    lane_names = {lane["lane"]: lane["name"] for lane in result["lanes_full"]}
    ops_by_kind: dict[str, int] = {}
    ops_by_lane: dict[str, dict[str, int]] = {}
    unpriced: dict[tuple[str, str], int] = {}
    for op in result["trace"]:
        kind = str(op["kind"])
        lane = lane_names.get(op["lane"], f"lane({op['lane']})")
        ops_by_kind[kind] = ops_by_kind.get(kind, 0) + 1
        lane_kinds = ops_by_lane.setdefault(lane, {})
        lane_kinds[kind] = lane_kinds.get(kind, 0) + 1
        if not math.isfinite(float(op["rmse"])):
            key = (lane, kind)
            unpriced[key] = unpriced.get(key, 0) + 1
    workers = max(1, int(ncuda))
    return {
        "command_line": list(command_line),
        "environment": dict(environment),
        # NNHaul numbers the compute workers' nodes first and the host
        # last; the worker this script describes is one CUDA worker.
        "devices": {
            **{str(node): "cuda" for node in range(workers)},
            str(workers): "host",
        },
        "plans": len(result["plans"]),
        "ops_by_kind": dict(sorted(ops_by_kind.items())),
        "ops_by_lane": {
            lane: dict(sorted(kinds.items()))
            for lane, kinds in sorted(ops_by_lane.items())
        },
        "unpriced_acts": [
            {"lane": lane, "kind": kind, "count": unpriced[lane, kind]}
            for lane, kind in sorted(unpriced)
        ],
        "run_makespan": json_number(result["run_makespan"]),
        "run_makespan_rmse": json_number(result["run_makespan_rmse"]),
    }


def json_number(value: float) -> float | str:
    """A float for a JSON report; a non-finite one as its name."""
    value = float(value)
    return value if math.isfinite(value) else repr(value)


def train_nntile(
    args: argparse.Namespace,
    command_line: list[str],
    environment: dict[str, str],
) -> int:
    from torch_nntile.training import SGD

    (
        config,
        cpu_model,
        seed,
        start_epoch,
        global_step,
        data_seed,
        ckpt,
    ) = load_train_state(args)
    sequences = build_train_sequences(config, args, data_seed)
    print(
        f"Device=nntile (GPT2LMHead)  sequences={sequences.shape[0]}  "
        f"seq_len={args.seq_len}  batch_size={args.batch_size}  "
        f"data_seed={data_seed}"
    )
    if args.simulate:
        print(
            "NNHaul workers: one compute worker, simulated: every plan is "
            "built and timed, no kernel runs and no value is computed; "
            "the timing lines below are the simulation's own wall times"
        )
    else:
        print("NNHaul workers: one compute worker")

    epoch_batches_cpu = prepare_epoch_batches_cpu(
        sequences,
        batch_size=args.batch_size,
        seed=seed,
        start_epoch=start_epoch,
        epochs=args.epochs,
        shuffle=not args.no_shuffle,
    )
    n_input_elems, n_label_elems = count_batch_elems(epoch_batches_cpu)

    torch_nntile.init_context(
        ncuda=args.ncuda,
        verbose=int(args.verbose),
        cpu_fallback=False,
        simulate=args.simulate,
    )

    try:
        print("Prefetching batches + model to nntile...")
        t_pre0 = time.perf_counter()
        with torch.no_grad():
            # Short runs prefetch all batches (the historical fast path).
            # Long runs keep batches on the host: preloading every step
            # would pin one chunk per tensor and exhaust the device arena
            # on runs with >~1000 steps. Move such a step's batches just
            # before record.
            total_batches = sum(len(e) for e in epoch_batches_cpu)
            preload_all = total_batches <= 256
            if preload_all:
                epoch_batches = preload_batches_to_nntile(epoch_batches_cpu)
            else:
                epoch_batches = epoch_batches_cpu
            model = cpu_model.to("nntile")
        prefetch_s = time.perf_counter() - t_pre0
        print(
            f"timing host->nntile prefetch: {prefetch_s:.3f}s "
            f"(input elems {n_input_elems}, label elems {n_label_elems}, "
            f"+ model)"
        )
        # Seal ingress scatters now so the train compile is O(steps),
        # not O(model+batches).
        torch_nntile.compile_graph()
        torch_nntile.run()
        del cpu_model
        del epoch_batches_cpu
        for param in model.parameters():
            param.requires_grad_(True)

        batch_sizes = sorted(
            {
                int(inputs.size(0))
                for epoch_data in epoch_batches
                for inputs, _labels in epoch_data
            }
        )
        model.warm_sequence_caches(
            batch_sizes=batch_sizes,
            seq_len=int(args.seq_len),
            device="nntile",
        )
        print(
            "Cached position_ids / causal_mask on nntile for "
            f"batch_sizes={batch_sizes}, seq_len={args.seq_len}"
        )
        if torch_nntile.has_pending_graph():
            torch_nntile.compile_graph()
            torch_nntile.run()
        torch_nntile.wait()

        optimizer = SGD(
            [p for p in model.parameters() if p.requires_grad],
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
        )
        if ckpt is not None and ckpt.get("optimizer_state_dict") is not None:
            print(
                "Note: nntile SGD velocity is not restored from checkpoint; "
                "weights were loaded."
            )

        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = output_dir / "checkpoint.pt"
        end_epoch = start_epoch + args.epochs

        print("\nTraining on nntile (GPT2LMHead)...")
        if args.wait_after_run:
            print(
                "Per-iter record, compile_graph, run, wait "
                "(wait joins this run; no overlap with record/compile)"
            )
        elif args.pipelined_issue:
            print(
                "Per-iter record, compile_graph, run, join_predecessor "
                "(previous GPU work + D2H drain overlap record/compile)"
            )
        else:
            print(
                "Per-iter record, compile_graph, wait, run "
                "(wait joins the previous run)"
            )
        optimizer.zero_grad(set_to_none=True)
        last_loss: torch.Tensor | None = None
        last_inputs: torch.Tensor | None = None
        last_labels: torch.Tensor | None = None
        n_steps = sum(len(epoch_data) for epoch_data in epoch_batches)
        record_nntile_s = 0.0
        record_torch_s = 0.0
        compile_s = 0.0
        run_s = 0.0
        wait_s = 0.0
        t_train0 = wait_then_start_timer(torch_nntile)
        print(
            "timing nntile train wall t0: GPU idle, "
            "clock includes first record through final wait",
            flush=True,
        )
        print(f"timing nntile train window start epoch={time.time():.6f}")
        first_record_logged = False
        # Group the minibatches into optimizer steps: each group records
        # accum_steps forward+backward passes (gradients accumulate),
        # then ONE optimizer step and ONE compile/wait/run.
        flat_batches = []
        for epoch_data in epoch_batches:
            for batch_idx in range(len(epoch_data)):
                inputs, labels = epoch_data[batch_idx]
                epoch_data[batch_idx] = None
                flat_batches.append((inputs, labels))
        accum = max(1, int(args.accum_steps))
        opt_steps = (len(flat_batches) + accum - 1) // accum
        n_steps = opt_steps
        for step_idx in range(opt_steps):
            lo = step_idx * accum
            hi = min(lo + accum, len(flat_batches))
            optimizer.zero_grad(set_to_none=True)
            t_iter0 = time.perf_counter()
            nntile_t0 = torch_nntile.record_nntile_seconds()
            t_record0 = time.perf_counter()
            step_loss = None
            inputs = None
            labels = None
            for k in range(lo, hi):
                inputs, labels = flat_batches[k]
                if inputs.device.type != "nntile":
                    inputs = inputs.to("nntile")
                    labels = labels.to("nntile")
                loss = causal_lm_loss_nntile(model, inputs, labels)
                loss.backward()
                step_loss = loss.detach()
                del loss
                flat_batches[k] = None
            # One optimizer update over the accumulated gradients.
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            record_wall_s = time.perf_counter() - t_record0
            if not first_record_logged:
                print(
                    "timing nntile elapsed after first record: "
                    f"{time.perf_counter() - t_train0:.3f}s "
                    "(must be > 0 if the wall includes that record)",
                    flush=True,
                )
                first_record_logged = True
            step_nntile_s = max(
                0.0,
                torch_nntile.record_nntile_seconds() - nntile_t0,
            )
            step_torch_s = max(0.0, record_wall_s - step_nntile_s)
            record_nntile_s += step_nntile_s
            record_torch_s += step_torch_s
            if accum > 1 or args.pipelined_issue:
                # Pipelined order: issue this optimizer step, then join
                # the PREVIOUS one. The next step's record/compile/issue
                # overlaps the previous step's GPU work (and its D2H
                # offload drain), so the GPU never idles on the host.
                t0 = time.perf_counter()
                torch_nntile.compile_graph()
                dc = time.perf_counter() - t0
                t0 = time.perf_counter()
                torch_nntile.run()
                dr = time.perf_counter() - t0
                t0 = time.perf_counter()
                torch_nntile.join_predecessor()
                dw = time.perf_counter() - t0
            elif args.wait_after_run:
                dc, dw, dr = compile_run_wait_iter(torch_nntile)
            else:
                dc, dw, dr = compile_wait_run_iter(torch_nntile)
            compile_s += dc
            wait_s += dw
            run_s += dr
            global_step += 1
            is_last = step_idx == opt_steps - 1
            if is_last:
                if not args.wait_after_run or accum > 1 or (
                    args.pipelined_issue
                ):
                    extra_wait = wait_end(torch_nntile)
                    wait_s += extra_wait
                    dw += extra_wait
                last_loss = step_loss
                last_inputs = inputs
                last_labels = labels
            else:
                del step_loss
            print_nntile_iter_timings(
                global_step,
                n_steps,
                step_nntile_s,
                step_torch_s,
                dc,
                dr,
                dw,
                prep_compute=args.wait_after_run,
                iter_wall_s=time.perf_counter() - t_iter0,
            )
        train_wall_s = time.perf_counter() - t_train0
        print(f"timing nntile train window end epoch={time.time():.6f}")
        if args.verbose:
            torch_nntile.print_info()
        if last_loss is None:
            raise RuntimeError("train_nntile: no steps ran")
        with torch.no_grad():
            # The same readout as a real run, so that a simulated run
            # replays the real op sequence; a simulated value is nothing.
            loss_value = float(last_loss.to("cpu").item())
        del last_loss
        print_nntile_phase_timings(
            record_nntile_s, record_torch_s, compile_s, run_s, wait_s
        )
        if args.wait_after_run:
            print_nntile_prep_compute(
                record_nntile_s + record_torch_s + compile_s,
                run_s + wait_s,
            )
        if args.simulate:
            print(
                f"[nntile] final loss: not computed (simulated run)  "
                f"steps={global_step}"
            )
        else:
            print(
                f"[nntile] final loss={loss_value:.6f}  steps={global_step}"
            )
        print(
            f"timing nntile train wall "
            f"(loop through final wait, loss readout after): "
            f"{train_wall_s:.3f}s ({args.epochs} epochs)"
        )

        if not args.no_save_checkpoint:
            if args.simulate:
                print("No checkpoint: a simulated run computes no weights")
            else:
                save_hf_checkpoint(
                    ckpt_path,
                    model=model,
                    config=config,
                    seed=seed,
                    epoch=end_epoch,
                    global_step=global_step,
                )
        if last_inputs is None or last_labels is None:
            raise RuntimeError("train_nntile: missing last batch")
        print(
            "Isolated extra step after loss (not in train wall; "
            "GPU idle, sequential record/compile/run/wait)"
        )

        def _record_isolated() -> None:
            loss = causal_lm_loss_nntile(
                model, last_inputs, last_labels
            )
            loss.backward()
            optimizer.step()
            del loss
            optimizer.zero_grad(set_to_none=True)

        measure_isolated_nntile_iter(torch_nntile, _record_isolated)

        if args.simulation_report:
            # After the last op of the run, before the context (and with
            # it the simulation's products) goes.
            report = simulation_report(
                torch_nntile.simulation_result(),
                command_line,
                environment,
                args.ncuda,
            )
            report_path = Path(args.simulation_report)
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(
                json.dumps(report, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            print(f"[nntile] simulation report: {report_path}")
    finally:
        torch_nntile.shutdown_context()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser(
        "train",
        help="Train NNTile GPT-2 on a tiny synthetic token stream",
    )
    train.add_argument(
        "--seed",
        type=int,
        default=None,
        help="RNG seed (required when training from scratch)",
    )
    train.add_argument(
        "--data-seed",
        type=int,
        default=None,
        help=(
            "Seed for the synthetic token stream "
            "(default: same as --seed / checkpoint seed)"
        ),
    )
    train.add_argument(
        "--checkpoint",
        default="",
        help="Resume weights from this HF-format checkpoint",
    )
    train.add_argument(
        "--config",
        default=str(_default_config_path()),
        help="GPT-2 JSON config path",
    )
    train.add_argument("--output-dir", required=True)
    train.add_argument(
        "--no-save-checkpoint",
        action="store_true",
        help="Skip writing checkpoint.pt (benchmark / overhead runs)",
    )
    train.add_argument("--epochs", type=int, default=1)
    train.add_argument(
        "--accum-steps",
        type=int,
        default=1,
        help="minibatches recorded per optimizer step (gradient accumulation)",
    )
    train.add_argument("--lr", type=float, default=1e-3)
    train.add_argument("--momentum", type=float, default=0.0)
    train.add_argument("--weight-decay", type=float, default=0.0)
    train.add_argument(
        "--seq-len",
        type=int,
        default=32,
        help=(
            "Length of input_ids / labels after the causal split "
            "(packed examples use seq_len+1 tokens; default 32)"
        ),
    )
    train.add_argument("--batch-size", type=int, default=4)
    train.add_argument(
        "--max-sequences",
        type=int,
        default=64,
        help=(
            "Number of packed sequences in the synthetic dataset "
            "(default 64)"
        ),
    )
    train.add_argument(
        "--no-shuffle",
        action="store_true",
        help="Disable per-epoch shuffle",
    )
    train.add_argument(
        "--ncuda",
        type=int,
        default=-1,
        help="NNHaul CUDA workers",
    )
    train.add_argument(
        "--wait-after-run",
        action="store_true",
        help=(
            "Wait() immediately after each run() so record "
            "and compile do not overlap GPU work. Prints prep vs compute."
        ),
    )
    train.add_argument(
        "--pipelined-issue",
        action="store_true",
        help=(
            "Per-iteration pipelined order (record, compile, run, "
            "join_predecessor): the previous step's GPU work and its "
            "D2H offload drain overlap this step's record/compile/issue."
        ),
    )
    train.add_argument(
        "--verbose",
        action="store_true",
        help=(
            "Verbose NNTile context logging; also print_info() "
            "after run()+wait()"
        ),
    )
    train.add_argument(
        "--simulate",
        action="store_true",
        help=(
            "Simulate-only run: NNHaul builds and times every plan from "
            "the profile at NNHAUL_PROFILE_PATH (set it: left unset, the "
            "engine reads its default profile); no kernel runs and no "
            "value is computed"
        ),
    )
    train.add_argument(
        "--simulation-report",
        default="",
        metavar="PATH",
        help=(
            "With --simulate: write what the simulation did as JSON to "
            "this path (plan and op counts, unpriced acts, makespan)"
        ),
    )

    compare = sub.add_parser(
        "compare",
        help="Print relative Frobenius norms between two HF-format checkpoints",
    )
    compare.add_argument("--checkpoint-a", required=True)
    compare.add_argument("--checkpoint-b", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    # Read first: init_context(simulate=True) sets NNHAUL_SIMULATE, and a
    # report echoes what the process was given, not what it set.
    environment = inherited_nnhaul_env()
    command_line = [sys.argv[0], *(sys.argv[1:] if argv is None else argv)]
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "train" and args.simulation_report and not args.simulate:
        parser.error(
            "--simulation-report describes a simulated run: pass --simulate"
        )
    if args.command == "compare":
        return compare_checkpoints(
            Path(args.checkpoint_a),
            Path(args.checkpoint_b),
        )
    if args.command == "train":
        if not args.checkpoint and args.seed is None:
            raise SystemExit("--seed is required when training from scratch")
        return train_nntile(args, command_line, environment)
    raise SystemExit(f"unknown command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
