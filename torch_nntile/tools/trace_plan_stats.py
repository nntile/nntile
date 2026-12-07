# @copyright (c) 2026-present Skolkovo Institute of Science and Technology
#                              (Skoltech), Russia. All rights reserved.
#                2023-2026    Artificial Intelligence Research Institute
#                              (AIRI), Russia. All rights reserved.
#
# NNTile is software framework for fast training of big neural networks on
# distributed-memory heterogeneous systems with GPU acceleration.
#
# @file torch_nntile/tools/trace_plan_stats.py
# The counts of a real run's trace, by plan, that the simulation fixtures
# record beside their profile.
# @version 2.0.0

"""The counts of a real run's trace that the simulation fixtures cite.

Written for the trace of the GPU gate's GPT-2 smoke run (the harvest step
of nnhaul.yml), and kept as ``<gpu>.real.json`` beside
``torch_nntile/tests/fixtures/sim/<gpu>.profile``: batches, plans with a
timed op, ops by lane and kind, the upload plans and the training-step
plans. One compute worker is assumed, so the host is node 1.

usage: trace_plan_stats.py <trace.json>
"""

from __future__ import annotations

import collections
import json
import sys


def plan_stats(trace: dict) -> dict:
    """The counts of one trace, over the events that carry a plan."""
    per_plan: dict[int, collections.Counter] = collections.OrderedDict()
    for event in trace["traceEvents"]:
        args = event.get("args") or {}
        if "kind" not in args or "plan_seq" not in args:
            continue
        lane = args.get("lane_name") or f"lane({args['lane']})"
        counted = per_plan.setdefault(args["plan_seq"], collections.Counter())
        counted[(lane, args["kind"])] += 1

    totals: collections.Counter = collections.Counter()
    for counted in per_plan.values():
        totals.update(counted)

    plans = list(per_plan.values())
    host_op_only = [
        list(counted.items()) == [(("exec(1)", "tile_op"), 1)] for counted in plans
    ]
    one_upload = [
        list(counted.items()) == [(("chan(1,0)", "copy"), 1)] for counted in plans
    ]
    steps = []
    for counted in plans:
        tile_ops = sum(n for (_, kind), n in counted.items() if kind == "tile_op")
        copies = sum(n for (_, kind), n in counted.items() if kind == "copy")
        if tile_ops >= 100:
            steps.append({"tile_op": tile_ops, "copies": copies})

    by_lane: dict[str, dict[str, int]] = {}
    for (lane, kind), count in sorted(totals.items()):
        by_lane.setdefault(lane, {})[kind] = count
    return {
        "batches": (trace.get("metadata", {}).get("plan") or {}).get("batches"),
        "plans_with_a_timed_op": len(per_plan),
        "ops_by_lane": by_lane,
        # An upload: a plan of one host op, then one of one host-to-device
        # copy.
        "upload_plan_pairs": sum(
            1 for first, second in zip(host_op_only, one_upload[1:])
            if first and second
        ),
        "host_op_only_plans": sum(host_op_only),
        "one_host_to_device_copy_plans": sum(one_upload),
        "training_step_plans": steps,
    }


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    with open(argv[1], encoding="utf-8") as trace_file:
        trace = json.load(trace_file)
    print(json.dumps(plan_stats(trace), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
