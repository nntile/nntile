# @copyright (c) 2026-present Skolkovo Institute of Science and Technology
#                              (Skoltech), Russia. All rights reserved.
#
# @file torch_nntile/tests/test_trace_plan_stats.py
# The counts of a run's trace that the simulation fixtures cite, on a
# trace small enough to count by hand.
# @version 2.0.0

import importlib.util
import sys
from pathlib import Path

import pytest

_tool_path = Path(__file__).resolve().parent.parent / "tools" / "trace_plan_stats.py"
_spec = importlib.util.spec_from_file_location("trace_plan_stats", _tool_path)
assert _spec and _spec.loader
_trace_plan_stats = importlib.util.module_from_spec(_spec)
sys.modules["trace_plan_stats"] = _trace_plan_stats
_spec.loader.exec_module(_trace_plan_stats)

pytestmark = pytest.mark.sim


def op(plan_seq, position, kind, lane, lane_name=None, **extra):
    """One timed op of the trace: the engine writes a lane's name when it
    has one, and the size of what a copy moved."""
    args = {"plan_seq": plan_seq, "position": position, "kind": kind, "lane": lane}
    if lane_name is not None:
        args["lane_name"] = lane_name
    return {"ph": "X", "name": kind, "cat": "exec", "pid": 1, "tid": 1, "ts": 0, "dur": 1.0} | {
        "args": args | extra
    }


def host_op(plan_seq):
    return op(plan_seq, 0, "tile_op", 1, "exec(1)")


def upload_copy(plan_seq):
    return op(plan_seq, 0, "copy", 3, "chan(1,0)", bytes=64)


def test_counts_of_a_trace():
    events = [
        # The trace's own metadata lines carry no op.
        {"ph": "M", "name": "process_name", "pid": 1, "ts": 0, "args": {"name": "nnhaul"}},
        {"ph": "M", "name": "thread_name", "pid": 1, "tid": 1, "ts": 0, "args": {"name": "exec(1)"}},
        # An upload: a plan of one host op, then one of one copy down.
        host_op(0),
        upload_copy(1),
        # A copy alone is no upload: no host op came before it.
        upload_copy(2),
        # A plan of more than a host op is none of the upload's first half.
        host_op(3),
        op(3, 1, "tile_op", 0, "exec(0)"),
        # A host op alone is no upload's first half either: the next plan
        # holds no copy.
        host_op(4),
        op(5, 0, "tile_op", 0, "exec(0)"),
    ]
    # A training step: 100 tile ops and 3 copies, here on lanes that wrote
    # no name, so they are told apart by number.
    events += [op(6, i, "tile_op", 0) for i in range(100)]
    events += [op(6, 100 + i, "copy", 2, bytes=256) for i in range(3)]
    # One tile op short of a training step.
    events += [op(7, i, "tile_op", 0, "exec(0)") for i in range(99)]
    trace = {
        "traceEvents": events,
        "metadata": {"plan": {"batches": 7, "issued_ops": len(events) - 2}},
    }

    assert _trace_plan_stats.plan_stats(trace) == {
        "batches": 7,
        "plans_with_a_timed_op": 8,
        "ops_by_lane": {
            "exec(0)": {"tile_op": 101},
            "exec(1)": {"tile_op": 3},
            "lane(0)": {"tile_op": 100},
            "lane(2)": {"copy": 3},
            "chan(1,0)": {"copy": 2},
        },
        "upload_plan_pairs": 1,
        "host_op_only_plans": 2,
        "one_host_to_device_copy_plans": 2,
        "training_step_plans": [{"tile_op": 100, "copies": 3}],
    }


def test_cli_prints_the_counts(tmp_path, capsys):
    trace = {"traceEvents": [host_op(0)], "metadata": {}}
    trace_file = tmp_path / "trace.json"
    trace_file.write_text(str(trace).replace("'", '"'), encoding="utf-8")

    assert _trace_plan_stats.main([str(_tool_path), str(trace_file)]) == 0
    assert capsys.readouterr().out == (
        '{\n  "batches": null,\n  "plans_with_a_timed_op": 1,\n'
        '  "ops_by_lane": {\n    "exec(1)": {\n      "tile_op": 1\n    }\n  },\n'
        '  "upload_plan_pairs": 0,\n  "host_op_only_plans": 1,\n'
        '  "one_host_to_device_copy_plans": 0,\n  "training_step_plans": []\n}\n'
    )
