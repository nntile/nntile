# @copyright (c) 2026-present Skolkovo Institute of Science and Technology
#                              (Skoltech), Russia. All rights reserved.
#
# @file torch_nntile/tests/test_trace_plan_stats.py
# The counts of a run's trace that the simulation fixtures cite, on a
# trace small enough to count by hand, and on one the engine writes.
# @version 2.0.0

import importlib.util
import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
from conftest import subprocess_environ

_tool_path = Path(__file__).resolve().parent.parent / "tools" / "trace_plan_stats.py"
_spec = importlib.util.spec_from_file_location("trace_plan_stats", _tool_path)
assert _spec and _spec.loader
_trace_plan_stats = importlib.util.module_from_spec(_spec)
sys.modules["trace_plan_stats"] = _trace_plan_stats
_spec.loader.exec_module(_trace_plan_stats)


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


@pytest.mark.sim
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


@pytest.mark.sim
def test_plans_are_paired_by_number_not_by_the_file_s_order():
    # The engine sorts a trace by time. An upload is two plans that
    # follow each other by number, wherever the file lists their events.
    events = [host_op(0), upload_copy(1)]
    backwards = {"traceEvents": list(reversed(events)), "metadata": {}}

    assert _trace_plan_stats.plan_stats(backwards) == {
        "batches": None,
        "plans_with_a_timed_op": 2,
        "ops_by_lane": {"exec(1)": {"tile_op": 1}, "chan(1,0)": {"copy": 1}},
        "upload_plan_pairs": 1,
        "host_op_only_plans": 1,
        "one_host_to_device_copy_plans": 1,
        "training_step_plans": [],
    }


@pytest.mark.sim
def test_a_trace_that_lost_its_events_is_refused():
    # The engine writes into a trace the count of the ops it completed.
    # A trace with fewer events is not counted: its numbers would be
    # nobody's.
    events = [host_op(0), upload_copy(1)]
    plan = {"batches": 2, "issued_ops": 2, "fired_ops": 2, "reconcile_ok": True}
    whole = {"traceEvents": events, "metadata": {"plan": plan}}
    assert _trace_plan_stats.plan_stats(whole)["plans_with_a_timed_op"] == 2

    lost = {"traceEvents": events[:1], "metadata": {"plan": plan}}
    with pytest.raises(ValueError, match="the engine completed 2"):
        _trace_plan_stats.plan_stats(lost)


@pytest.mark.sim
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


def test_counts_a_trace_the_engine_wrote(tmp_path):
    # The tool reads the names the engine writes into a trace. The small
    # trace above is the test's own; this one is a real run's, with one
    # op, so a renamed field in the engine fails here and not at the next
    # refresh of a fixture.
    script = textwrap.dedent(
        """
        import torch
        import torch_nntile
        torch_nntile.init_context()
        with torch.no_grad():
            x = torch.tensor([-1.0, 2.0, -3.0], dtype=torch.float32).to("nntile")
        y = torch_nntile.nn.functional.relu(x)
        torch_nntile.compile_graph()
        torch_nntile.run()
        torch_nntile.wait()
        torch_nntile.shutdown_context()
        """
    )
    trace = tmp_path / "trace.json"
    env = subprocess_environ()
    env["NNHAUL_TRACE"] = str(trace)
    env["NNTILE_ENABLE_LOCAL_COMPILER"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=env,
        check=False,
        timeout=600,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert trace.is_file(), proc.stdout + proc.stderr

    written = json.loads(trace.read_text(encoding="utf-8"))
    stats = _trace_plan_stats.plan_stats(written)
    assert stats["plans_with_a_timed_op"] >= 1, stats
    assert stats["ops_by_lane"]["exec(0)"]["tile_op"] >= 1, stats
    # The metadata the tool reads beside the events: the engine's own
    # count of the ops it completed is the number of events counted.
    plan = written["metadata"]["plan"]
    assert stats["batches"] == plan["batches"]
    assert stats["batches"] >= 1
    counted = sum(count for lane in stats["ops_by_lane"].values() for count in lane.values())
    assert counted == plan["fired_ops"], (counted, plan)
