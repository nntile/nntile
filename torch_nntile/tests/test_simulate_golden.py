# @copyright (c) 2026-present Skolkovo Institute of Science and Technology
#                              (Skoltech), Russia. All rights reserved.
#
# @file torch_nntile/tests/test_simulate_golden.py
# The GPT-2 smoke workload simulated against the checked-in cost profile:
# structure, completeness and a golden makespan.
# @version 2.0.0

"""Simulate the GPU gate's GPT-2 smoke run from a checked-in cost profile.

The profile is harvested from the real smoke run (``nnhaul.yml``) and
replayed here with the gate's command line and the gate's environment:
no chunk class, no memory cap, only ``NNHAUL_PROFILE_PATH``. The child
writes the simulation report, and this test checks what a missing
profile entry would hide: an unpriced act is modeled at zero and nothing
else says so. Structure and completeness are compared exactly, the
makespan within 1e-9 relative, against ``<fixture>.golden.json``.

``NNTILE_UPDATE_SIM_GOLDEN=1`` rewrites the golden file from the run; its
diff is reviewed like code. ``NNTILE_SIM_FIXTURE=<name>`` selects a
profile when the fixture directory has more than one.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import subprocess_environ

pytestmark = pytest.mark.sim

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "sim"
EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
MAKESPAN_RELATIVE_TOLERANCE = 1e-9
COMPARED = ("devices", "plans", "ops_by_kind", "ops_by_lane")


def fixture_profile() -> Path:
    """The directory's only profile, or the one ``NNTILE_SIM_FIXTURE`` names."""
    if name := os.environ.get("NNTILE_SIM_FIXTURE"):
        named = FIXTURES / name
        if not named.is_file():
            pytest.fail(f"NNTILE_SIM_FIXTURE={name!r}: no such file under {FIXTURES}")
        return named
    profiles = sorted(FIXTURES.glob("*.profile"))
    if len(profiles) != 1:
        pytest.fail(
            f"{FIXTURES} holds {len(profiles)} profiles; name one with "
            "NNTILE_SIM_FIXTURE"
        )
    return profiles[0]


def smoke_command(report: Path, output_dir: Path) -> list[str]:
    """The gate's GPT-2 smoke command line, then the two simulation flags."""
    return [
        sys.executable,
        str(EXAMPLES / "train_gpt2.py"),
        "train",
        "--config",
        str(EXAMPLES / "gpt2_hf_tiny_config.json"),
        "--seed", "0",
        "--seq-len", "32",
        "--batch-size", "2",
        "--max-sequences", "4",
        "--epochs", "1",
        "--no-save-checkpoint",
        "--output-dir", str(output_dir),
        "--ncuda", "1",
        "--pipelined-issue",
        "--simulate",
        "--simulation-report", str(report),
    ]


def child_environ(examples: Path, profile_copy: Path) -> dict[str, str]:
    """The harvest's environment: the test's own, with no ``NNHAUL_*``
    variable but the profile path.

    The profile is a copy: a simulated run saves the profile at shutdown
    if it was edited, and the checked-in one must not change.
    """
    env = subprocess_environ()
    for name in [name for name in env if name.startswith("NNHAUL_")]:
        del env[name]
    env["NNHAUL_PROFILE_PATH"] = str(profile_copy)
    # The example imports its sibling module; PYTHONSAFEPATH keeps the
    # script's directory off sys.path, so the directory is named here.
    # It holds no package, so nothing shadows the installed wheel.
    env["PYTHONPATH"] = os.pathsep.join(
        [str(examples), *env.get("PYTHONPATH", "").split(os.pathsep)]
    ).rstrip(os.pathsep)
    return env


def simulate(tmp_path: Path) -> tuple[dict, list[str], dict[str, str]]:
    """Run the workload once; return its report, the command, the environment."""
    profile = fixture_profile()
    profile_copy = tmp_path / profile.name
    shutil.copyfile(profile, profile_copy)
    report_path = tmp_path / "simulation-report.json"
    command = smoke_command(report_path, tmp_path / "gpt2-simulated")
    env = child_environ(EXAMPLES, profile_copy)
    proc = subprocess.run(
        command,
        capture_output=True,
        text=True,
        env=env,
        check=False,
        timeout=900,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert report_path.is_file(), proc.stdout + proc.stderr
    report = json.loads(report_path.read_text(encoding="utf-8"))
    return report, command, env


def test_gpt2_smoke_simulated(tmp_path):
    report, command, env = simulate(tmp_path)

    # The run was the replay it claims: the gate's command line (the
    # report holds the script's own argv, so the interpreter is not in
    # it), and the harvest's environment. The invoking pytest exports a
    # chunk class and memory caps; the replay runs under the harvested
    # run's, and the report shows that nothing else reached the child.
    assert report["command_line"] == command[1:], report["command_line"]
    assert report["environment"] == {
        "NNHAUL_PROFILE_PATH": env["NNHAUL_PROFILE_PATH"]
    }
    # Derived by the example from --ncuda, under the one-compute-worker
    # rule: what the report carries, not a reading of the engine.
    assert report["devices"] == {"0": "cuda", "1": "host"}

    # Structure: plans were built, and timed ops were counted. What the
    # counts are is compared with the golden file below.
    assert report["plans"] > 0, report
    assert sum(report["ops_by_kind"].values()) > 0, report

    golden = golden_of(Path(env["NNHAUL_PROFILE_PATH"]).name, report)

    # Completeness: no act went unpriced. A missing profile entry is
    # silent in the engine (mean 0, an infinite rmse); the report lists
    # such acts, and only the golden file can allow any, with a written
    # reason. The list is exact: an allowed act that no longer occurs is
    # stale, and the golden file is regenerated.
    allowed = {
        (act["lane"], act["kind"])
        for act in golden["allowed_unpriced_acts"]
    }
    unexpected = [
        act
        for act in report["unpriced_acts"]
        if (act["lane"], act["kind"]) not in allowed
    ]
    assert not unexpected, (
        f"acts with no entry in the profile (modeled at zero): {unexpected}"
    )
    stale = allowed - {
        (act["lane"], act["kind"]) for act in report["unpriced_acts"]
    }
    assert not stale, f"allowed acts that no longer occur: {sorted(stale)}"
    if not allowed:
        # With nothing allowed, every act was priced: a finite error. An
        # allowed act is modeled at zero with an infinite error, which the
        # run's error then carries.
        assert math.isfinite(float(report["run_makespan_rmse"])), report[
            "unpriced_acts"
        ]

    # The golden makespan: the simulator is deterministic (it draws no
    # random number), so the same profile and the same plans give the
    # same number up to floating-point evaluation order.
    for key in COMPARED:
        assert report[key] == golden[key], key
    assert math.isclose(
        report["run_makespan"],
        golden["run_makespan"],
        rel_tol=MAKESPAN_RELATIVE_TOLERANCE,
        abs_tol=0.0,
    ), (report["run_makespan"], golden["run_makespan"])


def golden_of(fixture_name: str, report: dict) -> dict:
    """The golden file beside the fixture.

    ``NNTILE_UPDATE_SIM_GOLDEN=1`` rewrites it from this run's report
    first. It holds what the test compares and an empty list of allowed
    unpriced acts: an entry on that list needs a written reason in the
    fixture directory, so regenerating drops the old entries.
    """
    golden_path = (FIXTURES / fixture_name).with_suffix(".golden.json")
    if os.environ.get("NNTILE_UPDATE_SIM_GOLDEN") == "1":
        golden_path.write_text(
            json.dumps(
                {key: report[key] for key in COMPARED}
                | {
                    "run_makespan": report["run_makespan"],
                    "allowed_unpriced_acts": [],
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
    if not golden_path.is_file():
        pytest.fail(
            f"no golden file {golden_path.name}: generate it with "
            "NNTILE_UPDATE_SIM_GOLDEN=1 and review its diff"
        )
    return json.loads(golden_path.read_text(encoding="utf-8"))
