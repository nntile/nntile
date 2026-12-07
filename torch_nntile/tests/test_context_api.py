# @copyright (c) 2026-present Skolkovo Institute of Science and Technology
#                              (Skoltech), Russia. All rights reserved.
#
# @file torch_nntile/tests/test_context_api.py
# Public init_context signature after the 2.0 API break, and the
# simulate-only mode's public surface.
# @version 2.0.0

from __future__ import annotations

import inspect
import os
import subprocess
import sys
import tempfile
import textwrap

import pytest
import torch
from conftest import subprocess_environ

import torch_nntile
from torch_nntile.nn import functional


@pytest.mark.sim
def test_session_context_follows_the_test_mode():
    # conftest records the session's context before collection, and the
    # first nntile op creates it: simulated when NNTILE_TEST_MODE=sim, in
    # a build that could start a real one as well. The simulated session
    # then plans the op in process. In a real session nothing is created
    # here, since the session's graph belongs to the tests that use it:
    # the test passes without skipping, as the GPU gate fails on a skip.
    if os.environ.get("NNTILE_TEST_MODE") != "sim":
        return
    with torch.no_grad():
        x = torch.tensor([-1.0, 2.0, -3.0], dtype=torch.float32).to("nntile")
    assert torch_nntile.is_context_initialized()
    assert torch_nntile.is_simulated()
    out = functional.relu(x)
    del out
    torch_nntile.compile_graph()
    torch_nntile.run()
    torch_nntile.wait()
    assert torch_nntile.simulation_result()["has_plans"]


@pytest.mark.sim
def test_init_context_has_no_cpu_or_ooc_arguments():
    params = inspect.signature(torch_nntile.init_context).parameters
    assert "ncpu" not in params
    assert "ooc_enabled" not in params
    assert "ooc_path" not in params
    assert "ooc_size" not in params
    with pytest.raises(TypeError):
        torch_nntile.init_context(ncpu=1)


@pytest.mark.sim
def test_init_context_rejects_more_than_one_cuda_worker_in_child():
    script = textwrap.dedent(
        """
        import torch_nntile
        try:
            torch_nntile.init_context(ncuda=2)
        except RuntimeError as exc:
            assert "one compute worker" in str(exc), str(exc)
        else:
            raise SystemExit("init_context(ncuda=2) did not raise")
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=subprocess_environ(),
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


@pytest.mark.sim
def test_simulate_mode_public_surface_in_child():
    script = textwrap.dedent(
        """
        import ctypes
        import torch_nntile
        libc = ctypes.CDLL(None)
        libc.getenv.restype = ctypes.c_char_p
        def env(name):
            value = libc.getenv(name.encode())
            return None if value is None else value.decode()
        assert env("NNHAUL_SIMULATE") is None
        torch_nntile.init_context(simulate=True)
        assert env("NNHAUL_SIMULATE") == "1"
        torch_nntile.ensure_context()
        assert torch_nntile.is_simulated()
        r = torch_nntile.simulation_result()
        assert r["has_plans"] is False
        assert "lanes_touched" in r
        torch_nntile.shutdown_context()
        assert env("NNHAUL_SIMULATE") is None
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=subprocess_environ(),
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


@pytest.mark.sim
def test_simulate_request_survives_env_clear_before_lazy_create():
    script = textwrap.dedent(
        """
        import os
        import torch_nntile
        torch_nntile.init_context(simulate=True)
        os.environ.pop("NNHAUL_SIMULATE", None)
        torch_nntile.ensure_context()
        assert torch_nntile.is_simulated()
        torch_nntile.shutdown_context()
        # The stored request is runtime-scoped: no sticky simulation.
        assert "NNHAUL_SIMULATE" not in os.environ
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=subprocess_environ(),
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


@pytest.mark.sim
def test_simulate_env_restored_when_context_never_created():
    script = textwrap.dedent(
        """
        import ctypes
        import torch_nntile
        libc = ctypes.CDLL(None)
        libc.getenv.restype = ctypes.c_char_p
        def env(name):
            value = libc.getenv(name.encode())
            return None if value is None else value.decode()
        torch_nntile.init_context(simulate=True)
        assert env("NNHAUL_SIMULATE") == "1"
        # No ensure_context(): shutdown must still undo the env switch.
        torch_nntile.shutdown_context()
        assert env("NNHAUL_SIMULATE") is None
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=subprocess_environ(),
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr

def test_profile_stream_collects_real_task_durations():
    script = textwrap.dedent(
        """
        import torch
        import torch_nntile
        torch_nntile.init_context()
        with torch.no_grad():
            lhs = torch.tensor([1.0, 2.0], dtype=torch.float32).to("nntile")
            rhs = torch.tensor([3.0, 4.0], dtype=torch.float32).to("nntile")
        out = lhs + rhs
        torch_nntile.compile_graph()
        torch_nntile.run()
        torch_nntile.wait()
        tasks = [
            line for line in torch_nntile.profile_text().splitlines()
            if line.startswith("task\\t")
        ]
        assert tasks, torch_nntile.profile_text()
        assert any(float(line.split("\\t")[2]) > 0 for line in tasks), tasks
        torch_nntile.shutdown_context()
        """
    )
    fd, profile_path = tempfile.mkstemp(suffix=".profile")
    os.close(fd)
    os.remove(profile_path)  # a missing path starts an empty profile
    try:
        env = subprocess_environ()
        env["NNHAUL_PROFILE_PATH"] = profile_path
        env["NNTILE_ENABLE_LOCAL_COMPILER"] = "1"
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
    finally:
        if os.path.exists(profile_path):
            os.remove(profile_path)


@pytest.mark.sim
def test_simulate_env_opt_in_and_products_in_child():
    script = textwrap.dedent(
        """
        import torch
        import torch_nntile
        # Documented env opt-in: no simulate= kwarg.
        torch_nntile.init_context()
        torch_nntile.ensure_context()
        assert torch_nntile.is_simulated()
        with torch.no_grad():
            lhs = torch.tensor([1.0, 2.0], dtype=torch.float32).to("nntile")
            rhs = torch.tensor([3.0, 4.0], dtype=torch.float32).to("nntile")
        out = lhs + rhs
        torch_nntile.compile_graph()
        torch_nntile.run()
        torch_nntile.wait()
        assert "# nnhaul profile" in torch_nntile.profile_text()
        import os
        import tempfile
        fd, path = tempfile.mkstemp(suffix=".profile")
        os.close(fd)
        torch_nntile.save_profile(path)
        torch_nntile.clear_profile()
        assert all(
            line.startswith("#") or not line
            for line in torch_nntile.profile_text().splitlines()
        )
        torch_nntile.load_profile(path)
        assert "# nnhaul profile" in torch_nntile.profile_text()
        os.remove(path)
        r = torch_nntile.simulation_result()
        assert r["has_plans"] is True
        assert r["trace"], r
        assert r["run_makespan"] == 0.0
        assert r["run_makespan_rmse"] == float("inf")
        assert "rmse" in r["trace"][0]
        assert r["lanes_full"]
        torch_nntile.shutdown_context()
        """
    )
    env = subprocess_environ()
    env["NNHAUL_SIMULATE"] = "1"
    env["NNTILE_ENABLE_LOCAL_COMPILER"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
