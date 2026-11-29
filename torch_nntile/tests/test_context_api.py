# @copyright (c) 2026-present Skolkovo Institute of Science and Technology
#                              (Skoltech), Russia. All rights reserved.
#
# @file torch_nntile/tests/test_context_api.py
# Public init_context signature after the 2.0 API break.
# @version 2.0.0

from __future__ import annotations

import inspect
import subprocess
import sys
import textwrap

import pytest
from conftest import subprocess_environ

import torch_nntile


def test_init_context_has_no_cpu_or_ooc_arguments():
    params = inspect.signature(torch_nntile.init_context).parameters
    assert "ncpu" not in params
    assert "ooc_enabled" not in params
    assert "ooc_path" not in params
    assert "ooc_size" not in params
    with pytest.raises(TypeError):
        torch_nntile.init_context(ncpu=1)


def test_init_context_rejects_more_than_one_cuda_worker_in_child():
    script = textwrap.dedent(
        """
        import torch_nntile
        try:
            torch_nntile.init_context(ncuda=2)
        except RuntimeError as exc:
            assert "one CUDA worker" in str(exc), str(exc)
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
