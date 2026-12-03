# @copyright (c) 2026-present Skolkovo Institute of Science and Technology
#                              (Skoltech), Russia. All rights reserved.
#
# @file torch_nntile/tests/test_executiond_cli.py
# Experimental remote engine: nntile-executiond launcher cases (10.2).
# @version 2.0.0

from __future__ import annotations

import signal
import socket
import subprocess

import pytest
from _remote_test_utils import DAEMON, kill_daemon, start_daemon, stop_daemon
from conftest import subprocess_environ


def _run(args: list[str], *, env: dict[str, str] | None = None,
         timeout: float = 120.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        DAEMON + args,
        capture_output=True,
        text=True,
        env=subprocess_environ(**(env or {})),
        timeout=timeout,
        check=False,
    )


def test_help_exits_zero():
    proc = _run(["--help"])
    assert proc.returncode == 0
    assert "usage: nntile-executiond" in proc.stdout
    assert "--listen" in proc.stdout


@pytest.mark.parametrize(
    "args,env",
    [
        ([], {"NNTILE_DRIVER_LISTEN": "/tmp/ignored.sock"}),
        ([], {}),
        (["--unknown"], {}),
        (["--listen"], {}),
    ],
)
def test_usage_errors_exit_64(args, env):
    proc = _run(args, env=env)
    assert proc.returncode == 64, proc.stderr
    assert "usage: nntile-executiond" in proc.stderr


def test_relative_socket_path_is_bad_address():
    proc = _run(["--listen", "relative.sock"])
    assert proc.returncode == 64, proc.stderr


def test_bad_tcp_port_is_bad_address():
    proc = _run(["--listen", "127.0.0.1:99999"])
    assert proc.returncode == 64, proc.stderr


def test_missing_parent_directory_exits_3(tmp_path):
    listen = str(tmp_path / "missing" / "engine.sock")
    proc = _run(["--listen", listen])
    assert proc.returncode == 3, proc.stderr
    assert proc.stderr.strip()


def test_second_daemon_on_a_live_socket_exits_3(tmp_path):
    listen = str(tmp_path / "live.sock")
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(listen)
    listener.listen(1)
    try:
        proc = _run(["--listen", listen])
    finally:
        listener.close()
    assert proc.returncode == 3, proc.stderr


def test_sigterm_idle_daemon_exits_zero(tmp_path):
    listen = str(tmp_path / "term.sock")
    proc = start_daemon(listen)
    try:
        rc = stop_daemon(proc, signal.SIGTERM)
    finally:
        kill_daemon(proc)
    assert rc == 0


def test_sigint_idle_daemon_exits_zero(tmp_path):
    listen = str(tmp_path / "int.sock")
    proc = start_daemon(listen)
    try:
        rc = stop_daemon(proc, signal.SIGINT)
    finally:
        kill_daemon(proc)
    assert rc == 0
