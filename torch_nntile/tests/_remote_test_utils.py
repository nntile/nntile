# @copyright (c) 2026-present Skolkovo Institute of Science and Technology
#                              (Skoltech), Russia. All rights reserved.
#
# @file torch_nntile/tests/_remote_test_utils.py
# Helpers for the experimental remote-engine tests (10.2).
# @version 2.0.0

"""Start the real daemon and run client code in a clean subprocess.

The pytest process owns an NNHaul context (conftest), so every client
scenario runs in its own process: the client must see no local engine.
"""

from __future__ import annotations

import json
import os
import queue
import select
import signal
import socket
import struct
import subprocess
import sys
import threading
import time

from conftest import subprocess_environ

DAEMON = [sys.executable, "-m", "torch_nntile.executiond"]
DAEMON_TIMEOUT = 120.0


def readline_with_timeout(stream, timeout: float) -> str:
    result: queue.Queue[str] = queue.Queue(maxsize=1)

    def _read() -> None:
        result.put(stream.readline())

    thread = threading.Thread(target=_read, daemon=True)
    thread.start()
    try:
        return result.get(timeout=timeout)
    except queue.Empty:
        return ""


def start_daemon(
    listen: str,
    *,
    extra_env: dict[str, str] | None = None,
    timeout: float = DAEMON_TIMEOUT,
) -> subprocess.Popen[str]:
    """Start ``python -m torch_nntile.executiond`` and wait for its line."""
    env = subprocess_environ(**(extra_env or {}))
    proc = subprocess.Popen(
        DAEMON + ["--listen", listen],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
        env=env,
    )
    line = readline_with_timeout(proc.stdout, timeout)
    if not line:
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        stderr = proc.stderr.read() if proc.stderr is not None else ""
        raise AssertionError(
            f"daemon did not become ready (rc={proc.returncode}): {stderr}"
        )
    event = json.loads(line)
    assert event == {"event": "listening", "listen": listen}, event
    # Assert "exactly one stdout line" without ever blocking on a live pipe:
    # poll with a zero timeout. A second line (or any buffered byte) is a bug.
    readable, _, _ = select.select([proc.stdout], [], [], 0)
    assert not readable, "daemon printed more than one stdout line"
    return proc


def read_daemon_trace(proc: subprocess.Popen[str], timeout: float = 2.0) -> str:
    """Return the daemon's stderr trace lines available so far (never blocks)."""
    chunks: list[bytes] = []
    deadline = time.monotonic() + timeout
    fd = proc.stderr.fileno() if proc.stderr is not None else None
    if fd is None:
        return ""
    while time.monotonic() < deadline:
        readable, _, _ = select.select([fd], [], [], 0.05)
        if not readable:
            if proc.poll() is not None:
                break
            continue
        chunk = os.read(fd, 1 << 16)
        if not chunk:
            break
        chunks.append(chunk)
    return b"".join(chunks).decode("utf-8", "replace")


def stop_daemon(
    proc: subprocess.Popen[str],
    sig: int = signal.SIGTERM,
    timeout: float = 60.0,
) -> int:
    if proc.poll() is None:
        proc.send_signal(sig)
    return proc.wait(timeout=timeout)


def kill_daemon(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is None:
        proc.kill()
    proc.wait(timeout=30)


def run_client(
    script: str,
    *,
    extra_env: dict[str, str] | None = None,
    timeout: float = 600.0,
) -> subprocess.CompletedProcess[str]:
    env = subprocess_environ(**(extra_env or {}))
    return subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=env,
        timeout=timeout,
        check=False,
    )


def assert_client_ok(proc: subprocess.CompletedProcess[str]) -> str:
    assert proc.returncode == 0, (
        f"client failed rc={proc.returncode}\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    return proc.stdout


def free_tcp_address() -> str:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    finally:
        sock.close()
    return f"127.0.0.1:{port}"


def wait_for_path(path: str, timeout: float = 30.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not path:
            return
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
                probe.connect(path)
                return
        except OSError:
            time.sleep(0.05)
    raise AssertionError(f"daemon socket {path!r} never appeared")


def _wire_connect(address: str) -> socket.socket:
    if address.startswith("/"):
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.connect(address)
        return sock
    host, _, port = address.rpartition(":")
    return socket.create_connection((host, int(port)))


def _wire_recv_exact(sock: socket.socket, size: int) -> bytes:
    chunks: list[bytes] = []
    while size:
        chunk = sock.recv(size)
        if not chunk:
            raise EOFError("daemon closed the connection")
        chunks.append(chunk)
        size -= len(chunk)
    return b"".join(chunks)


def _wire_recv_frame(sock: socket.socket):
    head_len, body_len = struct.unpack("!II", _wire_recv_exact(sock, 8))
    head = _wire_recv_exact(sock, head_len) if head_len else b""
    body = _wire_recv_exact(sock, body_len) if body_len else b""
    return json.loads(head), body


def _wire_send_frame(sock: socket.socket, header: dict, payload: bytes = b""):
    head = json.dumps(header).encode("utf-8")
    sock.sendall(struct.pack("!II", len(head), len(payload)))
    sock.sendall(head)
    sock.sendall(payload)


def raw_flush_reply(
    address: str,
    phase_ir: dict,
    *,
    close_write: bool = False,
) -> dict:
    """Handshake, send one Flush and return the daemon's reply header."""
    with _wire_connect(address) as sock:
        _wire_send_frame(sock, {"type": "Handshake", "protocol_version": 2})
        reply, _ = _wire_recv_frame(sock)
        assert reply.get("type") == "HandshakeOk", reply
        _wire_send_frame(
            sock,
            {
                "type": "Flush",
                "phase_ir": phase_ir,
                "gather_ids": [],
                "invalidate_ids": [],
            },
        )
        if close_write:
            sock.shutdown(socket.SHUT_WR)
        reply, _ = _wire_recv_frame(sock)
    return reply
