# @copyright (c) 2026-present Skolkovo Institute of Science and Technology
#                              (Skoltech), Russia. All rights reserved.
#
# @file torch_nntile/torch_nntile/remote.py
# Experimental remote-engine client: wire v2 framing, one session, hooks.
# @version 2.0.0

"""Client for the remote NNTile execution daemon (experimental).

``connect()`` hands host copies and phase flushes to an
``nntile-executiond`` process instead of creating a local engine. The
public surface is :func:`connect`, :func:`disconnect`, :func:`is_remote`,
:class:`RemoteSession` and the two exception classes. Call ``connect()``
before the first nntile tensor operation: that operation would create the
local engine. This is a proof of concept, not a security boundary; see
``docs/remote-engine.md``.
"""

from __future__ import annotations

import json
import os
import socket
import struct
from typing import Any, Callable

from . import _C

# W-2 wire caps. They match nntile::kWireMaxHeader and
# nntile::kWireMaxPayload (nntile/include/nntile/remote_execution_driver.hh).
_MAX_HEADER = 64 * 1024 * 1024
_MAX_PAYLOAD = 2 * 1024 * 1024 * 1024
_PROTOCOL_VERSION = 2
_ENV = "NNTILE_DRIVER_LISTEN"

_KNOWN_TYPES = frozenset(
    {
        "Handshake",
        "HandshakeOk",
        "Ingress",
        "IngressDone",
        "Flush",
        "FlushDone",
        "Error",
    }
)
# W-3: only these frames may carry a payload.
_PAYLOAD_TYPES = frozenset({"Ingress", "FlushDone"})

_ITEMSIZE = {
    "float32": 4,
    "float64": 8,
    "float16": 2,
    "bfloat16": 2,
    "int64": 8,
    "bool": 1,
}

_FORK_MESSAGE = (
    "the session belongs to the parent process; a forked child cannot use "
    "torch_nntile - start a new process"
)
_NO_ADDRESS = "pass the daemon's address or set NNTILE_DRIVER_LISTEN"
_NO_ENGINE = (
    "call torch_nntile.shutdown_context(), then connect(); tensors created "
    "before are invalid"
)


class RemoteDriverError(RuntimeError):
    """A daemon error or a protocol violation; ``code`` names the wire code."""

    def __init__(self, message: str, code: str | None = None) -> None:
        super().__init__(message)
        self.code = code


class DriverUnavailableError(RemoteDriverError):
    """The daemon is unreachable or the connection ended; ``code`` is None."""

    def __init__(self, message: str) -> None:
        super().__init__(message, None)


class RemoteSession:
    """An installed remote session. Attributes are read-only by convention."""

    def __init__(
        self,
        listen: str,
        info: dict[str, Any],
        sock: socket.socket,
    ) -> None:
        self.listen = listen
        self.info = info
        #: PhaseIR JSON of the last Flush sent (G4).
        self.last_phase: str | None = None
        self._sock = sock
        self._alive = True
        self._closed = False
        # node id -> (shape, dtype name), learned from Ingress and PhaseIR.
        self._specs: dict[int, tuple[tuple[int, ...], str]] = {}


class _PeerClosed(Exception):
    """End of stream while a frame was still due."""


_session: RemoteSession | None = None
_owner_pid: int | None = None
_fork_registered = False


def _install_fork_handler() -> None:
    global _fork_registered
    if _fork_registered:
        return
    os.register_at_fork(after_in_child=_fork_child)
    _fork_registered = True


def _fork_child() -> None:
    """Mark the inherited session dead and close its socket (C-2)."""
    session = _session
    if session is None:
        return
    session._alive = False
    _close_socket(session)
    try:
        # Only a session still installed in the recorder needs the guard: a
        # process that already disconnected can use a local engine in the
        # child (8.5). The C at-fork handler runs inside fork() and must not
        # touch Python or a mutex, so the hook drop (which destroys the
        # captured callables) and the staging alive-switch restore happen
        # here, after the socket is closed, under the GIL.
        if _C.platform_session_active():
            _C.set_recorder_forked_child(True)
            _C.drop_platform_hooks_at_fork_child()
    except Exception:
        pass


def _close_socket(session: RemoteSession) -> None:
    if session._closed:
        return
    session._closed = True
    try:
        session._sock.close()
    except OSError:
        pass


def _reset_engine() -> None:
    """Return the process to local execution; never raises."""
    try:
        _C.clear_platform_hooks()
    except Exception:
        pass
    try:
        _C.set_platform_session_ended(False)
    except Exception:
        pass
    try:
        _C.reset_graph_session()
    except Exception:
        pass


def _context_initialized() -> bool:
    import torch_nntile

    return bool(torch_nntile.is_context_initialized())


def _local_engine_in_use() -> bool:
    """Whether a local context, graph session or pending graph exists.

    ``init_context()`` alone only stores config, so ``is_context_initialized``
    stays False until an engine is created. A recorded or compiled graph is
    still a live local engine and must be shut down before ``connect()``.
    """
    if _context_initialized():
        return True
    try:
        if _C.has_graph_session():
            return True
    except AttributeError:
        pass
    try:
        if _C.has_pending_graph():
            return True
    except AttributeError:
        pass
    return False


def _session_installed() -> bool:
    """Whether a session is (or was) installed in this process."""
    return _session is not None


def _in_forked_child() -> bool:
    return _session is not None and _owner_pid != os.getpid()


def _check_not_forked_child() -> None:
    if _in_forked_child():
        raise RuntimeError(_FORK_MESSAGE)


def is_remote() -> bool:
    """True from connect until the session ends; False in a fork child."""
    session = _session
    return bool(
        session is not None
        and session._alive
        and _owner_pid is not None
        and _owner_pid == os.getpid()
    )


def _open_socket(listen: str) -> socket.socket:
    if listen.startswith("/"):
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            sock.connect(listen)
        except BaseException:
            # BaseException: KeyboardInterrupt/SystemExit must not leak a fd.
            sock.close()
            raise
        return sock
    colon = listen.rfind(":")
    if colon < 0:
        raise OSError(f"bad daemon address: {listen!r}")
    host = listen[:colon]
    port = int(listen[colon + 1 :])
    # Explicit getaddrinfo loop instead of create_connection so every
    # attempted socket is closed even when KeyboardInterrupt lands in
    # connect(). Try each resolved address; remember the last OSError.
    last_error: OSError | None = None
    for family, socktype, proto, _, sockaddr in socket.getaddrinfo(
        host, port, type=socket.SOCK_STREAM
    ):
        sock = socket.socket(family, socktype, proto)
        try:
            sock.connect(sockaddr)
        except OSError as exc:
            sock.close()
            last_error = exc
            continue
        except BaseException:
            sock.close()
            raise
        return sock
    if last_error is not None:
        raise last_error
    raise OSError(f"bad daemon address: {listen!r}")


def _read_exact(sock: socket.socket, size: int) -> bytes:
    chunks: list[bytes] = []
    remaining = size
    while remaining > 0:
        chunk = sock.recv(min(remaining, 1 << 20))
        if not chunk:
            raise _PeerClosed("end of stream")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _send_frame(
    sock: socket.socket,
    header: dict[str, Any],
    payload: bytes | memoryview = b"",
) -> None:
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    if len(header_bytes) > _MAX_HEADER:
        raise RemoteDriverError(
            "request header exceeds the 64 MiB cap", "Limit"
        )
    # Check the buffer length before touching the socket: an over-cap
    # payload must fail here, before any send.
    if len(payload) > _MAX_PAYLOAD:
        raise RemoteDriverError(
            "request payload exceeds the 2 GiB cap", "Limit"
        )
    prefix = struct.pack("!II", len(header_bytes), len(payload))
    # Three sends: never build a concatenated copy of prefix+header+payload.
    sock.sendall(prefix)
    sock.sendall(header_bytes)
    # Both bytes and a memoryview (the fake-payload tests) are accepted.
    sock.sendall(payload)


def _recv_frame(
    sock: socket.socket,
    *,
    expected_type: str | None = None,
    expected_payload_len: int | None = None,
) -> tuple[dict[str, Any], bytes]:
    """Read and validate one reply before reading its body (C-5)."""
    prefix = _read_exact(sock, 8)
    header_len, payload_len = struct.unpack("!II", prefix)
    if header_len > _MAX_HEADER:
        raise RemoteDriverError(
            "reply header exceeds the 64 MiB cap", "Limit"
        )
    if payload_len > _MAX_PAYLOAD:
        raise RemoteDriverError(
            "reply payload exceeds the 2 GiB cap", "Limit"
        )
    raw_header = _read_exact(sock, header_len) if header_len else b""
    try:
        header = json.loads(raw_header.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RemoteDriverError(
            f"reply header is not JSON: {exc}", "Protocol"
        ) from exc
    if not isinstance(header, dict):
        raise RemoteDriverError("reply header is not an object", "Protocol")
    kind = header.get("type")
    if not isinstance(kind, str):
        raise RemoteDriverError(
            "reply header has no string 'type'", "Protocol"
        )
    if kind not in _KNOWN_TYPES:
        raise RemoteDriverError(f"unknown reply type {kind}", "Protocol")
    if payload_len != 0 and kind not in _PAYLOAD_TYPES:
        raise RemoteDriverError(
            f"unexpected payload for {kind}", "Protocol"
        )
    if kind == "Error":
        # W-3 forbids a payload on Error; do not read one.
        if payload_len != 0:
            raise RemoteDriverError("Error carries a payload", "Protocol")
        code = header.get("code")
        if not isinstance(code, str):
            raise RemoteDriverError(
                "Error has no string 'code'", "Protocol"
            )
        message = header.get("message", "")
        if not isinstance(message, str):
            message = str(message)
        raise RemoteDriverError(message, code)
    if expected_type is not None and kind != expected_type:
        raise RemoteDriverError(
            f"expected {expected_type}, got {kind}", "Protocol"
        )
    if kind == "HandshakeOk":
        if header.get("protocol_version") != _PROTOCOL_VERSION:
            raise RemoteDriverError(
                "daemon speaks a different protocol version", "Protocol"
            )
    if kind == "FlushDone" and expected_payload_len is not None:
        if payload_len != expected_payload_len:
            raise RemoteDriverError(
                "FlushDone payload length does not match gather_ids",
                "Protocol",
            )
    body = _read_exact(sock, payload_len) if payload_len else b""
    return header, body


def _ensure_live(session: RemoteSession) -> None:
    if (
        not session._alive
        or session._closed
        or _owner_pid != os.getpid()
        or session is not _session
    ):
        raise DriverUnavailableError("the remote session has ended")


def _end_session(session: RemoteSession) -> None:
    session._alive = False
    _close_socket(session)
    # C-3: tell the recorder the platform session died. A flush that raised
    # while ending must not poison it; the next platform call then reaches
    # the hooks and reports DriverUnavailableError instead of the "previous
    # flush failed" error. The hooks/graph are torn down by
    # disconnect()/connect(), outside the hook where destroying the
    # executing std::function is safe.
    try:
        _C.set_platform_session_ended(True)
    except Exception:
        pass


def _request(
    session: RemoteSession,
    header: dict[str, Any],
    payload: bytes | memoryview,
    *,
    expected_type: str,
    expected_payload_len: int | None = None,
    on_sent: Any = None,
) -> bytes:
    _ensure_live(session)
    try:
        _send_frame(session._sock, header, payload)
    except RemoteDriverError:
        _end_session(session)
        raise
    except KeyboardInterrupt:
        _end_session(session)
        raise
    except (OSError, _PeerClosed) as exc:
        _end_session(session)
        raise DriverUnavailableError(
            f"daemon connection lost: {exc}"
        ) from exc
    if on_sent is not None:
        # The frame reached the daemon, so its phase is observable even if
        # the reply is an Error.
        on_sent()
    try:
        _, body = _recv_frame(
            session._sock,
            expected_type=expected_type,
            expected_payload_len=expected_payload_len,
        )
    except RemoteDriverError:
        _end_session(session)
        raise
    except KeyboardInterrupt:
        _end_session(session)
        raise
    except (OSError, _PeerClosed) as exc:
        _end_session(session)
        raise DriverUnavailableError(
            f"daemon connection lost: {exc}"
        ) from exc
    return body


def _remember_specs(session: RemoteSession, phase_ir: Any) -> None:
    if not isinstance(phase_ir, dict):
        return
    nodes = phase_ir.get("nodes")
    if not isinstance(nodes, list):
        return
    for node in nodes:
        if not isinstance(node, dict):
            continue
        node_id = node.get("id")
        shape = node.get("shape")
        dtype = node.get("dtype")
        if not isinstance(node_id, int) or not isinstance(dtype, str):
            continue
        if not isinstance(shape, list):
            continue
        try:
            dims = tuple(int(dim) for dim in shape)
        except (TypeError, ValueError):
            continue
        session._specs[node_id] = (dims, dtype)


def _gather_bytes(session: RemoteSession, gather_ids: list[int]) -> int:
    total = 0
    for node_id in gather_ids:
        spec = session._specs.get(node_id)
        if spec is None:
            _end_session(session)
            raise RemoteDriverError(
                f"gather node {node_id} is not known to the client",
                "Protocol",
            )
        dims, dtype = spec
        itemsize = _ITEMSIZE.get(dtype)
        if itemsize is None:
            _end_session(session)
            raise RemoteDriverError(
                f"gather node {node_id} has unknown dtype {dtype}",
                "Protocol",
            )
        count = 1
        for dim in dims:
            count *= dim
        total += count * itemsize
    return total


def _make_ingress_hook(session: RemoteSession):
    def _ingress(
        node_id: int,
        payload: bytes | memoryview,
        shape: list[int],
        dtype: str,
    ) -> None:
        _ensure_live(session)
        node_id = int(node_id)
        session._specs[node_id] = (
            tuple(int(dim) for dim in shape),
            str(dtype),
        )
        # ``payload`` is an owned ``bytes`` copy produced by the C++ adapter
        # (it accepts a memoryview too). Passing it through untouched keeps
        # _send_frame's length check allocation-free; the cap rejects an
        # over-cap payload before any socket write. The copy is what makes a
        # retained traceback safe: a zero-copy memoryview could outlive the
        # CPU tensor that owns the buffer if the hook raises.
        _request(
            session,
            {"type": "Ingress", "node_id": node_id},
            payload,
            expected_type="IngressDone",
        )

    return _ingress


def _make_flush_hook(session: RemoteSession):
    def _flush(
        phase_json: str,
        gather_ids: list[int],
        wait_only: bool,
        invalidate_ids: list[int],
    ) -> bytes:
        _ensure_live(session)
        try:
            phase_ir = (
                json.loads(phase_json)
                if phase_json
                else {"nodes": [], "ops": []}
            )
        except json.JSONDecodeError as exc:
            _end_session(session)
            raise RemoteDriverError(
                f"phase_ir is not JSON: {exc}", "Protocol"
            ) from exc
        _remember_specs(session, phase_ir)
        ids = [int(node_id) for node_id in gather_ids]
        expected_len = _gather_bytes(session, ids)
        header = {
            "type": "Flush",
            "phase_ir": phase_ir,
            "gather_ids": ids,
            "invalidate_ids": [int(node_id) for node_id in invalidate_ids],
        }
        payload = _request(
            session,
            header,
            b"",
            expected_type="FlushDone",
            expected_payload_len=expected_len,
            # G4: set only after the whole Flush frame is sent, so a daemon
            # Error reply still leaves the failed phase readable.
            on_sent=lambda: setattr(session, "last_phase", phase_json),
        )
        if wait_only:
            return b""
        return payload

    return _flush


def _install_hooks(session: RemoteSession) -> None:
    _C.set_platform_hooks(
        _make_ingress_hook(session),
        _make_flush_hook(session),
        ingress_mode="staging",
    )


def _default_handshake(sock: socket.socket) -> dict[str, Any]:
    """The public version-only exchange of W-11.

    Send ``Handshake`` with protocol version 2 and require a matching
    ``HandshakeOk``. Returns the reply header that becomes ``RemoteSession``
    ``info``. The public tree adds no authentication or cryptography.
    """
    _send_frame(
        sock, {"type": "Handshake", "protocol_version": _PROTOCOL_VERSION}
    )
    header, _ = _recv_frame(sock, expected_type="HandshakeOk")
    return dict(header)


def connect(
    listen: str | None = None,
    handshake: Callable[[socket.socket], dict[str, Any] | None] | None = None,
) -> RemoteSession:
    """Connect to ``nntile-executiond`` and install the remote hooks.

    ``listen`` is an absolute Unix socket path or ``HOST:PORT`` and
    defaults to ``NNTILE_DRIVER_LISTEN``. Call this before the first nntile
    tensor operation in the process.

    ``handshake`` is an optional policy seam: a callable that receives the
    connected socket and must complete its own exchange before returning
    (for example, a private build's authenticated handshake). It may return
    the ``HandshakeOk`` header used as ``RemoteSession.info``, or ``None``;
    any other return type is a ``TypeError``. When omitted,
    :func:`_default_handshake` performs the public version-only exchange.
    Exceptions from it follow ``connect()``'s usual rules:
    ``RemoteDriverError`` passes through, any other ``Exception`` becomes
    ``DriverUnavailableError``, ``TypeError`` propagates and
    ``SystemExit``/``GeneratorExit``/``KeyboardInterrupt`` are re-raised.
    The socket is closed on every failure. Hooks are installed only after
    it returns.
    """
    global _session, _owner_pid
    _install_fork_handler()

    if _session is not None:
        if _in_forked_child():
            raise RuntimeError(_FORK_MESSAGE)
        if _session._alive:
            raise RemoteDriverError(
                "a remote session is already active", "Busy"
            )

    # C-1: a process with no session installed may have a local engine.
    # Check it before the address, so a missing address does not mask the
    # actionable "shutdown_context() first" error.
    if _session is None and _local_engine_in_use():
        raise RuntimeError(_NO_ENGINE)

    address = listen
    if address is None:
        address = os.environ.get(_ENV)
    if not address:
        raise DriverUnavailableError(_NO_ADDRESS)

    exchange = _default_handshake if handshake is None else handshake
    sock: socket.socket | None = None
    try:
        sock = _open_socket(address)
        info = exchange(sock)
        if info is None:
            info = {}
        elif not isinstance(info, dict):
            raise TypeError(
                "a custom handshake must return a dict or None, not "
                f"{type(info).__name__}"
            )
        session = RemoteSession(address, dict(info), sock)
        if _session is not None:
            # A dead session stays installed until the handshake succeeds.
            _reset_engine()
        _install_hooks(session)
        _session = session
        _owner_pid = os.getpid()
        # D10: no atexit teardown hook. Process exit closes the socket and
        # the daemon's end-of-stream path frees the slot; registering a
        # hook here could hang the exit. init_context() keeps its local
        # engine hook.
        return session
    except BaseException as exc:
        # BaseException: the handshake may raise SystemExit/GeneratorExit
        # or a KeyboardInterrupt, and none of them may leak the fd.
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass
        if isinstance(
            exc, (SystemExit, GeneratorExit, KeyboardInterrupt)
        ):
            raise
        if isinstance(exc, TypeError):
            raise
        if isinstance(exc, RemoteDriverError):
            raise
        if isinstance(exc, Exception):
            raise DriverUnavailableError(str(exc)) from exc
        raise


def disconnect() -> None:
    """End the session, returning to local execution; never raises."""
    global _session, _owner_pid
    session = _session
    if session is None:
        # C-1/C-4: even without an installed session, leave the recorder in
        # a clean local state. Reset the platform hooks/session state if
        # they somehow outlived the client object; do not touch a local
        # graph session that was never remote.
        try:
            if _C.platform_session_active():
                _reset_engine()
        except Exception:
            pass
        return
    if _owner_pid != os.getpid():
        # A forked child inherits the session but must not touch it (C-2).
        return
    try:
        if session._alive:
            try:
                session._sock.shutdown(socket.SHUT_WR)
            except BaseException:
                pass
            try:
                session._sock.settimeout(30.0)
                while True:
                    if not session._sock.recv(1 << 16):
                        break
            except BaseException:
                # An interrupt during the drain must not leak the session.
                pass
    finally:
        # Never raise from disconnect(): reset and close unconditionally.
        try:
            _end_session(session)
        except BaseException:
            pass
        try:
            _reset_engine()
        except BaseException:
            pass
        _session = None
        _owner_pid = None
