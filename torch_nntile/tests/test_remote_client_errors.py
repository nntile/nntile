# @copyright (c) 2026-present Skolkovo Institute of Science and Technology
#                              (Skoltech), Russia. All rights reserved.
#
# @file torch_nntile/tests/test_remote_client_errors.py
# Experimental remote engine: client error and fake-server cases (10.2).
# @version 2.0.0

from __future__ import annotations

import textwrap

import pytest
from _remote_test_utils import (assert_client_ok, kill_daemon, raw_flush_reply,
                                read_daemon_trace, readline_with_timeout,
                                run_client, start_daemon)

# A self-contained fake wire server for the client subprocess. The handler
# runs in a thread and owns one connection; ``serve`` may accept several.
_FAKE = textwrap.dedent(
    '''
    import json
    import os
    import signal
    import socket
    import struct
    import sys
    import threading
    import time

    PATH = os.environ["FAKE_SOCKET"]


    def recv_exact(conn, size):
        chunks = []
        while size:
            chunk = conn.recv(size)
            if not chunk:
                raise EOFError
            chunks.append(chunk)
            size -= len(chunk)
        return b"".join(chunks)


    def recv_frame(conn):
        head_len, body_len = struct.unpack("!II", recv_exact(conn, 8))
        head = recv_exact(conn, head_len) if head_len else b""
        body = recv_exact(conn, body_len) if body_len else b""
        return json.loads(head), body


    def send_prefix(conn, head_len, body_len):
        conn.sendall(struct.pack("!II", head_len, body_len))


    def send_frame(conn, header, body=b""):
        head = json.dumps(header).encode("utf-8")
        conn.sendall(struct.pack("!II", len(head), len(body)) + head + body)


    def serve(handler, count=1):
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        listener.bind(PATH)
        listener.listen(4)
        try:
            for _ in range(count):
                conn, _ = listener.accept()
                try:
                    handler(conn)
                finally:
                    conn.close()
        finally:
            listener.close()


    def handshake_ok(conn):
        recv_frame(conn)
        send_frame(conn, {"type": "HandshakeOk",
                          "protocol_version": 2, "device": "fake"})
    '''
)


def _run_fake(body: str, sock: str, *, timeout: float = 300.0):
    script = _FAKE + textwrap.dedent(body)
    return run_client(
        script,
        extra_env={"FAKE_SOCKET": sock},
        timeout=timeout,
    )


def test_missing_relative_and_bad_addresses():
    cases = [
        ("missing", None),
        ("relative", "relative.sock"),
        ("unresolvable", "no-such-host.invalid:1"),
        ("port-range", "127.0.0.1:99999"),
    ]
    for _, address in cases:
        script = textwrap.dedent(
            f"""
            import torch_nntile

            try:
                torch_nntile.connect({address!r})
            except torch_nntile.DriverUnavailableError:
                pass
            else:
                raise AssertionError("connect did not raise")
            assert not torch_nntile.is_remote()
            """
        )
        assert_client_ok(
            run_client(script, extra_env={"NNTILE_DRIVER_LISTEN": ""})
        )


def test_nothing_listening(tmp_path):
    script = textwrap.dedent(
        f"""
        import torch_nntile

        try:
            torch_nntile.connect({str(tmp_path / "absent.sock")!r})
        except torch_nntile.DriverUnavailableError:
            pass
        else:
            raise AssertionError("connect did not raise")
        """
    )
    assert_client_ok(run_client(script))


def test_listener_accepts_and_closes(tmp_path):
    body = """
        def handler(conn):
            pass

        threading.Thread(target=serve, args=(handler,), daemon=True).start()
        import torch_nntile
        try:
            torch_nntile.connect(PATH)
        except torch_nntile.DriverUnavailableError:
            pass
        else:
            raise AssertionError("connect did not raise")
        """
    assert_client_ok(_run_fake(body, str(tmp_path / "close.sock")))


def test_garbage_then_valid_handshake(tmp_path):
    body = """
        first = [True]

        def handler(conn):
            if first[0]:
                first[0] = False
                # The client's frame is read before the garbage is sent
                # and the connection closed: closed with the frame
                # unread, it is reset, and the client then sees a dead
                # connection (a broken pipe or a reset) where the test
                # wants it to read the garbage.
                recv_frame(conn)
                send_prefix(conn, 3, 0)
                conn.sendall(b"abc")
                return
            handshake_ok(conn)
            time.sleep(0.5)

        threading.Thread(
            target=serve, args=(handler, 2), daemon=True
        ).start()
        import torch_nntile
        try:
            torch_nntile.connect(PATH)
        except torch_nntile.RemoteDriverError as exc:
            assert exc.code == "Protocol", exc.code
        else:
            raise AssertionError("garbage handshake did not raise")
        session = torch_nntile.connect(PATH)
        assert session.listen == PATH
        torch_nntile.disconnect()
        """
    assert_client_ok(_run_fake(body, str(tmp_path / "garbage.sock")))


def test_wrong_handshake_protocol_version_is_protocol(tmp_path):
    body = """
        def handler(conn):
            recv_frame(conn)
            send_frame(conn, {"type": "HandshakeOk",
                              "protocol_version": 3, "device": "fake"})

        threading.Thread(target=serve, args=(handler,), daemon=True).start()
        import torch_nntile
        try:
            torch_nntile.connect(PATH)
        except torch_nntile.RemoteDriverError as exc:
            assert exc.code == "Protocol", exc.code
        else:
            raise AssertionError("wrong protocol version did not raise")
        assert not torch_nntile.is_remote()
        """
    assert_client_ok(_run_fake(body, str(tmp_path / "version.sock")))


def test_over_long_header_is_limit(tmp_path):
    body = """
        def handler(conn):
            recv_frame(conn)
            send_prefix(conn, 64 * 1024 * 1024 + 1, 0)
            time.sleep(0.2)

        threading.Thread(target=serve, args=(handler,), daemon=True).start()
        import torch_nntile
        try:
            torch_nntile.connect(PATH)
        except torch_nntile.RemoteDriverError as exc:
            assert exc.code == "Limit", exc.code
        else:
            raise AssertionError("over-long header did not raise")
        """
    assert_client_ok(_run_fake(body, str(tmp_path / "header.sock")))


def test_reply_payload_over_cap_is_limit(tmp_path):
    body = """
        def handler(conn):
            handshake_ok(conn)
            recv_frame(conn)          # Ingress
            send_frame(conn, {"type": "IngressDone"})
            recv_frame(conn)          # Flush
            head = json.dumps({"type": "FlushDone"}).encode()
            send_prefix(conn, len(head), 2 * 1024 * 1024 * 1024 + 1)
            conn.sendall(head)
            time.sleep(0.2)

        threading.Thread(target=serve, args=(handler,), daemon=True).start()
        import torch
        import torch_nntile
        torch_nntile.connect(PATH)
        x = torch.ones(1, dtype=torch.float32).to("nntile")
        try:
            x.to("cpu")
        except torch_nntile.RemoteDriverError as exc:
            assert exc.code == "Limit", exc.code
        else:
            raise AssertionError("over-cap FlushDone did not raise")
        assert not torch_nntile.is_remote()
        """
    assert_client_ok(_run_fake(body, str(tmp_path / "payload.sock")))


def test_ingress_done_with_payload_is_protocol(tmp_path):
    body = """
        def handler(conn):
            handshake_ok(conn)
            recv_frame(conn)          # Ingress
            send_frame(conn, {"type": "IngressDone"}, b"x")

        threading.Thread(target=serve, args=(handler,), daemon=True).start()
        import torch
        import torch_nntile
        torch_nntile.connect(PATH)
        try:
            torch.ones(4, dtype=torch.float32).to("nntile")
        except torch_nntile.RemoteDriverError as exc:
            assert exc.code == "Protocol", exc.code
        else:
            raise AssertionError("IngressDone payload did not raise")
        """
    assert_client_ok(_run_fake(body, str(tmp_path / "ingress.sock")))


def test_flush_done_wrong_length_is_protocol(tmp_path):
    body = """
        def handler(conn):
            handshake_ok(conn)
            recv_frame(conn)          # Ingress
            send_frame(conn, {"type": "IngressDone"})
            recv_frame(conn)          # Flush
            send_frame(conn, {"type": "FlushDone"}, b"")

        threading.Thread(target=serve, args=(handler,), daemon=True).start()
        import torch
        import torch_nntile
        torch_nntile.connect(PATH)
        x = torch.ones(4, dtype=torch.float32).to("nntile")
        try:
            x.to("cpu")
        except torch_nntile.RemoteDriverError as exc:
            assert exc.code == "Protocol", exc.code
        else:
            raise AssertionError("wrong FlushDone length did not raise")
        """
    assert_client_ok(_run_fake(body, str(tmp_path / "flush.sock")))


def test_flush_done_multi_id_length_sum_is_protocol(tmp_path):
    # The production rule is the sum of prod(shape)*itemsize over *every*
    # gather id, including mixed dtypes. A reply whose payload is only the
    # first id's size must be rejected, not silently accepted.
    body = """
        def handler(conn):
            handshake_ok(conn)
            recv_frame(conn)          # Flush
            # Real answer would be 2*3*4 + 4*8 = 56 bytes; send 24.
            send_frame(conn, {"type": "FlushDone"}, b"\\x00" * 24)

        threading.Thread(target=serve, args=(handler,), daemon=True).start()
        import json
        import torch_nntile
        from torch_nntile import remote
        session = torch_nntile.connect(PATH)
        session._specs = {
            1: ((2, 3), "float32"),
            2: ((4,), "float64"),
        }
        flush = remote._make_flush_hook(session)
        try:
            flush(json.dumps({"nodes": [], "ops": []}), [1, 2], False, [])
        except torch_nntile.RemoteDriverError as exc:
            assert exc.code == "Protocol", exc.code
        else:
            raise AssertionError(
                "wrong multi-id FlushDone length did not raise"
            )
        """
    assert_client_ok(_run_fake(body, str(tmp_path / "flush_sum.sock")))


def test_silent_server_and_keyboard_interrupt(tmp_path):
    body = """
        eof = threading.Event()

        def handler(conn):
            conn.settimeout(5.0)
            try:
                while conn.recv(4096):
                    pass
            except OSError:
                pass
            finally:
                eof.set()

        threading.Thread(target=serve, args=(handler,), daemon=True).start()

        def _interrupt(signum, frame):
            raise KeyboardInterrupt

        import torch_nntile
        signal.signal(signal.SIGALRM, _interrupt)
        signal.alarm(1)
        try:
            torch_nntile.connect(PATH)
        except KeyboardInterrupt:
            pass
        else:
            raise AssertionError("connect did not raise KeyboardInterrupt")
        assert not torch_nntile.is_remote()
        assert eof.wait(10.0), "client socket was not closed"
        """
    assert_client_ok(_run_fake(body, str(tmp_path / "silent.sock")))


def test_custom_handshake_callable_is_invoked(tmp_path):
    body = """
        def handler(conn):
            header, _ = recv_frame(conn)
            assert header.get("token") == "client-token", header
            send_frame(conn, {"type": "HandshakeOk",
                              "protocol_version": 2, "device": "fake",
                              "token": "server-token"})
            time.sleep(0.2)

        threading.Thread(target=serve, args=(handler,), daemon=True).start()
        import torch_nntile

        def custom_handshake(sock):
            send_frame(sock, {"type": "Handshake", "protocol_version": 2,
                              "token": "client-token"})
            header, _ = recv_frame(sock)
            assert header.get("token") == "server-token", header
            return header

        session = torch_nntile.connect(PATH, handshake=custom_handshake)
        assert session.info.get("token") == "server-token", session.info
        assert torch_nntile.is_remote()
        torch_nntile.disconnect()
        assert not torch_nntile.is_remote()
        """
    assert_client_ok(_run_fake(body, str(tmp_path / "custom.sock")))


def test_custom_handshake_errors_follow_connect_rules(tmp_path):
    body = """
        def handler(conn):
            pass

        threading.Thread(
            target=serve, args=(handler, 3), daemon=True
        ).start()
        import torch_nntile

        def raises_remote(sock):
            raise torch_nntile.RemoteDriverError("custom failure", "Custom")

        try:
            torch_nntile.connect(PATH, handshake=raises_remote)
        except torch_nntile.RemoteDriverError as exc:
            assert exc.code == "Custom", exc.code
        else:
            raise AssertionError("RemoteDriverError did not pass through")
        assert not torch_nntile.is_remote()

        def raises_value(sock):
            raise ValueError("boom")

        try:
            torch_nntile.connect(PATH, handshake=raises_value)
        except torch_nntile.DriverUnavailableError as exc:
            assert "boom" in str(exc), exc
        else:
            raise AssertionError("Exception did not map to unavailable")
        assert not torch_nntile.is_remote()

        def raises_interrupt(sock):
            raise KeyboardInterrupt

        try:
            torch_nntile.connect(PATH, handshake=raises_interrupt)
        except KeyboardInterrupt:
            pass
        else:
            raise AssertionError("KeyboardInterrupt was not re-raised")
        assert not torch_nntile.is_remote()
        """
    assert_client_ok(_run_fake(body, str(tmp_path / "custom-err.sock")))


def test_custom_handshake_failure_closes_socket(tmp_path):
    # The server reads to EOF with a timeout: the client must close the
    # socket on a wrong return type and on an exception from the policy.
    body = """
        eof = [threading.Event(), threading.Event()]
        seen = [0]

        def handler(conn):
            index = seen[0]
            seen[0] += 1
            conn.settimeout(5.0)
            try:
                while conn.recv(4096):
                    pass
            except OSError:
                pass
            finally:
                eof[index].set()

        threading.Thread(
            target=serve, args=(handler, 2), daemon=True
        ).start()
        import torch_nntile

        def bad_return(sock):
            return 42

        try:
            torch_nntile.connect(PATH, handshake=bad_return)
        except TypeError as exc:
            assert "dict or None" in str(exc), exc
        else:
            raise AssertionError("non-dict handshake did not raise TypeError")
        assert not torch_nntile.is_remote()
        assert eof[0].wait(10.0), "socket was not closed after TypeError"

        def raises_value(sock):
            raise ValueError("custom boom")

        try:
            torch_nntile.connect(PATH, handshake=raises_value)
        except torch_nntile.DriverUnavailableError as exc:
            assert "custom boom" in str(exc), exc
        else:
            raise AssertionError("failure did not map to unavailable")
        assert not torch_nntile.is_remote()
        assert eof[1].wait(10.0), "socket was not closed after failure"
        """
    assert_client_ok(_run_fake(body, str(tmp_path / "custom-close.sock")))


@pytest.fixture(scope="module")
def daemon(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("errors") / "engine.sock")
    proc = start_daemon(path)
    try:
        yield path, proc
    finally:
        kill_daemon(proc)


# NoMemory is intentionally not covered here: it needs a plan-time census
# fault from the CUDA arena. NNHAUL_LIMIT_CUDA_MEM/the chunk class make the
# exact over-cap phase allocator- and build-dependent, so there is no
# GPU-independent deterministic fixture. The latched-engine case stays a
# GPU/CI-only check (nnhaul/tests cover the census itself).


@pytest.mark.parametrize(
    "phase_ir,code,name",
    [
        (
            {
                "nodes": [],
                "ops": [
                    {
                        "op_name": "BOGUS_OP",
                        "inputs": [],
                        "outputs": [],
                        "attrs": {},
                    }
                ],
            },
            "UnknownOp",
            "BOGUS_OP",
        ),
        (
            # W-14: an op naming an undeclared node is UnknownOp, and the
            # message still names the op and its index.
            {
                "nodes": [],
                "ops": [
                    {
                        "op_name": "ADD",
                        "inputs": [7, 8],
                        "outputs": [9],
                        "attrs": {},
                    }
                ],
            },
            "UnknownOp",
            "ADD",
        ),
    ],
)
def test_real_daemon_op_errors_name_the_op(daemon, phase_ir, code, name):
    path, _ = daemon
    reply = raw_flush_reply(path, phase_ir)
    assert reply.get("type") == "Error", reply
    assert reply.get("code") == code, reply
    message = str(reply.get("message", ""))
    assert "op 0" in message, message
    assert name in message, message


def test_real_daemon_unknown_node_dtype_is_unknown_op(daemon):
    path, _ = daemon
    # An unknown node dtype is the library's "UnknownOp:" throw. It must
    # keep that code (not InvalidPhase) and name the dtype.
    reply = raw_flush_reply(
        path,
        {
            "nodes": [
                {"id": 0, "shape": [4], "dtype": "int32", "name": "a"}
            ],
            "ops": [
                {
                    "op_name": "FILL",
                    "inputs": [],
                    "outputs": [0],
                    "attrs": {"val": 1.0},
                }
            ],
        },
    )
    assert reply.get("type") == "Error", reply
    assert reply.get("code") == "UnknownOp", reply
    message = str(reply.get("message", ""))
    assert "int32" in message, message


def test_busy_same_process_and_second_process(daemon):
    path, _ = daemon
    script = textwrap.dedent(
        f"""
        import torch
        import torch_nntile

        torch_nntile.connect({path!r})
        try:
            torch_nntile.connect({path!r})
        except torch_nntile.RemoteDriverError as exc:
            assert exc.code == "Busy", exc.code
        else:
            raise AssertionError("second connect did not raise Busy")
        x = torch.ones(8, dtype=torch.float32).to("nntile")
        assert x.to("cpu").tolist() == [1.0] * 8
        torch_nntile.disconnect()
        """
    )
    assert_client_ok(run_client(script))

    import subprocess
    import sys

    from conftest import subprocess_environ

    holder = textwrap.dedent(
        f"""
        import sys
        import torch
        import torch_nntile
        torch_nntile.connect({path!r})
        print("ready", flush=True)
        sys.stdin.readline()
        torch_nntile.disconnect()
        """
    )
    first = subprocess.Popen(
        [sys.executable, "-c", holder],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=subprocess_environ(),
    )
    try:
        assert readline_with_timeout(first.stdout, 120).strip() == "ready"
        second = run_client(
            textwrap.dedent(
                f"""
                import torch_nntile
                try:
                    torch_nntile.connect({path!r})
                except torch_nntile.RemoteDriverError as exc:
                    assert exc.code == "Busy", exc.code
                else:
                    raise AssertionError("second process was not Busy")
                """
            )
        )
        assert_client_ok(second)
    finally:
        if first.poll() is None:
            first.stdin.write("\n")
            first.stdin.flush()
            first.communicate(timeout=120)
        if first.poll() is None:
            first.kill()
            first.wait()


def test_busy_same_process_sends_nothing(tmp_path):
    body = """
        accepted = []

        def handler(conn):
            accepted.append(1)
            handshake_ok(conn)
            conn.settimeout(5.0)
            try:
                while conn.recv(4096):
                    pass
            except OSError:
                pass

        threading.Thread(target=serve, args=(handler, 1), daemon=True).start()
        import torch_nntile
        torch_nntile.connect(PATH)
        try:
            torch_nntile.connect(PATH)
        except torch_nntile.RemoteDriverError as exc:
            assert exc.code == "Busy", exc.code
        else:
            raise AssertionError("second connect did not raise Busy")
        # The Busy check happens before _open_socket: the listener saw only
        # the first connection, so the rejected connect sent no bytes.
        assert len(accepted) == 1, accepted
        torch_nntile.disconnect()
        assert not torch_nntile.is_remote()
        """
    assert_client_ok(_run_fake(body, str(tmp_path / "busy.sock")))


def test_connect_after_engine_requires_shutdown(daemon):
    path, _ = daemon
    script = textwrap.dedent(
        f"""
        import torch
        import torch_nntile

        torch_nntile.init_context()
        # init_context() only stores config; record an op and compile so a
        # real local engine (graph session) exists.
        with torch.no_grad():
            local = torch.ones(4, dtype=torch.float32).to("nntile")
            local = local + local
        torch_nntile.compile_graph()
        try:
            torch_nntile.connect({path!r})
        except RuntimeError as exc:
            assert "shutdown_context" in str(exc), str(exc)
        else:
            raise AssertionError("connect with a local engine did not raise")
        torch_nntile.shutdown_context()
        session = torch_nntile.connect({path!r})
        x = torch.ones(4, dtype=torch.float32).to("nntile")
        assert x.to("cpu").tolist() == [1.0] * 4
        torch_nntile.disconnect()
        """
    )
    assert_client_ok(run_client(script))


def test_dead_session_stays_installed_after_error(tmp_path):
    body = """
        def handler(conn):
            handshake_ok(conn)
            recv_frame(conn)          # Ingress
            send_frame(conn, {"type": "IngressDone"})
            recv_frame(conn)          # Flush
            send_frame(conn, {"type": "Error", "code": "InvalidPhase",
                              "message": "op 0 (ADD): bad"})

        threading.Thread(target=serve, args=(handler,), daemon=True).start()
        import os
        os.environ.pop("NNTILE_DRIVER_LISTEN", None)
        import torch
        import torch_nntile
        session = torch_nntile.connect(PATH)
        x = torch.ones(4, dtype=torch.float32).to("nntile")
        try:
            x.to("cpu")
        except torch_nntile.RemoteDriverError as exc:
            assert exc.code == "InvalidPhase", exc.code
            assert "op 0" in str(exc)
        else:
            raise AssertionError("flush did not raise")
        assert not torch_nntile.is_remote()
        assert session.last_phase is not None
        try:
            x.to("cpu")
        except torch_nntile.DriverUnavailableError:
            pass
        else:
            raise AssertionError("dead session did not fail the next sync")
        try:
            torch_nntile.connect()
        except torch_nntile.DriverUnavailableError:
            pass
        else:
            raise AssertionError("connect with no address did not raise")
        try:
            x.to("cpu")
        except torch_nntile.DriverUnavailableError:
            pass
        else:
            raise AssertionError("dead session was not preserved")
        torch_nntile.disconnect()
        assert not torch_nntile.is_remote()
        """
    assert_client_ok(
        _run_fake(body, str(tmp_path / "dead.sock"))
    )


def test_reconnect_after_error_records_then_connects(tmp_path, daemon):
    real, _ = daemon
    body = f"""
        def handler(conn):
            handshake_ok(conn)
            recv_frame(conn)          # Ingress
            send_frame(conn, {{"type": "IngressDone"}})
            recv_frame(conn)          # Flush
            send_frame(conn, {{"type": "Error", "code": "InvalidPhase",
                              "message": "op 0 (ADD): bad"}})

        threading.Thread(target=serve, args=(handler,), daemon=True).start()
        import os
        os.environ.pop("NNTILE_DRIVER_LISTEN", None)
        import torch
        import torch_nntile
        torch_nntile.connect(PATH)
        x = torch.ones(4, dtype=torch.float32).to("nntile")
        try:
            x.to("cpu")
        except torch_nntile.RemoteDriverError as exc:
            assert exc.code == "InvalidPhase", exc.code
        else:
            raise AssertionError("fake flush did not raise")
        assert not torch_nntile.is_remote()
        # A plain recorded op still works (it does not touch the wire).
        y = x + x
        del y
        # Reconnecting to the real daemon succeeds and serves ops again.
        session = torch_nntile.connect({real!r})
        z = torch.ones(4, dtype=torch.float32).to("nntile")
        assert z.to("cpu").tolist() == [1.0] * 4
        torch_nntile.disconnect()
        assert not torch_nntile.is_remote()
        """
    assert_client_ok(_run_fake(body, str(tmp_path / "reconnect.sock")))


def test_process_exit_without_disconnect_frees_the_daemon_slot(daemon):
    # D10: connect() installs no atexit teardown hook. A process that
    # connects and exits without disconnect() must finish promptly (the
    # socket close is the teardown) and the daemon must free its slot.
    path, _ = daemon
    result = run_client(
        textwrap.dedent(
            f"""
            import torch
            import torch_nntile
            torch_nntile.connect({path!r})
            x = torch.ones(4, dtype=torch.float32).to("nntile")
            assert x.to("cpu").tolist() == [1.0] * 4
            print("exiting", flush=True)
            """
        ),
        timeout=120,
    )
    assert_client_ok(result)
    assert "exiting" in result.stdout

    second = run_client(
        textwrap.dedent(
            f"""
            import time
            import torch
            import torch_nntile
            for _ in range(400):
                try:
                    torch_nntile.connect({path!r})
                    break
                except (torch_nntile.RemoteDriverError,
                        torch_nntile.DriverUnavailableError):
                    time.sleep(0.05)
            else:
                raise AssertionError("daemon did not free the slot")
            y = torch.ones(4, dtype=torch.float32).to("nntile")
            assert y.to("cpu").tolist() == [1.0] * 4
            torch_nntile.disconnect()
            """
        ),
        timeout=120,
    )
    assert_client_ok(second)


def test_fork_after_disconnect_uses_a_local_engine(daemon):
    # C-2/8.5 regression: the at-fork guard must not poison a child of a
    # process that connected and then disconnected. The child creates a
    # local engine (normal interpreter shutdown runs its atexit hook) and
    # must not raise the forked-session RuntimeError.
    path, _ = daemon
    script = textwrap.dedent(
        f"""
        import os
        import sys
        import torch
        import torch_nntile

        torch_nntile.connect({path!r})
        x = torch.ones(4, dtype=torch.float32).to("nntile")
        assert x.to("cpu").tolist() == [1.0] * 4
        torch_nntile.disconnect()
        assert not torch_nntile.is_remote()

        pid = os.fork()
        if pid == 0:
            try:
                torch_nntile.init_context()
                y = torch.ones(4, dtype=torch.float32).to("nntile")
                assert y.to("cpu").tolist() == [1.0] * 4
                torch_nntile.shutdown_context()
            except BaseException:
                os._exit(1)
            sys.exit(0)
        _, status = os.waitpid(pid, 0)
        assert os.waitstatus_to_exitcode(status) == 0, status
        """
    )
    assert_client_ok(run_client(script))


def test_fork_with_a_long_lived_child_keeps_one_session(tmp_path):
    path = str(tmp_path / "fork-trace.sock")
    proc = start_daemon(path)
    script = textwrap.dedent(
        f"""
        import os
        import time
        import torch
        import torch_nntile

        torch_nntile.connect({path!r})
        x = torch.ones(4, dtype=torch.float32).to("nntile")
        assert x.to("cpu").tolist() == [1.0] * 4
        pid = os.fork()
        if pid == 0:
            # Long-lived child: the at-fork hook closed its inherited copy,
            # so the parent's disconnect still frees the daemon slot.
            time.sleep(2.0)
            os._exit(0)
        time.sleep(0.2)
        torch_nntile.disconnect()
        assert not torch_nntile.is_remote()
        print("parent-done", flush=True)
        """
    )
    try:
        result = run_client(script)
        assert_client_ok(result)
        trace = read_daemon_trace(proc, timeout=5.0)
    finally:
        kill_daemon(proc)
    assert trace.count("session start") == 1, trace
    assert trace.count("session end") == 1, trace


def test_fork_child_cannot_use_the_session(daemon):
    path, _ = daemon
    script = textwrap.dedent(
        f"""
        import os
        import torch
        import torch_nntile

        torch_nntile.connect({path!r})
        x = torch.ones(4, dtype=torch.float32).to("nntile")
        pid = os.fork()
        if pid == 0:
            assert not torch_nntile.is_remote()
            try:
                x.to("cpu")
            except RuntimeError as exc:
                assert "forked child" in str(exc), str(exc)
            else:
                raise AssertionError("forked child tensor read did not raise")
            try:
                torch_nntile.connect({path!r})
            except RuntimeError as exc:
                assert "forked child" in str(exc), str(exc)
            else:
                raise AssertionError("forked child connect did not raise")
            try:
                torch_nntile.shutdown_context()
            except RuntimeError as exc:
                assert "forked child" in str(exc), str(exc)
            else:
                raise AssertionError("forked child shutdown did not raise")
            torch_nntile.disconnect()
            os._exit(0)
        _, status = os.waitpid(pid, 0)
        assert os.waitstatus_to_exitcode(status) == 0
        assert torch_nntile.is_remote()
        y = torch.ones(4, dtype=torch.float32).to("nntile")
        assert y.to("cpu").tolist() == [1.0] * 4
        torch_nntile.disconnect()
        """
    )
    assert_client_ok(run_client(script))
