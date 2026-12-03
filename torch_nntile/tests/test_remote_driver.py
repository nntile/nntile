# @copyright (c) 2026-present Skolkovo Institute of Science and Technology
#                              (Skoltech), Russia. All rights reserved.
#
# @file torch_nntile/tests/test_remote_driver.py
# Experimental remote engine: end-to-end client tests (10.2).
# @version 2.0.0

from __future__ import annotations

import json
import signal
import textwrap

import pytest
import torch
from _remote_test_utils import (assert_client_ok, free_tcp_address,
                                kill_daemon, raw_flush_reply,
                                readline_with_timeout, run_client,
                                start_daemon, stop_daemon)


@pytest.fixture(scope="module")
def unix_daemon(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("remote") / "engine.sock")
    proc = start_daemon(path)
    try:
        yield path, proc
    finally:
        kill_daemon(proc)
        # A dead process cannot block, so read any remaining stdout: there
        # must be no second line beyond the listening event.
        extra = proc.stdout.read() if proc.stdout is not None else ""
        assert extra == "", f"daemon printed extra stdout: {extra!r}"


def _script(body: str, listen: str) -> str:
    return textwrap.dedent(
        f"""
        import json
        import torch
        import torch_nntile
        import torch_nntile.training

        LISTEN = {listen!r}
        """
    ) + textwrap.dedent(body)


def test_add_multi_chunk_ingress_and_gather(unix_daemon):
    path, _ = unix_daemon
    script = _script(
        """
        torch_nntile.connect(LISTEN)
        a = torch.arange(4_000_000, dtype=torch.float32).reshape(2000, 2000)
        b = torch.ones_like(a)
        with torch.no_grad():
            an = a.to("nntile")
            bn = b.to("nntile")
        out = an + bn
        result = out.to("cpu")
        torch.testing.assert_close(result, a + b)
        assert torch_nntile.is_remote()
        torch_nntile.disconnect()
        assert not torch_nntile.is_remote()
        """,
        path,
    )
    assert_client_ok(run_client(script))


def test_five_training_steps_with_resident_weights(unix_daemon):
    path, _ = unix_daemon
    body = textwrap.dedent(
        """
        torch.manual_seed(7)
        model = torch_nntile.nn.Linear(8, 4).float()
        model = model.to("nntile")
        opt = torch_nntile.training.SGD(list(model.parameters()), lr=0.2)
        x = torch.randn(5, 8)
        target = torch.randint(0, 4, (5,))
        xn = x.to("nntile")
        tn = target.to("nntile")
        losses = []
        for _ in range(5):
            opt.zero_grad()
            logits = model(xn)
            loss = torch_nntile.training.cross_entropy(logits, tn)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach().to("cpu").item()))
        weight = model.weight.to("cpu")
        print(json.dumps({
            "losses": losses,
            "weight": weight.flatten().tolist(),
        }))
        """
    )
    remote_script = _script(
        "torch_nntile.connect(LISTEN)\n"
        + body
        + "\ntorch_nntile.disconnect()\n",
        path,
    )
    remote = run_client(remote_script)
    assert_client_ok(remote)

    local_body = textwrap.dedent(
        """
        torch_nntile.init_context()
        torch.manual_seed(7)
        model = torch_nntile.nn.Linear(8, 4).float()
        model = model.to("nntile")
        opt = torch_nntile.training.SGD(list(model.parameters()), lr=0.2)
        x = torch.randn(5, 8)
        target = torch.randint(0, 4, (5,))
        xn = x.to("nntile")
        tn = target.to("nntile")
        losses = []
        for _ in range(5):
            opt.zero_grad()
            logits = model(xn)
            loss = torch_nntile.training.cross_entropy(logits, tn)
            loss.backward()
            opt.step()
            torch_nntile.compile_graph()
            torch_nntile.run()
            torch_nntile.wait()
            losses.append(float(loss.detach().to("cpu").item()))
        weight = model.weight.to("cpu")
        print(json.dumps({
            "losses": losses,
            "weight": weight.flatten().tolist(),
        }))
        torch_nntile.shutdown_context()
        """
    )
    local = run_client(_script(local_body, ""))
    assert_client_ok(local)
    remote_out = json.loads(remote.stdout)
    local_out = json.loads(local.stdout)
    torch.testing.assert_close(
        torch.tensor(remote_out["losses"]),
        torch.tensor(local_out["losses"]),
        rtol=1e-4,
        atol=1e-4,
    )
    torch.testing.assert_close(
        torch.tensor(remote_out["weight"]),
        torch.tensor(local_out["weight"]),
        rtol=1e-4,
        atol=1e-4,
    )


def test_int64_bool_round_trip_and_printing(unix_daemon):
    path, _ = unix_daemon
    script = _script(
        """
        torch_nntile.connect(LISTEN)
        indices = torch.tensor([1, 2, 3], dtype=torch.int64)
        mask = torch.tensor([True, False, True], dtype=torch.bool)
        with torch.no_grad():
            i_nnt = indices.to("nntile")
            m_nnt = mask.to("nntile")
        assert i_nnt.to("cpu").equal(indices)
        assert m_nnt.to("cpu").equal(mask)
        print(i_nnt)
        print(m_nnt)
        floats = torch.tensor([1.5, -2.25], dtype=torch.float32).to("nntile")
        print(floats)
        assert floats.to("cpu").tolist() == [1.5, -2.25]
        scalar = torch.tensor(4.5, dtype=torch.float32).to("nntile")
        torch_nntile.wait()
        assert abs(scalar.item() - 4.5) < 1e-6
        torch_nntile.disconnect()
        """,
        path,
    )
    assert_client_ok(run_client(script))


def test_session_attributes_events_and_reconnect(unix_daemon):
    path, proc = unix_daemon
    script = _script(
        """
        session = torch_nntile.connect(LISTEN)
        assert session.listen == LISTEN
        assert isinstance(session.info.get("device"), str)
        assert session.info["device"]
        assert session.info["protocol_version"] == 2
        assert torch_nntile.is_remote()
        x = torch.tensor([1.0, 2.0], dtype=torch.float32).to("nntile")
        assert x.to("cpu").tolist() == [1.0, 2.0]
        assert session.last_phase is not None
        assert "ops" in json.loads(session.last_phase)
        torch_nntile.disconnect()
        assert not torch_nntile.is_remote()
        # A tensor created during the session fails loudly after disconnect.
        try:
            x.to("cpu")
        except RuntimeError:
            pass
        else:
            raise AssertionError("stale tensor read did not fail")
        session = torch_nntile.connect(LISTEN)
        assert session.listen == LISTEN
        y = torch.tensor([3.0, 4.0], dtype=torch.float32).to("nntile")
        assert y.to("cpu").tolist() == [3.0, 4.0]
        torch_nntile.disconnect()
        """,
        path,
    )
    assert_client_ok(run_client(script))


def test_shutdown_context_ends_a_live_session(unix_daemon):
    path, _ = unix_daemon
    script = _script(
        """
        session = torch_nntile.connect(LISTEN)
        x = torch.ones(4, dtype=torch.float32).to("nntile")
        assert x.to("cpu").tolist() == [1.0] * 4
        torch_nntile.shutdown_context()
        assert not torch_nntile.is_remote()
        # The daemon serves a new session right away.
        session = torch_nntile.connect(LISTEN)
        y = torch.ones(4, dtype=torch.float32).to("nntile")
        assert y.to("cpu").tolist() == [1.0] * 4
        torch_nntile.disconnect()
        """,
        path,
    )
    assert_client_ok(run_client(script))


def test_keyboard_interrupt_during_flush_ends_the_session(unix_daemon):
    path, _ = unix_daemon
    script = _script(
        """
        import time
        import torch_nntile.remote as remote

        torch_nntile.connect(LISTEN)
        x = torch.ones(4, dtype=torch.float32).to("nntile")
        original = remote._recv_frame

        def interrupt(*args, **kwargs):
            raise KeyboardInterrupt

        remote._recv_frame = interrupt
        try:
            x.to("cpu")
        except KeyboardInterrupt:
            pass
        else:
            raise AssertionError("flush did not raise KeyboardInterrupt")
        finally:
            remote._recv_frame = original
        assert not torch_nntile.is_remote()
        try:
            x.to("cpu")
        except torch_nntile.DriverUnavailableError:
            pass
        else:
            raise AssertionError("dead session did not fail the next sync")
        torch_nntile.disconnect()
        # The daemon frees the dead session's slot and serves again.
        for _ in range(200):
            try:
                torch_nntile.connect(LISTEN)
                break
            except (torch_nntile.RemoteDriverError,
                    torch_nntile.DriverUnavailableError):
                time.sleep(0.05)
        else:
            raise AssertionError("daemon did not serve again")
        y = torch.ones(4, dtype=torch.float32).to("nntile")
        assert y.to("cpu").tolist() == [1.0] * 4
        torch_nntile.disconnect()
        """,
        path,
    )
    assert_client_ok(run_client(script))


def test_last_phase_records_invalidate(unix_daemon):
    path, _ = unix_daemon
    script = _script(
        """
        session = torch_nntile.connect(LISTEN)
        with torch.no_grad():
            a = torch.ones(4, dtype=torch.float32).to("nntile")
            b = torch.ones(4, dtype=torch.float32).to("nntile")
        temporary = a + b
        del temporary
        a.to("cpu")
        ops = [op["op_name"] for op in json.loads(session.last_phase)["ops"]]
        assert "INVALIDATE" in ops, ops
        torch_nntile.disconnect()
        """,
        path,
    )
    assert_client_ok(run_client(script))


def test_environment_address_and_explicit_argument(unix_daemon):
    path, _ = unix_daemon
    script = _script(
        """
        session = torch_nntile.connect()
        assert session.listen == os.environ["NNTILE_DRIVER_LISTEN"]
        torch_nntile.disconnect()
        # An explicit argument wins over the environment.
        session = torch_nntile.connect(LISTEN)
        assert session.listen == LISTEN
        torch_nntile.disconnect()
        """,
        path,
    ).replace("import torch\n", "import os\nimport torch\n")
    assert_client_ok(
        run_client(script, extra_env={"NNTILE_DRIVER_LISTEN": path})
    )


def test_ingress_payload_bytes_survive_retained_traceback(unix_daemon):
    # Regression: the ingress payload used to be a non-owning memoryview
    # over the CPU tensor. A Limit raised during the send retains that
    # memoryview in the traceback; once the tensor is freed the traceback
    # dangles. The adapter now passes an owned bytes copy, so keeping the
    # exception, dropping the tensor and collecting must leave readable
    # payload locals.
    path, _ = unix_daemon
    script = _script(
        """
        import gc

        import torch_nntile.remote as remote

        remote._MAX_PAYLOAD = 8
        torch_nntile.connect(LISTEN)
        x = torch.ones(4, dtype=torch.float32)
        with torch.no_grad():
            try:
                x.to("nntile")
            except torch_nntile.RemoteDriverError as exc:
                assert exc.code == "Limit", exc.code
                kept = exc
            else:
                raise AssertionError("over-cap ingress did not raise Limit")
        del x
        gc.collect()
        # Walk the retained traceback: every payload local must be owned
        # bytes of the original length (4 * float32 = 16), never a view
        # into the freed tensor.
        saw_payload = False
        tb = kept.__traceback__
        while tb is not None:
            local = tb.tb_frame.f_locals.get("payload")
            if local is not None:
                assert isinstance(local, bytes), type(local)
                assert len(local) == 16, len(local)
                saw_payload = True
            tb = tb.tb_next
        assert saw_payload, "traceback did not expose a payload local"
        assert not torch_nntile.is_remote()
        """,
        path,
    )
    assert_client_ok(run_client(script))


def test_ingress_cap_is_checked_before_any_send():
    # A bytes-like object that reports the cap+1 length but would be
    # expensive to copy. The cap must reject it without calling sendall and
    # without materializing anything: this is the same len() check that
    # rejects an over-cap ingress payload (now an owned bytes copy, so the
    # real 2.4 GB case is a manual check rather than a CI test).
    import torch_nntile.remote as remote

    class HugePayload:
        def __len__(self) -> int:
            return remote._MAX_PAYLOAD + 1

    class RecordingSocket:
        def __init__(self) -> None:
            self.calls: list[object] = []

        def sendall(self, data: object) -> None:
            self.calls.append(data)

    sock = RecordingSocket()
    with pytest.raises(remote.RemoteDriverError) as excinfo:
        remote._send_frame(
            sock, {"type": "Ingress", "node_id": 0}, HugePayload()
        )
    assert excinfo.value.code == "Limit"
    assert sock.calls == []


def test_ingress_over_lowered_cap_ends_session(unix_daemon):
    # End-to-end ingress path with a tiny cap: the owned bytes copy from
    # the C++ adapter is measured and rejected before any send.
    path, _ = unix_daemon
    script = _script(
        """
        import torch_nntile.remote as remote
        remote._MAX_PAYLOAD = 8
        torch_nntile.connect(LISTEN)
        x = torch.ones(4, dtype=torch.float32)
        try:
            with torch.no_grad():
                x.to("nntile")
        except torch_nntile.RemoteDriverError as exc:
            assert exc.code == "Limit", exc.code
        else:
            raise AssertionError("over-cap ingress did not raise Limit")
        assert not torch_nntile.is_remote()
        """,
        path,
    )
    assert_client_ok(run_client(script))


def test_no_memory_latches_and_repeats_after_reconnect(tmp_path):
    # 10.2 NoMemory: a daemon under a 1 MiB chunk class and a 16 MiB device
    # cap. The phase's live tile set exceeds the pool, so the engine's
    # plan-time census throws, latches, and the next session's phase fails
    # the same way (6.2 class 2).
    path = str(tmp_path / "nomem.sock")
    proc = start_daemon(
        path,
        extra_env={
            "NNHAUL_CHUNK_SIZE_MB": "1",
            "NNHAUL_LIMIT_CUDA_MEM": "16",
        },
    )
    try:
        script = _script(
            """
            import time

            def over_cap():
                # Four 2,000,000-element FP32 inputs and three add outputs:
                # at 8 chunks each this is far over the 16-chunk pool.
                vals = [
                    torch.full((2_000_000,), float(i + 1),
                               dtype=torch.float32)
                    for i in range(4)
                ]
                a, b, c, d = [v.to("nntile") for v in vals]
                e = a + b
                f = e + c
                g = f + d
                g.to("cpu")

            torch_nntile.connect(LISTEN)
            try:
                over_cap()
            except torch_nntile.RemoteDriverError as exc:
                assert exc.code == "NoMemory", exc.code
            else:
                raise AssertionError("over-cap phase did not raise NoMemory")
            assert not torch_nntile.is_remote()
            torch_nntile.disconnect()

            # The engine is latched: reconnect and the next phase fails the
            # same way (not a different code, not success).
            for _ in range(200):
                try:
                    torch_nntile.connect(LISTEN)
                    break
                except (torch_nntile.RemoteDriverError,
                        torch_nntile.DriverUnavailableError):
                    time.sleep(0.05)
            else:
                raise AssertionError("daemon did not serve again")
            try:
                over_cap()
            except torch_nntile.RemoteDriverError as exc:
                assert exc.code == "NoMemory", exc.code
            else:
                raise AssertionError("latched engine did not repeat NoMemory")
            torch_nntile.disconnect()
            """,
            path,
        )
        assert_client_ok(run_client(script, timeout=900.0))
    finally:
        kill_daemon(proc)


def test_tcp_loopback_round_trip():
    listen = free_tcp_address()
    proc = start_daemon(listen, extra_env={"NNTILE_DRIVER_LISTEN": ""})
    try:
        script = _script(
            """
            torch_nntile.connect(LISTEN)
            with torch.no_grad():
                a = torch.ones(256, dtype=torch.float32).to("nntile")
                b = torch.full((256,), 2.0, dtype=torch.float32).to("nntile")
            out = a + b
            result = out.to("cpu")
            torch.testing.assert_close(
                result, torch.full((256,), 3.0, dtype=torch.float32)
            )
            # A training step over TCP: resident weights across phases.
            torch.manual_seed(0)
            model = torch_nntile.nn.Linear(4, 2).float().to("nntile")
            opt = torch_nntile.training.SGD(
                list(model.parameters()), lr=0.1
            )
            opt.zero_grad()
            logits = model(torch.randn(3, 4).to("nntile"))
            loss = torch_nntile.training.cross_entropy(
                logits, torch.randint(0, 2, (3,)).to("nntile")
            )
            loss.backward()
            opt.step()
            assert torch.isfinite(loss.detach().to("cpu")).item()
            torch_nntile.disconnect()
            """,
            listen,
        )
        assert_client_ok(run_client(script))
        # The Error reaches the client even when it half-closes right after
        # sending the Flush (the daemon's bounded drain).
        invalid_phase = {
            "nodes": [],
            "ops": [
                {
                    "op_name": "ADD",
                    "inputs": [7, 8],
                    "outputs": [9],
                    "attrs": {},
                }
            ],
        }
        reply = raw_flush_reply(listen, invalid_phase, close_write=True)
        assert reply.get("type") == "Error", reply
        # W-14: an op naming an undeclared node is UnknownOp.
        assert reply.get("code") == "UnknownOp", reply
        assert "op 0" in str(reply.get("message", "")), reply
    finally:
        assert stop_daemon(proc) == 0


def test_sigterm_ends_session_and_daemon_exits_zero():
    listen = free_tcp_address()
    proc = start_daemon(listen)
    env = {"NNTILE_DRIVER_LISTEN": ""}
    script = _script(
        """
        import sys
        torch_nntile.connect(LISTEN)
        x = torch.ones(1024, dtype=torch.float32).to("nntile")
        print("ready", flush=True)
        sys.stdin.readline()
        try:
            x.to("cpu")
        except torch_nntile.DriverUnavailableError:
            pass
        else:
            raise AssertionError("session did not end after SIGTERM")
        assert not torch_nntile.is_remote()
        """,
        listen,
    )
    import subprocess
    import sys

    from conftest import subprocess_environ

    env_full = subprocess_environ(**env)
    client = subprocess.Popen(
        [sys.executable, "-c", script],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env_full,
    )
    try:
        assert readline_with_timeout(client.stdout, 120).strip() == "ready"
        proc.send_signal(signal.SIGTERM)
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
        client.stdin.write("\n")
        client.stdin.flush()
        stdout, stderr = client.communicate(timeout=120)
        assert client.returncode == 0, stdout + stderr
    finally:
        if client.poll() is None:
            client.kill()
            client.wait()
        rc = stop_daemon(proc)
    assert rc == 0


def test_second_sigterm_during_flush_exits_zero():
    listen = free_tcp_address()
    proc = start_daemon(listen)
    script = _script(
        """
        torch_nntile.connect(LISTEN)
        # 64 MiB: the daemon is still compiling/gathering when the two
        # SIGTERMs arrive.
        x = torch.empty(16_000_000, dtype=torch.float32).to("nntile")
        print("flushing", flush=True)
        try:
            x.to("cpu")
        except (torch_nntile.DriverUnavailableError,
                torch_nntile.RemoteDriverError):
            print("ended", flush=True)
        else:
            print("ok", flush=True)
        torch_nntile.disconnect()
        print("done", flush=True)
        """,
        listen,
    )
    import subprocess
    import sys

    from conftest import subprocess_environ

    client = subprocess.Popen(
        [sys.executable, "-c", script],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=subprocess_environ(**{"NNTILE_DRIVER_LISTEN": ""}),
    )
    try:
        assert readline_with_timeout(client.stdout, 120).strip() == "flushing"
        proc.send_signal(signal.SIGTERM)
        proc.send_signal(signal.SIGTERM)
        stdout, stderr = client.communicate(timeout=180)
        assert client.returncode == 0, stdout + stderr
        # The daemon socket is gone: the flush must have ended the session
        # (DriverUnavailableError/RemoteDriverError), not merely returned.
        assert "ended" in stdout, stdout + stderr
        assert "ok" not in stdout, stdout + stderr
        assert "done" in stdout, stdout + stderr
    finally:
        if client.poll() is None:
            client.kill()
            client.wait()
        rc = stop_daemon(proc)
    assert rc == 0
