# @copyright (c) 2026-present Skolkovo Institute of Science and Technology
#                              (Skoltech), Russia. All rights reserved.
#
# @file torch_nntile/tests/test_remote_parity.py
# Regression parity for the remote engine: masked SDPA and a tiny GPT-2
# forward must match the same code run locally (~1e-5).
# @version 2.0.0

from __future__ import annotations

import json
import textwrap

import pytest
from _remote_test_utils import (assert_client_ok, kill_daemon,
                                read_daemon_trace, run_client, start_daemon)


@pytest.fixture(scope="module")
def unix_daemon(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("remote_parity") / "engine.sock")
    proc = start_daemon(path)
    try:
        yield path, proc
    finally:
        kill_daemon(proc)


_HEADER = """
import json
import sys
import torch
import torch_nntile
from torch_nntile.nn.sdpa import make_causal_sdpa_mask, sdpa_eager
"""


def _run(mode: str, listen: str, body: str):
    script = _HEADER + textwrap.dedent(
        f"""
        MODE = {mode!r}
        LISTEN = {listen!r}
        if MODE == "remote":
            session = torch_nntile.connect(LISTEN)
            assert torch_nntile.is_remote(), "remote session not installed"
            assert isinstance(session.info.get("device"), str), session.info
            assert session.info["device"], session.info
        else:
            assert not torch_nntile.is_remote(), "local mode is remote"
        """
    ) + textwrap.dedent(body) + textwrap.dedent(
        """
        if MODE == "remote":
            # A no-op _install_hooks would leave the client with no remote
            # activity: no Flush would have reached the daemon.
            assert session.last_phase is not None, "no remote Flush recorded"
            torch_nntile.disconnect()
            assert not torch_nntile.is_remote()
        """
    )
    proc = run_client(script)
    out = assert_client_ok(proc)
    lines = [line for line in out.splitlines() if line.startswith("{")]
    assert lines, f"client printed no JSON result:\n{out}"
    return json.loads(lines[-1])


def _assert_close(got, ref, tol: float) -> float:
    assert len(got) == len(ref), (len(got), len(ref))
    worst = 0.0
    for a, b in zip(got, ref):
        worst = max(worst, abs(a - b))
    assert worst <= tol, f"max abs diff {worst:.6e} > {tol:.1e}"
    return worst


_SDPA_BODY = """
torch.manual_seed(123)
q = torch.randn(2, 8, 16, 4, dtype=torch.float32)
k = torch.randn(2, 8, 16, 4, dtype=torch.float32)
v = torch.randn(2, 8, 16, 4, dtype=torch.float32)
mask = make_causal_sdpa_mask(8)
out = sdpa_eager(
    q.to("nntile"),
    k.to("nntile"),
    v.to("nntile"),
    mask.to("nntile"),
    batch_ndim=2,
)
result = out.to("cpu")
print(json.dumps({"out": result.flatten().tolist()}))
"""


def test_remote_masked_sdpa_matches_local(unix_daemon):
    path, proc = unix_daemon
    local = _run("local", path, _SDPA_BODY)
    remote = _run("remote", path, _SDPA_BODY)
    trace = read_daemon_trace(proc, timeout=5.0)
    assert "session start" in trace, trace
    worst = _assert_close(remote["out"], local["out"], 1e-5)
    print(f"masked SDPA max abs diff: {worst:.6e}")


_GPT2_BODY = """
from transformers import GPT2Config, GPT2LMHeadModel
from torch_nntile.nn.model.gpt2_hf_loader import load_hf_into_gpt2_lm_head
from torch_nntile.nn.model.gpt2_minimal import GPT2LMHead

config = GPT2Config(
    n_layer=2,
    n_head=2,
    n_embd=64,
    n_positions=32,
    vocab_size=128,
    n_inner=256,
    attn_pdrop=0.0,
    resid_pdrop=0.0,
    embd_pdrop=0.0,
    tie_word_embeddings=False,
)
config._attn_implementation = "eager"
torch.manual_seed(0)
hf = GPT2LMHeadModel(config).eval().float()
minimal = GPT2LMHead(config).eval().float()
load_hf_into_gpt2_lm_head(minimal, hf)
torch.manual_seed(7)
input_ids = torch.randint(0, config.vocab_size, (2, 8))
with torch.no_grad():
    minimal = minimal.to("nntile")
    logits = minimal(input_ids.to("nntile"))
    result = logits.to("cpu")
print(json.dumps({"logits": result.flatten().tolist()}))
"""


def test_remote_tiny_gpt2_matches_local(unix_daemon):
    pytest.importorskip("transformers")
    path, proc = unix_daemon
    local = _run("local", path, _GPT2_BODY)
    remote = _run("remote", path, _GPT2_BODY)
    trace = read_daemon_trace(proc, timeout=5.0)
    assert "session start" in trace, trace
    worst = _assert_close(remote["logits"], local["logits"], 1e-5)
    print(f"tiny GPT-2 logits max abs diff: {worst:.6e}")
