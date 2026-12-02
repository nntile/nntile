# @copyright (c) 2026-present Skolkovo Institute of Science and Technology
#                              (Skoltech), Russia. All rights reserved.
#
# @file torch_nntile/tests/test_platform_readout.py
# F9 probe for the logical platform mode (10.2): stub hooks make
# .to("cpu") return values without a local NNHaul session.
# @version 2.0.0

from __future__ import annotations

import torch

import torch_nntile


def test_platform_readout_logical_stub_hooks():
    """Two ingresses, one flush, and the stub's bytes in the destination."""
    ingress_calls: list[tuple[int, bytes, list[int], str]] = []
    flush_calls: list[tuple[str, list[int], bool]] = []
    # .to("cpu") gathers one FP32 logical with two elements.
    gathered = torch.tensor([7.0, 8.0], dtype=torch.float32)

    def _ingress(
        node_id: int,
        payload: bytes,
        shape: list[int],
        dtype: str,
    ) -> None:
        ingress_calls.append(
            (node_id, bytes(payload), list(shape), str(dtype))
        )

    def _flush(
        phase_json: str,
        gather_ids: list[int],
        wait_only: bool,
    ) -> bytes:
        flush_calls.append((phase_json, list(gather_ids), wait_only))
        if wait_only:
            return b""
        return gathered.numpy().tobytes()

    torch_nntile._C.set_platform_hooks(_ingress, _flush)
    try:
        with torch.no_grad():
            lhs = torch.tensor([1.0, 2.0], dtype=torch.float32).to("nntile")
            rhs = torch.tensor([3.0, 4.0], dtype=torch.float32).to("nntile")
        out = lhs + rhs
        with torch.no_grad():
            result = out.to("cpu")
    finally:
        torch_nntile._C.clear_platform_hooks()
        torch_nntile.reset_graph_session()

    assert len(ingress_calls) == 2
    assert ingress_calls[0][1] == torch.tensor(
        [1.0, 2.0], dtype=torch.float32).numpy().tobytes()
    assert ingress_calls[1][1] == torch.tensor(
        [3.0, 4.0], dtype=torch.float32).numpy().tobytes()
    assert ingress_calls[0][2] == [2]
    assert ingress_calls[1][2] == [2]
    assert ingress_calls[0][3] == "float32"
    assert ingress_calls[1][3] == "float32"

    assert len(flush_calls) == 1
    assert flush_calls[0][2] is False
    assert len(flush_calls[0][1]) == 1

    torch.testing.assert_close(result, gathered)
