# @copyright (c) 2026-present Skolkovo Institute of Science and Technology
#                              (Skoltech), Russia. All rights reserved.
#
# @file torch_nntile/tests/test_compiler_seam.py
# The recorder's two sites through the compiler seam (docs/graph.md): the
# upload of a new tensor asks the compiler selected at that moment for the
# staging layout, ahead of the compile gate, and compile_graph() lets the
# selection's error through to its caller; after an upload the selection
# refused, the session needs no reset. The overwrite of a view meets the
# gate first, and a refusal inside its compile is a failed compile. The
# library NNTILE_COMPILER names is the extension's own: it opens, and the
# loader refuses it for want of the entry points.
# @version 2.0.0

from __future__ import annotations

import pytest
import torch

import torch_nntile

_GATE = "NNTILE_ENABLE_LOCAL_COMPILER"
_KNOB = "NNTILE_COMPILER"
_MISSING = "does not export nntile_compiler_api_version and nntile_create_compiler"


def _refused_library() -> str:
    """The extension's own library: a file every wheel has, and no plugin."""
    return str(torch_nntile._C.__file__)


def _upload(values: list[float]) -> torch.Tensor:
    with torch.no_grad():
        return torch.tensor(values, dtype=torch.float32).to("nntile")


def _pending_overwrite() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A view of an uploaded tensor, the uploaded bytes to write into it, and
    the work pending: the add of those bytes to themselves."""
    base = _upload([0.0, 0.0, 0.0, 0.0])
    value = _upload([3.0, 4.0])
    return base[2:], value, value + value


def test_upload_asks_the_selected_compiler_ahead_of_the_gate(monkeypatch):
    """The gate is off: an upload still asks the compiler the knob names."""
    library = _refused_library()
    monkeypatch.delenv(_GATE, raising=False)
    monkeypatch.delenv(_KNOB, raising=False)
    try:
        # With no plugin named the upload passes: the gate is
        # compile_graph()'s, not the upload's.
        _upload([1.0, 2.0])
        # The same upload, a plugin named: refused by the loader, in the
        # loader's words, with nothing of the gate's.
        monkeypatch.setenv(_KNOB, library)
        with pytest.raises(RuntimeError) as caught:
            _upload([1.0, 2.0])
        message = str(caught.value)
        assert f"NNTILE_COMPILER: '{library}' {_MISSING}" in message
        assert "disabled by default" not in message
    finally:
        monkeypatch.delenv(_KNOB, raising=False)
        torch_nntile.reset_graph_session()


def test_compile_graph_lets_the_selection_error_through(monkeypatch):
    """A graph recorded with the default is compiled by the compiler named then."""
    monkeypatch.setenv(_GATE, "1")
    monkeypatch.delenv(_KNOB, raising=False)
    try:
        lhs = _upload([1.0, 2.0])
        rhs = _upload([3.0, 4.0])
        out = lhs + rhs
        assert out.device.type == "nntile"
        assert torch_nntile.has_pending_graph()
        # Named after the recording: the selection is read at the
        # compilation, and its refusal comes through compile_graph().
        library = _refused_library()
        monkeypatch.setenv(_KNOB, library)
        with pytest.raises(RuntimeError) as caught:
            torch_nntile.compile_graph()
        message = str(caught.value)
        assert f"NNTILE_COMPILER: '{library}' {_MISSING}" in message
        assert "disabled by default" not in message
    finally:
        monkeypatch.delenv(_KNOB, raising=False)
        torch_nntile.reset_graph_session()


def test_session_needs_no_reset_after_a_refused_upload(monkeypatch):
    """After an upload the selection refused, the next one passes, with no reset."""
    library = _refused_library()
    monkeypatch.setenv(_GATE, "1")
    monkeypatch.delenv(_KNOB, raising=False)
    try:
        lhs = _upload([1.0, 2.0])
        monkeypatch.setenv(_KNOB, library)
        with pytest.raises(RuntimeError) as caught:
            _upload([3.0, 4.0])
        assert f"NNTILE_COMPILER: '{library}' {_MISSING}" in str(caught.value)
        # The knob unset between, and no reset of the session: the next
        # upload asks the default, and what is recorded from there runs
        # right.
        monkeypatch.delenv(_KNOB, raising=False)
        rhs = _upload([3.0, 4.0])
        out = lhs + rhs
        torch_nntile.compile_graph()
        torch_nntile.run()
        torch_nntile.wait()
        assert out.to("cpu").tolist() == [4.0, 6.0]
    finally:
        monkeypatch.delenv(_KNOB, raising=False)
        torch_nntile.reset_graph_session()


def test_the_overwrite_of_a_view_stops_at_the_gate(monkeypatch):
    """With the gate off, the overwrite of a view stops at the gate, as a read does."""
    library = _refused_library()
    monkeypatch.delenv(_GATE, raising=False)
    monkeypatch.delenv(_KNOB, raising=False)
    try:
        view, value, pending = _pending_overwrite()
        monkeypatch.setenv(_KNOB, library)
        with pytest.raises(RuntimeError) as caught:
            view.copy_(value)
        message = str(caught.value)
        # The overwrite reads the tensor whole first, and the read compiles
        # the work pending: the gate's error, and nothing of the loader's,
        # where an upload of a new tensor is refused by the loader.
        assert "disabled by default" in message
        assert _MISSING not in message
    finally:
        monkeypatch.delenv(_KNOB, raising=False)
        torch_nntile.reset_graph_session()


def test_a_refusal_inside_the_overwrite_of_a_view_is_a_failed_compile(
    monkeypatch,
):
    """The overwrite of a view compiles the work pending: its refusal needs a reset."""
    library = _refused_library()
    monkeypatch.setenv(_GATE, "1")
    monkeypatch.delenv(_KNOB, raising=False)
    try:
        view, value, pending = _pending_overwrite()
        monkeypatch.setenv(_KNOB, library)
        with pytest.raises(RuntimeError) as caught:
            view.copy_(value)
        assert f"NNTILE_COMPILER: '{library}' {_MISSING}" in str(caught.value)
        # The refusal came from the compile inside the overwrite, and it is
        # a failed compile: an upload still passes, and the session refuses
        # to compile again until it is reset.
        monkeypatch.delenv(_KNOB, raising=False)
        more = _upload([5.0, 6.0])
        assert torch_nntile.has_pending_graph()
        with pytest.raises(RuntimeError) as caught:
            torch_nntile.compile_graph()
        assert "reset_graph_session() is required" in str(caught.value)
        assert more.device.type == "nntile"
    finally:
        monkeypatch.delenv(_KNOB, raising=False)
        torch_nntile.reset_graph_session()
