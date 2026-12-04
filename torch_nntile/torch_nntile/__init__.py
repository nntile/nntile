# @copyright (c) 2026-present Skolkovo Institute of Science and Technology
#                              (Skoltech), Russia. All rights reserved.
#
# @file torch_nntile/torch_nntile/__init__.py
# Register the PyTorch nntile device (PrivateUse1).
# @version 2.0.0

"""PyTorch nntile device (PrivateUse1; requires libnntile).

The classic nntile kernel stack lives under :mod:`torch_nntile.nn`
(``functional``, ``module``, ``model``). Autograd is PyTorch's.
"""

from __future__ import annotations

import atexit
import os
import sys

import torch

from ._build_info import BUILT_WITH_CUDA
from ._cuda_deps import ensure_linux_cuda_deps

ensure_linux_cuda_deps(required=BUILT_WITH_CUDA)

# Classic nntile::kernel ops live under torch_nntile.nn (functional /
# module / model).
from . import _C  # noqa: E402, F401 - loads kernels and allocator
from . import kernels as kernels  # noqa: E402, F401
from . import nn as nn  # noqa: E402

_registered = False
_atexit_shutdown_registered = False


def _install_nntile_tensor_printing() -> None:
    """Print nntile tensors by reading a host copy.

    PyTorch's ``_tensor_str`` formats through ``isfinite``/``abs``/``ne`` and
    a few more aten ops that the nntile device intentionally does not
    implement. ``print(tensor)`` and ``repr(tensor)`` are diagnostics, so
    gather the values to CPU instead of failing.
    """
    if getattr(torch.Tensor, "_nntile_print_installed", False):
        return
    original_repr = torch.Tensor.__repr__

    def _repr(self, *, tensor_contents=None):
        if self.device.type != "nntile":
            return original_repr(self, tensor_contents=tensor_contents)
        try:
            host = self.to("cpu")
            return original_repr(host, tensor_contents=tensor_contents)
        except Exception:
            # A dead session or an unflushed local graph still gets a repr.
            return (
                f"tensor(..., device='{self.device}', "
                f"dtype={self.dtype})"
            )

    def _str(self):
        # ``str(tensor)`` mirrors ``repr(tensor)`` for every device.
        return _repr(self)

    torch.Tensor.__repr__ = _repr
    torch.Tensor.__str__ = _str
    torch.Tensor._nntile_print_installed = True


_install_nntile_tensor_printing()


def built_with_cuda() -> bool:
    """Return whether this install was compiled with CUDA support."""
    return bool(BUILT_WITH_CUDA)


def _register_shutdown_atexit() -> None:
    global _atexit_shutdown_registered
    if _atexit_shutdown_registered:
        return
    atexit.register(_shutdown_on_exit)
    _atexit_shutdown_registered = True


def _shutdown_on_exit() -> None:
    remote = sys.modules.get(__name__ + ".remote")
    if remote is not None and remote._session_installed():
        # C-4: a remote session has no local engine; disconnect ends it.
        shutdown_context()
        return
    if is_context_initialized():
        try:
            wait()
        except Exception:
            # A latched device/plan fault must not skip teardown at exit.
            pass
        shutdown_context()


class _NntileBackendModule:
    """Minimal torch.nntile runtime module required by PyTorch 2.12+."""

    @staticmethod
    def is_initialized() -> bool:
        return True

    @staticmethod
    def is_available() -> bool:
        return True

    @staticmethod
    def current_device() -> int:
        return 0

    @staticmethod
    def _is_in_bad_fork() -> bool:
        return False

    @staticmethod
    def manual_seed_all(seed: int) -> None:
        del seed

    @staticmethod
    def device_count() -> int:
        return 1

    @staticmethod
    def get_amp_supported_dtype() -> list[torch.dtype]:
        # RoPE / HF disable autocast around float32 math; torch still
        # requires this hook when device_type is ``nntile``.
        return [torch.float16, torch.bfloat16]


def _register_backend() -> None:
    global _registered
    if _registered:
        return
    torch.utils.rename_privateuse1_backend("nntile")
    torch.utils.generate_methods_for_privateuse1_backend()
    torch._register_device_module("nntile", _NntileBackendModule)
    _registered = True


_register_backend()

device = torch.device("nntile")

# Opt-in local TensorGraph → TileGraph compiler (Dana). Platform kernels
# leave this unset so compile_graph(), execute(), and .to("cpu") auto-flush
# fail by default.
_LOCAL_COMPILER_ENV = "NNTILE_ENABLE_LOCAL_COMPILER"
_LOCAL_COMPILER_DISABLED_MSG = (
    "TensorGraph compilation is disabled by default. "
    "Set NNTILE_ENABLE_LOCAL_COMPILER=1 or use the NNTile "
    "platform."
)


def local_compiler_enabled() -> bool:
    """Return whether this process may lower a TensorGraph locally.

    Requires ``NNTILE_ENABLE_LOCAL_COMPILER=1``. Any other value, including
    unset, keeps the local compiler off. Gates public :func:`compile_graph`,
    legacy :func:`execute`, and C++ ``.to("cpu")`` auto-flush.
    """
    return os.environ.get(_LOCAL_COMPILER_ENV, "") == "1"


def _require_local_compiler() -> None:
    if _C.platform_session_active():
        raise RuntimeError(
            "the server compiles; use .to('cpu') or torch_nntile.wait() "
            "(local compile is disabled on the platform)"
        )
    if not local_compiler_enabled():
        raise RuntimeError(_LOCAL_COMPILER_DISABLED_MSG)


def init_context(
    ncuda: int = -1,
    verbose: int = 0,
    *,
    cpu_fallback: bool = False,
    simulate: bool = False,
    account_id: str | None = None,
) -> None:
    """Configure NNHaul workers, or connect to nntile-server.

    libnnhaul is GPU-only and creates one CUDA worker. Select the GPU with
    ``CUDA_VISIBLE_DEVICES``. There are no CPU-worker or disk
    out-of-core arguments in 2.0.

    When ``NNTILE_SERVER_SOCKET`` is set, this process is a platform
    kernel: no local NNHaul, no hardware knobs. ``.to("nntile")``
    Ingresses bytes and ``.to("cpu")`` Flushes the recorded TensorGraph.

    Otherwise records ops into a shared TensorGraph; call
    :func:`compile_graph` or :func:`execute` (both require
    ``NNTILE_ENABLE_LOCAL_COMPILER=1``) to compile on this process.

    ``cpu_fallback`` must stay False: unregistered aten ops raise
    instead of silently copying nntile tensors to CPU. Move data only
    with ``.to("nntile")`` / ``.to("cpu")``.

    ``simulate=True`` (or ``NNHAUL_SIMULATE=1``) starts NNHaul in
    simulate-only mode: plans are built, checked, derived and timed with
    no CUDA device. Read the estimate with :func:`simulation_result`.
    """
    socket = os.environ.get("NNTILE_SERVER_SOCKET", "").strip()
    if socket:
        from . import _platform

        _platform.connect(account_id=account_id)
        _register_shutdown_atexit()
        return
    del account_id
    _C.init_context(
        ncuda,
        verbose,
        cpu_fallback,
        simulate,
    )
    _register_shutdown_atexit()


def execute() -> None:
    """Compile and submit the pending TensorGraph (does **not** wait).

    Equivalent to :func:`compile_graph` then :func:`run`. Call :func:`wait`
    to synchronize and reclaim. Prefer the split API in training loops.

    Off by default: same ``NNTILE_ENABLE_LOCAL_COMPILER=1`` gate as
    :func:`compile_graph`.
    """
    _require_local_compiler()
    _C.execute()


def compile_graph() -> None:
    """Lower and compile the pending TensorGraph into the session Runtime.

    Off by default. Set ``NNTILE_ENABLE_LOCAL_COMPILER=1`` to compile
    locally (researcher on their own box). Without that exact value this
    raises ``RuntimeError``; use the NNTile platform to compile on a
    shared node. Legacy :func:`execute` and host ``.to("cpu")`` auto-flush
    use the same gate so a shared-node kernel cannot lower locally.

    Does **not** wait for a prior :func:`run`. The next phase may be sealed
    and submitted while NNHaul is still executing an earlier phase; call
    :func:`wait` when host-side results or reclaim are required.
    """
    _require_local_compiler()
    _C.compile_graph()


def run() -> None:
    """Submit the compiled graph to NNHaul (asynchronous; does not wait).

    Reclaim is ordinary ``INVALIDATE`` ops in the submitted stream: last
    ``TensorRef`` drop records ``tensor::invalidate``, and
    :func:`compile_graph` also appends INVALIDATE for unmarked phase temps.
    Free the step autograd graph (``del loss`` after ``loss.detach()``) before
    :func:`compile_graph` so those temps are unmarked. ``del`` of inputs after
    their last recorded use is safe (invalidate is ordered after that use).
    Only :func:`wait` joins NNHaul (host readout / shutdown).
    """
    _C.run()


def reset_graph_session() -> None:
    """Discard the compiled graph session and recorder state."""
    _C.reset_graph_session()


def has_pending_graph() -> bool:
    return _C.has_pending_graph()


def is_context_initialized() -> bool:
    return _C.is_context_initialized()


def is_cpu_fallback_enabled() -> bool:
    return _C.is_cpu_fallback_enabled()


def backend() -> str:
    """Name of the execution backend (NNTile 2.0 has exactly one)."""
    return "nnhaul"


def join_predecessor() -> int:
    """Join the older in-flight batch, leaving the newest running.

    Returns the joined batch sequence, or 0 when there is no predecessor.
    Used by the pipelined training loop to overlap the next phase's issue
    with the previous phase's GPU work.
    """
    return int(_C.join_predecessor())


def wait() -> None:
    """Join NNHaul after :func:`run` for host-visible completion.

    Pin release / async tile reclaim already ran at the end of :func:`run`.
    Compacts TensorGraph history so the next :func:`compile_graph` stays
    O(phase). Call before host readout (``.to("cpu")``) or
    :func:`shutdown_context`. Required for clean CUDA teardown when
    ``ncuda > 0``.
    """
    _C.wait_for_all()


wait_for_all = wait


def clear_profile() -> None:
    """Reset the global cost profile."""
    _C.clear_profile()


def save_profile(path: str) -> None:
    """Save the global cost profile (editable text)."""
    _C.save_profile(path)


def load_profile(path: str) -> None:
    """Load the global cost profile."""
    _C.load_profile(path)


def profile_text() -> str:
    """Read the global cost profile as editable text."""
    return _C.profile_text()


def set_simulation_default(microsec: float) -> None:
    """Fallback duration in MICROSECONDS for unmodeled ops/channels.

    0 clears the programmatic override; NNHAUL_SIM_DEFAULT still
    applies."""
    _C.set_simulation_default(float(microsec))


def ensure_context() -> None:
    """Create the lazy nntile context (normally on the first op)."""
    _C.ensure_context()


def is_simulated() -> bool:
    """Whether the current NNHaul runtime is simulate-only."""
    return _C.is_simulated()


def simulation_result() -> dict:
    """Estimated time and swimlanes of a simulate-only run.

    Only meaningful when :func:`init_context` was called with
    ``simulate=True`` (or ``NNHAUL_SIMULATE=1``). Returns a dict with
    ``run_makespan``, per-plan ``plans``, per-op ``trace``, lane rows
    (worker/bus direction) and the full/touched swimlane text.
    """
    return _C.simulation_result()


def shutdown_context() -> None:
    """Shut down libnntile / NNHaul and release the global context.

    Flushes any pending TensorGraph and graph session, waits for workers, then
    calls ``Context::shutdown``. Safe to call multiple times. An ``atexit`` hook
    registered by :func:`init_context` runs the same teardown automatically.
    A remote session is disconnected instead: there is no local engine.
    """
    remote = sys.modules.get(__name__ + ".remote")
    if remote is not None and remote._session_installed():
        remote._check_not_forked_child()
        remote.disconnect()
        return
    if _C.platform_session_active():
        from . import _platform

        _platform.teardown()
    _C.shutdown_context()


def set_axis_group_name(tensor: torch.Tensor, names: dict[int, str]) -> None:
    """Name TensorGraph axis groups for selected dimensions of a tensor.

    Only the listed dimensions are named; others stay unnamed. Names propagate
    to merged axis groups when ops combine tensors. Call before
    :func:`execute` in graph mode.
    """
    _C.set_axis_group_name(tensor, names)


def set_axis_group_tiling(
    name: str, tile_sizes: int | list[int] | tuple[int, ...]
) -> None:
    """Set tiling for a named axis group before :func:`execute`.

    ``tile_sizes`` may be a uniform tile size (``int``) or explicit per-tile
    sizes (``list``/``tuple``) that sum to the axis extent.
    """
    _C.set_axis_group_tiling(name, tile_sizes)


def format_axis_groups() -> str:
    """Return axis-group summary for the pending TensorGraph.

    Format matches the axis-group section of C++ ``TensorGraph::to_string``.
    """
    return _C.format_axis_groups()


def print_axis_groups() -> None:
    """Print axis-group summary for the pending TensorGraph to stdout."""
    _C.print_axis_groups()


def pending_op_names() -> list[str]:
    """Return op names in the pending TensorGraph phase."""
    return list(_C.pending_op_names())


def format_pending_data_sizes() -> str:
    """Pending TensorGraph data nbytes grouped by tensor name."""
    return str(_C.format_pending_data_sizes())


def print_info() -> None:
    """Print cumulative ``compile_graph`` / ``run`` / ``wait`` / host-readout timing.

    Useful for comparing nntile overhead against a torch CPU baseline.
    """
    import sys

    sys.stdout.flush()
    _C.print_info()
    sys.stdout.flush()


def record_nntile_seconds() -> float:
    """Cumulative nntile record time in seconds (``record(nntile)``).

    Snapshot around a train-step record window. Remaining record wall is
    PyTorch overhead (``record(torch)``): Python, autograd, and dispatch
    into nntile kernels.
    """
    return float(_C.record_nntile_seconds())


_REMOTE_EXPORTS = frozenset(
    {
        "connect",
        "disconnect",
        "is_remote",
        "RemoteSession",
        "RemoteDriverError",
        "DriverUnavailableError",
    }
)


def __getattr__(name: str):
    """Lazily expose the experimental remote-engine client (PEP 562)."""
    if name in _REMOTE_EXPORTS:
        from . import remote

        return getattr(remote, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "device",
    "_C",
    "built_with_cuda",
    "BUILT_WITH_CUDA",
    "init_context",
    "simulation_result",
    "is_simulated",
    "ensure_context",
    "clear_profile",
    "save_profile",
    "load_profile",
    "profile_text",
    "set_simulation_default",
    "execute",
    "local_compiler_enabled",
    "join_predecessor",
    "compile_graph",
    "run",
    "reset_graph_session",
    "has_pending_graph",
    "is_context_initialized",
    "is_cpu_fallback_enabled",
    "wait",
    "wait_for_all",
    "shutdown_context",
    "set_axis_group_name",
    "set_axis_group_tiling",
    "format_axis_groups",
    "print_axis_groups",
    "pending_op_names",
    "format_pending_data_sizes",
    "print_info",
    "record_nntile_seconds",
    "connect",
    "disconnect",
    "is_remote",
    "RemoteSession",
    "RemoteDriverError",
    "DriverUnavailableError",
    "nn",
    "kernels",
]
