# @copyright (c) 2026-present Skolkovo Institute of Science and Technology
#                              (Skoltech), Russia. All rights reserved.
#
# @file torch_nntile/torch_nntile/executiond.py
# Experimental remote-engine launcher: nntile-executiond.
# @version 2.0.0

"""Launch the experimental NNTile execution daemon.

``python -m torch_nntile.executiond --listen PATH|HOST:PORT`` (also the
``nntile-executiond`` console script) starts one engine and serves one
remote ``torch_nntile`` session at a time. See ``docs/remote-engine.md``.
"""

from __future__ import annotations

import json
import signal
import sys
import threading

from . import _C

USAGE = "usage: nntile-executiond --listen PATH|HOST:PORT [--help]"


def _usage_error(message: str | None = None) -> int:
    if message:
        print(f"nntile-executiond: {message}", file=sys.stderr)
    print(USAGE, file=sys.stderr)
    return 64


def _parse_args(argv: list[str]) -> tuple[str | None, int | None]:
    """Return ``(listen, exit_code)``; ``listen`` is None on a usage error."""
    listen: str | None = None
    index = 0
    while index < len(argv):
        arg = argv[index]
        if arg == "--help":
            print(USAGE)
            return None, 0
        if arg == "--listen":
            if index + 1 >= len(argv):
                return None, _usage_error("--listen needs an address")
            if listen is not None:
                return None, _usage_error("--listen given more than once")
            listen = argv[index + 1]
            index += 2
            continue
        return None, _usage_error(f"unknown argument {arg!r}")
    if listen is None:
        return None, _usage_error("--listen is required")
    return listen, None


def _stop_daemon(daemon: object) -> None:
    # Shutdown is now unconditional. Ignore any further SIGTERM so an extra
    # one that lands while stop() finishes the current phase (or during
    # interpreter finalization) cannot terminate the process with -15: the
    # contract is a zero exit after the phase.
    try:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    except (ValueError, OSError):
        pass
    # ``stop()`` is idempotent; an interrupt may surface after it returns.
    while True:
        try:
            daemon.stop()  # type: ignore[attr-defined]
            return
        except KeyboardInterrupt:
            continue


def main(argv: list[str] | None = None) -> int:
    """Run the launcher and return its process exit code (9.1)."""
    args = list(sys.argv[1:] if argv is None else argv)
    listen, exit_code = _parse_args(args)
    if exit_code is not None:
        return exit_code
    assert listen is not None

    daemon = _C.ExecutionDaemon(listen)

    def _on_sigterm(signum: int, frame: object) -> None:
        del signum, frame
        stop_requested.set()
        raise KeyboardInterrupt

    try:
        try:
            daemon.start()
        except _C.DaemonError as exc:
            code = getattr(exc, "code", None)
            print(f"nntile-executiond: {exc}", file=sys.stderr)
            return int(code) if code is not None else 1
        # The handler and the event exist only after a successful start, and
        # before the listening line: a SIGTERM during startup cannot race the
        # event, and a ready daemon can always be stopped.
        stop_requested = threading.Event()
        signal.signal(signal.SIGTERM, _on_sigterm)
        print(
            json.dumps({"event": "listening", "listen": listen}),
            flush=True,
        )
    except KeyboardInterrupt:
        # An interrupt before the listening line still stops the daemon.
        _stop_daemon(daemon)
        return 0

    try:
        try:
            stop_requested.wait()
        except KeyboardInterrupt:
            pass
        _stop_daemon(daemon)
    except KeyboardInterrupt:
        # An interrupt in the handler's own few bytecodes, after stop().
        _stop_daemon(daemon)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
