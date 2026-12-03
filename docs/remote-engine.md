<!--
 @copyright (c) 2022-present Skolkovo Institute of Science and Technology
                              (Skoltech), Russia. All rights reserved.
                2023-2026    Artificial Intelligence Research Institute
                              (AIRI), Russia. All rights reserved.

 NNTile is software framework for fast training of big neural networks on
 distributed-memory heterogeneous systems with GPU acceleration.

 @file docs/remote-engine.md
 @version 2.0.0
-->

# Remote engine (experimental)

This is a proof of concept that runs the NNTile engine in another process,
for debugging `torch_nntile` with a GPU you are not sitting at. The client
is an ordinary `torch_nntile` process with no engine of its own; host
copies are sent to the daemon and each flush returns the values you ask
for. Results equal a local run of the same recorded program.

## Two-machine demo

On the GPU host (its address on a network you trust):

```bash
nntile-executiond --listen 10.0.0.2:29500
```

On the laptop, before the first nntile tensor operation:

```python
import torch, torch_nntile

session = torch_nntile.connect("10.0.0.2:29500")
x = torch.randn(1024, 1024).to("nntile")
weight = torch.randn(1024, 1024).to("nntile")
y = x + weight            # recorded, executed by the daemon
print(y.to("cpu"))        # one Flush, gathered back
torch_nntile.disconnect()
```

The daemon prints one `listening` event on stdout when it is ready and one
trace line per Flush on stderr (op count, gathered bytes, compile and run
time, resident nodes); a failed phase emits its trace line plus a separate
`nntile-executiond: error` line with the code and message. That trace is
the example of what a phase looks like.

## Trust model

It has none: anyone who can reach the daemon's socket can run anything on
your GPU; bind it to localhost or a network you trust, and never to a
public interface.

## Start, connect, disconnect

* `nntile-executiond --listen PATH|HOST:PORT` starts the daemon. `PATH`
  is an absolute Unix socket path (there is no `/tmp` default); `HOST:PORT`
  listens on TCP. `--help` prints the usage line.
* Wait for the one-line JSON event on stdout:
  `{"event":"listening","listen":"..."}`.
* `torch_nntile.connect(address)` connects; `address` defaults to
  `NNTILE_DRIVER_LISTEN`. Call it **before the first nntile tensor op**,
  because that op would create a local engine. If you forget, `connect()`
  raises and tells you to run `torch_nntile.shutdown_context()` first.
* `disconnect()` ends the session and returns the process to local
  execution. `shutdown_context()` also ends a session, like
  `disconnect()`.
* `is_remote()` is True from `connect()` until the session ends; it is
  False after a disconnect or an error, and False in a forked child.
* `session.listen` is the address in use, `session.info["device"]` is the
  daemon's GPU name, and `session.last_phase` holds the PhaseIR JSON of the
  last flush sent.

Run the daemon under `nohup` or `journalctl` on a remote host. Its exit
codes: 0 clean stop; 64 usage or a bad address; 3 the address is in use or
unusable; 1 the engine failed to start.

## What works like local

Every op, `.to("nntile")`, `.to("cpu")`, `.item()`, printing, `wait()`,
and a training step end to end. Weights stay resident across phases.

`.to("nntile")` copies the host tensor into the request payload (an owned
`bytes` object). The copy is deliberate: a zero-copy view could outlive
the source tensor if a failed send retained its traceback, causing a
use-after-free. The adapter copies first, then the client checks the
payload length against the 2 GiB cap before any socket write, so an
over-cap tensor briefly costs a second full-size copy: a 2.4 GB tensor
peaks at roughly 4.8 GB before raising `Limit`. That end-to-end case is
checked by hand, not in CI; the cap rule itself is covered by
allocation-free fake-payload tests.

Importing `torch_nntile` installs a process-global override of
`torch.Tensor.__repr__`/`__str__`. It delegates to the original formatting
for every non-nntile tensor, and only intercepts nntile-backed tensors so
printing works before a gather; local torch tensors print exactly as
before.

## What does not

* Security: see the trust model above.
* Recording from several threads during a flush.
* `fork`: a child of a process with a session, live or ended, cannot use
  `torch_nntile` at all. Start workers with `spawn`. Only a fork through
  `os.fork()` is guarded; a child forked by C code inherits the session.
* Checkpoints and named-group tiling.
* A tensor over 2 GiB, a phase over 64 MiB of IR or a reply over 2 GiB
  ends the session (`Limit`).
* Any error ends the session: the next sync point (a host copy, `wait()`
  or a readout) fails until you reconnect or `disconnect()`. Tensors
  created during the session fail loudly after `disconnect()`.
* An out-of-memory phase ends the session and latches the engine, so every
  later phase fails too - restart the daemon. Cap the engine with
  `NNHAUL_LIMIT_CUDA_MEM`.
* An embedding index out of range, or any kernel abort, ends the daemon
  with `SIGABRT`; a phase that never ends survives `SIGTERM` (`kill -9`).

## Errors and remedies

`DriverUnavailableError` means the daemon is unreachable or the connection
ended: start the daemon and check the address - or your own interrupt or a
`SIGTERM` ended the session: reconnect, or `disconnect()` to run locally.

One failure raises nothing: anything that accepts the connection and stays
silent - a service that is not the daemon, or a wedged daemon - makes
`connect()` wait until you interrupt it, and a daemon that wedges
mid-phase does the same to a `wait()` or readout you already sent.

`RemoteDriverError` carries a `.code`:

| Code | Remedy |
|------|--------|
| `Protocol` | A client and a daemon of different wire versions (run the daemon from the same build as your client), or something that is not this daemon is listening at that address. |
| `Busy` | The daemon is in use, or this process already has a session: wait for that session, or disconnect it. |
| `Limit` | Split the tensor, gather less, or flush sooner. |
| `UnknownOp` | The daemon's build does not know the op - as a rule, a daemon from another build, not a bug in the op. |
| `InvalidPhase` | Fix the op the message names. |
| `NoMemory` | The daemon's engine is latched - restart the daemon. |
| `Internal` | Reconnect; if the next phase fails the same way, the engine is latched: restart the daemon. |
