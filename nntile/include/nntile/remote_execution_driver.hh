/*! @copyright (c) 2022-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *                 2023-2026    Artificial Intelligence Research Institute
 *                              (AIRI), Russia. All rights reserved.
 *
 * NNTile is software framework for fast training of big neural networks on
 * distributed-memory heterogeneous systems with GPU acceleration.
 *
 * @file include/nntile/remote_execution_driver.hh
 * Wire v2 framing and messages (W-1..W-7) and the remote execution daemon
 * (6.2): one engine, one session at a time.
 *
 * @version 2.0.0
 * */

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

namespace nntile
{

//! 64 MiB header cap and 2 GiB payload cap (W-2).
constexpr std::uint32_t kWireMaxHeader = 64u * 1024u * 1024u;
constexpr std::uint32_t kWireMaxPayload = 2u * 1024u * 1024u * 1024u;

//! A framing or protocol failure. ``code`` is ``Protocol`` or ``Limit``.
struct WireError: std::runtime_error
{
    std::string code;

    WireError(std::string code_, std::string message):
        std::runtime_error(std::move(message)),
        code(std::move(code_))
    {
    }
};

struct WireFrame
{
    nlohmann::json header;
    std::vector<std::uint8_t> payload;
};

//! Read one frame. Returns false on a clean end of stream before the
//! first byte of a prefix; a frame cut short is also a plain end of
//! stream (W-7). Throws ``WireError`` for a limit or protocol violation.
bool wire_read(int fd, WireFrame &frame);

//! Write one frame; the payload must be empty unless the message allows
//! one (W-3). Throws ``WireError{Protocol}`` or ``WireError{Limit}``.
void wire_write(int fd, nlohmann::json const &header,
    std::vector<std::uint8_t> const &payload =
        std::vector<std::uint8_t>());

//! ``start()`` failure. Codes: 64 a bad address or a second start, 3 an
//! address in use or unusable, 1 the engine or the accept loop thread
//! failed to start.
struct DaemonError: std::runtime_error
{
    int code;

    DaemonError(int code_, std::string message):
        std::runtime_error(std::move(message)),
        code(code_)
    {
    }
};

//! A per-connection handshake handler: it receives the accepted socket
//! and must complete its exchange before returning. It may use the public
//! ``wire_read``/``wire_write`` and may throw ``WireError``; the daemon
//! maps that to one ``Error`` and ends the session. Any other exception
//! closes the connection silently.
//!
//! The descriptor is owned by the daemon: the handler must not close or
//! shut it down. A custom handler must supply its own ``device`` string in
//! its ``HandshakeOk`` reply; it may read ``ExecutionDaemon::device_name()``
//! (public, cached by ``start()``; the cached value itself is private but
//! this accessor is not). The handler runs on the session thread, which
//! holds no GIL guarantee: a private handler that touches Python must
//! acquire it itself. The handler is held by reference after ``start()``
//! (the setter is forbidden then); the daemon never copies it on the
//! session thread.
//!
//! A handler that captures Python objects must be destroyed with the GIL
//! held. It lives in the daemon until the daemon is destroyed, so tear the
//! daemon down on a thread that holds the GIL (the pybind wrapper does).
//!
//! Forking during the handshake window is unguarded by the client's session
//! guard, but harmless: the child inherits no installed session object (the
//! client installs one only after the handshake succeeds), so its at-fork
//! path is the ordinary no-session path.
using HandshakeHandler = std::function<void(int fd)>;

//! A daemon on an absolute Unix socket path or ``HOST:PORT``. It owns the
//! process's one engine and serves one session at a time.
class ExecutionDaemon
{
  public:
    explicit ExecutionDaemon(std::string listen);

    ~ExecutionDaemon();

    ExecutionDaemon(ExecutionDaemon const &) = delete;
    ExecutionDaemon &operator=(ExecutionDaemon const &) = delete;

    //! Bind, listen, probe the address, then initialise CUDA. May be
    //! called once.
    void start();

    //! Install the per-connection handshake policy. The default is the
    //! public version-only exchange (W-11): read one frame within 10 s,
    //! require ``Handshake``/``protocol_version`` 2, answer ``HandshakeOk``
    //! with the cached device name, ``Error{Protocol}`` on a violation and
    //! a silent close on a timeout or end of stream. A private build may
    //! install its own handler here to add authentication or a different
    //! token; the public tree ships no security.
    //!
    //! Must be called before ``start()`` and at most once, with a
    //! non-empty handler; otherwise throws ``DaemonError{64}``. An empty
    //! ``std::function`` is rejected rather than silently selecting the
    //! default.
    void set_handshake_handler(HandshakeHandler handler);

    //! Idempotent; shuts the session socket down and joins the threads.
    void stop() noexcept;

    std::string const &listen() const;

    //! Public accessor for the device name cached by ``start()``; valid once
    //! ``start()`` has returned. A custom handshake handler may use it in
    //! its reply. (The cached member is private; this getter is the public
    //! way to read it.)
    std::string const &device_name() const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace nntile
