/*! @copyright (c) 2022-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *                 2023-2026    Artificial Intelligence Research Institute
 *                              (AIRI), Russia. All rights reserved.
 *
 * NNTile is software framework for fast training of big neural networks on
 * distributed-memory heterogeneous systems with GPU acceleration.
 *
 * @file nntile/src/remote_execution_driver.cc
 * Wire v2 framing (W-1..W-7) and ExecutionDaemon v2 (6.2): address probe,
 * accept loop, one session thread and PhaseSession per connection.
 *
 * @version 2.0.0
 * */

#include <nntile/remote_execution_driver.hh>

#include <nnhaul/nnhaul.hh> // node_name()
#include <nntile/context.hh>
#include <nntile/phase_session.hh>

#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/types.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

namespace nntile
{

namespace
{

//! Internal signal from the default handshake handler: the peer closed or
//! timed out before a usable handshake. It must close the connection
//! silently, without an Error frame (W-11).
struct HandshakeClosed
{
};

void throw_errno(char const *what)
{
    int const err = errno;
    throw std::runtime_error(
        std::string(what) + ": " + std::strerror(err));
}

void suppress_sigpipe(int fd)
{
#ifdef SO_NOSIGPIPE
    int const one = 1;
    ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#else
    (void)fd;
#endif
}

using SteadyClock = std::chrono::steady_clock;

//! The default handshake bound. ``NNHAUL_HANDSHAKE_TIMEOUT_MS`` is an
//! internal test seam so the absolute-deadline test can run in about a
//! second instead of ten.
SteadyClock::duration handshake_timeout()
{
    if(char const *knob = std::getenv("NNHAUL_HANDSHAKE_TIMEOUT_MS"))
    {
        char *end = nullptr;
        long const value = std::strtol(knob, &end, 10);
        if(end != knob && *end == '\0' && value > 0)
        {
            return std::chrono::milliseconds(value);
        }
    }
    return std::chrono::seconds(10);
}

//! Read exactly ``n`` bytes. Returns false on end of stream at any point.
//! When ``deadline`` is set, every ``recv`` is bounded by the time left
//! until that absolute instant, so a peer that trickles bytes cannot
//! extend the total wait.
bool read_full_until(int fd, void *buf, std::size_t n,
    SteadyClock::time_point const *deadline)
{
    auto *p = static_cast<std::uint8_t *>(buf);
    std::size_t offset = 0;
    while(offset < n)
    {
        if(deadline != nullptr)
        {
            SteadyClock::time_point const now = SteadyClock::now();
            if(now >= *deadline)
            {
                throw std::runtime_error("recv: timed out");
            }
            auto const remaining =
                std::chrono::duration_cast<std::chrono::microseconds>(
                    *deadline - now);
            timeval timeout{};
            timeout.tv_sec = static_cast<time_t>(remaining.count() /
                1000000);
            timeout.tv_usec = static_cast<suseconds_t>(remaining.count() %
                1000000);
            if(timeout.tv_sec == 0 && timeout.tv_usec == 0)
            {
                timeout.tv_usec = 1;
            }
            ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout,
                sizeof(timeout));
        }
        ssize_t const got = ::recv(fd, p + offset, n - offset, 0);
        if(got < 0)
        {
            if(errno == EINTR)
            {
                continue;
            }
            if(errno == EAGAIN || errno == EWOULDBLOCK)
            {
                throw std::runtime_error("recv: timed out");
            }
            throw_errno("recv");
        }
        if(got == 0)
        {
            return false;
        }
        offset += static_cast<std::size_t>(got);
    }
    return true;
}

void write_all(int fd, void const *buf, std::size_t n)
{
    suppress_sigpipe(fd);
    auto const *p = static_cast<std::uint8_t const *>(buf);
    std::size_t offset = 0;
    while(offset < n)
    {
#ifdef MSG_NOSIGNAL
        ssize_t const sent =
            ::send(fd, p + offset, n - offset, MSG_NOSIGNAL);
#else
        ssize_t const sent = ::send(fd, p + offset, n - offset, 0);
#endif
        if(sent < 0)
        {
            if(errno == EINTR)
            {
                continue;
            }
            if(errno == EAGAIN || errno == EWOULDBLOCK)
            {
                throw std::runtime_error("send: timed out");
            }
            throw_errno("send");
        }
        if(sent == 0)
        {
            throw std::runtime_error("write: socket closed");
        }
        offset += static_cast<std::size_t>(sent);
    }
}

bool known_type(std::string const &type)
{
    return type == "Handshake" || type == "HandshakeOk" ||
        type == "Ingress" || type == "IngressDone" ||
        type == "Flush" || type == "FlushDone" || type == "Error";
}

bool payload_allowed(std::string const &type)
{
    return type == "Ingress" || type == "FlushDone";
}

//! Drain what the peer still sends after an Error, for at most one second
//! (6.2). The write side must already be shut down. When ``abort`` is set
//! and becomes true, the drain stops early so a Busy answer cannot delay
//! stop() by a full second.
void drain_after_error(int fd, std::atomic<bool> const *abort = nullptr)
{
    auto const deadline = std::chrono::steady_clock::now() +
        std::chrono::seconds(1);
    char scratch[4096];
    while(true)
    {
        if(abort != nullptr && abort->load())
        {
            break;
        }
        auto const now = std::chrono::steady_clock::now();
        if(now >= deadline)
        {
            break;
        }
        auto const left = std::chrono::duration_cast<
            std::chrono::milliseconds>(deadline - now).count();
        // With no abort pointer (a fatal Error) wait out the whole
        // remaining second in one poll, so an Error written just before a
        // reset is not lost to a short quiet window. With an abort pointer
        // (a Busy answer) poll in short slices and keep waiting until the
        // deadline, re-checking abort, so stop() is delayed by at most one
        // slice.
        int const slice = static_cast<int>(abort != nullptr
            ? std::min<long long>(left, 100) : left);
        pollfd pfd{fd, POLLIN, 0};
        int const rc = ::poll(&pfd, 1, std::max(1, slice));
        if(rc < 0)
        {
            if(errno == EINTR)
            {
                continue;
            }
            break;
        }
        if(rc == 0)
        {
            // A slice timeout only advances the loop; a full timeout with no
            // abort pointer is the deadline.
            if(abort != nullptr)
            {
                continue;
            }
            break;
        }
        if((pfd.revents & (POLLIN | POLLHUP | POLLERR)) == 0)
        {
            break;
        }
        ssize_t const got = ::recv(fd, scratch, sizeof(scratch), 0);
        if(got <= 0)
        {
            if(got < 0 && errno == EINTR)
            {
                continue;
            }
            break;
        }
    }
}

//! Write one Error frame, log it, shut the write side down and drain the
//! peer. Every daemon Error gets exactly one stderr line; NoMemory also
//! states that the engine is latched (6.2).
void send_error_and_close(int fd, std::string const &code,
    std::string const &message, std::atomic<bool> const *abort = nullptr)
{
    if(code == "NoMemory")
    {
        std::fprintf(stderr,
            "nntile-executiond: error code=%s message=%s; the engine is "
            "latched and the daemon must be restarted\n",
            code.c_str(), message.c_str());
    }
    else
    {
        std::fprintf(stderr,
            "nntile-executiond: error code=%s message=%s\n",
            code.c_str(), message.c_str());
    }
    try
    {
        wire_write(fd, {
            {"type", "Error"},
            {"code", code},
            {"message", message},
        });
    }
    catch(...)
    {
    }
    ::shutdown(fd, SHUT_WR);
    drain_after_error(fd, abort);
}

//! Parse an array of integers; a missing or malformed field is Protocol.
std::vector<std::int64_t> parse_id_array(
    nlohmann::json const &header, char const *field)
{
    auto const it = header.find(field);
    if(it == header.end() || !it->is_array())
    {
        throw std::runtime_error(
            std::string("Flush has no integer array '") + field + "'");
    }
    std::vector<std::int64_t> ids;
    ids.reserve(it->size());
    for(auto const &entry: *it)
    {
        if(!entry.is_number_integer())
        {
            throw std::runtime_error(
                std::string("Flush '") + field + "' is not all integers");
        }
        ids.push_back(entry.get<std::int64_t>());
    }
    return ids;
}

std::int64_t parse_int_field(nlohmann::json const &header,
    char const *field)
{
    auto const it = header.find(field);
    if(it == header.end() || !it->is_number_integer())
    {
        throw std::runtime_error(
            std::string("frame has no integer '") + field + "'");
    }
    return it->get<std::int64_t>();
}

std::string device_name_or_default()
{
    // The engine read the node's name from the driver when it started
    // (the device kind's probe); a daemon always has a runtime here,
    // because start() initialises the engine above. A driver that gave
    // no name leaves the kind's own, "cuda", as the default.
    return ::nnhaul::node_name(0);
}

//! Process-wide guard: at most one live ExecutionDaemon, because the
//! engine (CUDA context, NNHaul) is per process (6.2).
std::mutex g_daemon_slot_mutex;
bool g_daemon_slot_live = false;

} // namespace

static bool wire_read_until(int fd, WireFrame &frame,
    SteadyClock::time_point const *deadline)
{
    frame = WireFrame{};
    std::uint8_t prefix[8];
    if(!read_full_until(fd, prefix, sizeof(prefix), deadline))
    {
        return false;
    }
    std::uint32_t header_len = 0;
    std::uint32_t payload_len = 0;
    std::memcpy(&header_len, prefix, 4);
    std::memcpy(&payload_len, prefix + 4, 4);
    header_len = ntohl(header_len);
    payload_len = ntohl(payload_len);
    if(header_len > kWireMaxHeader || payload_len > kWireMaxPayload)
    {
        throw WireError("Limit", "frame exceeds the wire cap");
    }
    std::string header_bytes(header_len, '\0');
    if(header_len != 0 && !read_full_until(fd, header_bytes.data(),
            header_len, deadline))
    {
        return false;
    }
    try
    {
        frame.header = nlohmann::json::parse(header_bytes);
    }
    catch(nlohmann::json::exception const &err)
    {
        throw WireError("Protocol",
            std::string("header is not JSON: ") + err.what());
    }
    if(!frame.header.is_object())
    {
        throw WireError("Protocol", "header is not an object");
    }
    auto const type_it = frame.header.find("type");
    if(type_it == frame.header.end() || !type_it->is_string())
    {
        throw WireError("Protocol", "header has no string 'type'");
    }
    std::string const type = type_it->get<std::string>();
    if(!known_type(type))
    {
        throw WireError("Protocol", "unknown type " + type);
    }
    if(payload_len != 0 && !payload_allowed(type))
    {
        throw WireError("Protocol", "unexpected payload for " + type);
    }
    frame.payload.assign(payload_len, 0);
    if(payload_len != 0 && !read_full_until(fd, frame.payload.data(),
            payload_len, deadline))
    {
        return false;
    }
    return true;
}

bool wire_read(int fd, WireFrame &frame)
{
    return wire_read_until(fd, frame, nullptr);
}

void wire_write(int fd, nlohmann::json const &header,
    std::vector<std::uint8_t> const &payload)
{
    if(!header.is_object())
    {
        throw WireError("Protocol", "header is not an object");
    }
    auto const type_it = header.find("type");
    if(type_it == header.end() || !type_it->is_string())
    {
        throw WireError("Protocol", "header has no string 'type'");
    }
    std::string const type = type_it->get<std::string>();
    if(!known_type(type))
    {
        throw WireError("Protocol", "unknown type " + type);
    }
    if(!payload.empty() && !payload_allowed(type))
    {
        throw WireError("Protocol", "unexpected payload for " + type);
    }
    std::string header_bytes;
    try
    {
        header_bytes = header.dump();
    }
    catch(nlohmann::json::exception const &err)
    {
        throw WireError("Protocol",
            std::string("header is not serialisable: ") + err.what());
    }
    if(header_bytes.size() > kWireMaxHeader)
    {
        throw WireError("Limit", "header exceeds the 64 MiB cap");
    }
    if(payload.size() > kWireMaxPayload)
    {
        throw WireError("Limit", "payload exceeds the 2 GiB cap");
    }
    std::uint32_t prefix[2];
    prefix[0] = htonl(static_cast<std::uint32_t>(header_bytes.size()));
    prefix[1] = htonl(static_cast<std::uint32_t>(payload.size()));
    write_all(fd, prefix, sizeof(prefix));
    write_all(fd, header_bytes.data(), header_bytes.size());
    if(!payload.empty())
    {
        write_all(fd, payload.data(), payload.size());
    }
}

namespace
{

struct Address
{
    bool unix_socket = false;
    std::string path;
    std::string host;
    std::string port;
};

Address parse_address(std::string const &listen)
{
    Address addr;
    if(listen.empty())
    {
        throw DaemonError(64, "an empty --listen address");
    }
    if(listen[0] == '/')
    {
        if(listen.find('\0') != std::string::npos)
        {
            throw DaemonError(64, "the Unix socket path contains a NUL");
        }
        if(listen.size() >= sizeof(sockaddr_un::sun_path))
        {
            throw DaemonError(64, "the Unix socket path is too long");
        }
        addr.unix_socket = true;
        addr.path = listen;
        return addr;
    }
    auto const colon = listen.rfind(':');
    if(colon == std::string::npos || colon == 0 ||
        colon + 1 == listen.size())
    {
        throw DaemonError(64,
            "--listen must be an absolute path or HOST:PORT");
    }
    addr.host = listen.substr(0, colon);
    addr.port = listen.substr(colon + 1);
    bool const digits = std::all_of(addr.port.begin(), addr.port.end(),
        [](char c) { return c >= '0' && c <= '9'; });
    if(!digits)
    {
        throw DaemonError(64, "the port is not in 1-65535");
    }
    char *end = nullptr;
    errno = 0;
    long const port = std::strtol(addr.port.c_str(), &end, 10);
    if(errno != 0 || end == addr.port.c_str() || *end != '\0' ||
        port < 1 || port > 65535)
    {
        throw DaemonError(64, "the port is not in 1-65535");
    }
    // Resolve now so an unresolvable host is a bad address (64), before any
    // socket is created.
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;
    addrinfo *result = nullptr;
    int const rc = ::getaddrinfo(
        addr.host.c_str(), addr.port.c_str(), &hints, &result);
    if(rc != 0 || result == nullptr)
    {
        throw DaemonError(64,
            std::string("the host does not resolve: ") +
            ::gai_strerror(rc));
    }
    ::freeaddrinfo(result);
    return addr;
}

int make_cloexec_socket(int family, int type, int protocol)
{
    int fd;
#ifdef SOCK_CLOEXEC
    fd = ::socket(family, type | SOCK_CLOEXEC, protocol);
    if(fd >= 0)
    {
        return fd;
    }
    if(errno != EINVAL)
    {
        return -1;
    }
#endif
    fd = ::socket(family, type, protocol);
    if(fd >= 0)
    {
        int const flags = ::fcntl(fd, F_GETFD, 0);
        if(flags >= 0)
        {
            ::fcntl(fd, F_SETFD, flags | FD_CLOEXEC);
        }
    }
    return fd;
}

//! A listener socket: close-on-exec and non-blocking, so accept() cannot
//! block past stop()'s poll timeout.
int make_listener_socket(int family, int type, int protocol)
{
    int fd;
#ifdef SOCK_CLOEXEC
    int flags = type | SOCK_CLOEXEC;
#ifdef SOCK_NONBLOCK
    flags |= SOCK_NONBLOCK;
#endif
    fd = ::socket(family, flags, protocol);
    if(fd >= 0)
    {
#ifndef SOCK_NONBLOCK
        int const fl = ::fcntl(fd, F_GETFL, 0);
        if(fl >= 0)
        {
            ::fcntl(fd, F_SETFL, fl | O_NONBLOCK);
        }
#endif
        return fd;
    }
    if(errno != EINVAL)
    {
        return -1;
    }
#endif
    fd = make_cloexec_socket(family, type, protocol);
    if(fd >= 0)
    {
        int const fl = ::fcntl(fd, F_GETFL, 0);
        if(fl >= 0)
        {
            ::fcntl(fd, F_SETFL, fl | O_NONBLOCK);
        }
    }
    return fd;
}

std::string unix_socket_message(std::string const &path,
    char const *what)
{
    int const err = errno;
    return path + ": " + what + ": " + std::strerror(err);
}

//! Unix start order (6.2): lstat, probe with connect, then bind/listen.
int bind_unix(Address const &addr)
{
    struct stat st{};
    if(::lstat(addr.path.c_str(), &st) == 0)
    {
        if(!S_ISSOCK(st.st_mode))
        {
            throw DaemonError(3,
                "the Unix path exists and is not a socket: " + addr.path);
        }
        int const probe = make_cloexec_socket(AF_UNIX, SOCK_STREAM, 0);
        if(probe < 0)
        {
            throw DaemonError(3,
                unix_socket_message(addr.path, "socket"));
        }
        sockaddr_un probe_addr{};
        probe_addr.sun_family = AF_UNIX;
        std::strncpy(probe_addr.sun_path, addr.path.c_str(),
            sizeof(probe_addr.sun_path) - 1);
        socklen_t const probe_len = static_cast<socklen_t>(
            offsetof(sockaddr_un, sun_path) + addr.path.size() + 1);
        int const rc = ::connect(probe,
            reinterpret_cast<sockaddr *>(&probe_addr), probe_len);
        int const connect_errno = errno;
        ::close(probe);
        if(rc == 0)
        {
            throw DaemonError(3,
                "a daemon is already listening at " + addr.path);
        }
        if(connect_errno == ECONNREFUSED)
        {
            if(::unlink(addr.path.c_str()) != 0 && errno != ENOENT)
            {
                throw DaemonError(3,
                    unix_socket_message(addr.path, "unlink stale socket"));
            }
        }
        else if(connect_errno != ENOENT)
        {
            errno = connect_errno;
            throw DaemonError(3,
                unix_socket_message(addr.path, "probe connect"));
        }
    }
    else if(errno != ENOENT)
    {
        throw DaemonError(3,
            unix_socket_message(addr.path, "lstat"));
    }

    int const fd = make_listener_socket(AF_UNIX, SOCK_STREAM, 0);
    if(fd < 0)
    {
        throw DaemonError(3, unix_socket_message(addr.path, "socket"));
    }
    sockaddr_un un{};
    un.sun_family = AF_UNIX;
    std::strncpy(un.sun_path, addr.path.c_str(), sizeof(un.sun_path) - 1);
    socklen_t const un_len = static_cast<socklen_t>(
        offsetof(sockaddr_un, sun_path) + addr.path.size() + 1);
    if(::bind(fd, reinterpret_cast<sockaddr *>(&un), un_len) != 0)
    {
        int const err = errno;
        ::close(fd);
        errno = err;
        throw DaemonError(3, unix_socket_message(addr.path, "bind"));
    }
    if(::listen(fd, 16) != 0)
    {
        int const err = errno;
        ::close(fd);
        ::unlink(addr.path.c_str());
        errno = err;
        throw DaemonError(3, unix_socket_message(addr.path, "listen"));
    }
    return fd;
}

int bind_tcp(Address const &addr)
{
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;
    addrinfo *result = nullptr;
    int const rc = ::getaddrinfo(
        addr.host.c_str(), addr.port.c_str(), &hints, &result);
    if(rc != 0 || result == nullptr)
    {
        throw DaemonError(64,
            std::string("the host does not resolve: ") +
            ::gai_strerror(rc));
    }
    int last_errno = 0;
    int chosen = -1;
    for(addrinfo *ai = result; ai != nullptr; ai = ai->ai_next)
    {
        int const fd = make_listener_socket(
            ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if(fd < 0)
        {
            last_errno = errno;
            continue;
        }
        int const one = 1;
        ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        if(::bind(fd, ai->ai_addr, ai->ai_addrlen) != 0)
        {
            last_errno = errno;
            ::close(fd);
            continue;
        }
        if(::listen(fd, 16) != 0)
        {
            last_errno = errno;
            ::close(fd);
            continue;
        }
        chosen = fd;
        break;
    }
    ::freeaddrinfo(result);
    if(chosen < 0)
    {
        throw DaemonError(3,
            "cannot listen on " + addr.host + ":" + addr.port + ": " +
            std::strerror(last_errno == 0 ? EADDRINUSE : last_errno));
    }
    return chosen;
}

} // namespace

struct ExecutionDaemon::Impl
{
    std::string listen;
    Address address;
    int listen_fd = -1;

    std::mutex mutex;
    std::atomic<bool> stopping{false};
    int session_fd = -1;
    bool session_running = false;
    std::thread loop_thread;
    std::thread session_thread;

    std::mutex lifecycle_mutex;
    std::mutex stop_mutex;
    std::atomic<bool> starting{false};
    std::atomic<bool> stop_requested{false};
    bool attempted = false;
    bool holds_slot = false;
    std::unique_ptr<Context> ctx;
    std::string device_name;
    HandshakeHandler handshake_handler;
    bool handshake_handler_set = false;

    explicit Impl(std::string listen_): listen(std::move(listen_))
    {
    }

    //! Returns an accepted descriptor, -1 when there is nothing to accept
    //! within the poll slice, or -2 on a permanent poll/accept error (the
    //! loop then exits instead of spinning).
    int accept_one()
    {
        while(true)
        {
            pollfd pfd{listen_fd, POLLIN, 0};
            int const rc = ::poll(&pfd, 1, 100);
            if(rc < 0)
            {
                if(errno == EINTR)
                {
                    continue;
                }
                return -2;
            }
            if(pfd.revents & (POLLNVAL | POLLERR | POLLHUP))
            {
                // The listener is invalid or failed permanently; spinning
                // on it would never accept anything.
                return -2;
            }
            if(rc == 0 || (pfd.revents & POLLIN) == 0)
            {
                return -1;
            }
            int fd;
#ifdef SOCK_CLOEXEC
            fd = ::accept4(listen_fd, nullptr, nullptr, SOCK_CLOEXEC);
            if(fd < 0 && errno == EINVAL)
            {
                fd = ::accept(listen_fd, nullptr, nullptr);
                if(fd >= 0)
                {
                    int const flags = ::fcntl(fd, F_GETFD, 0);
                    if(flags >= 0)
                    {
                        ::fcntl(fd, F_SETFD, flags | FD_CLOEXEC);
                    }
                }
            }
#else
            fd = ::accept(listen_fd, nullptr, nullptr);
            if(fd >= 0)
            {
                int const flags = ::fcntl(fd, F_GETFD, 0);
                if(flags >= 0)
                {
                    ::fcntl(fd, F_SETFD, flags | FD_CLOEXEC);
                }
            }
#endif
            if(fd < 0)
            {
                if(errno == EINTR || errno == EAGAIN ||
                    errno == EWOULDBLOCK || errno == ECONNABORTED)
                {
                    continue;
                }
                if(errno == EMFILE || errno == ENFILE ||
                    errno == ENOBUFS || errno == ENOMEM)
                {
                    // Resource exhaustion: back off instead of spinning.
                    std::this_thread::sleep_for(
                        std::chrono::milliseconds(10));
                    continue;
                }
                return -2;
            }
            return fd;
        }
    }

    void reap_finished_locked(std::thread &finished)
    {
        if(session_thread.joinable() && !session_running)
        {
            finished = std::move(session_thread);
        }
    }

    void loop()
    {
        while(true)
        {
            std::thread finished;
            bool leaving = false;
            {
                std::lock_guard<std::mutex> lock(mutex);
                if(stopping)
                {
                    // stop() joins a still-joinable session thread after
                    // this loop returns; do not move it into a local here.
                    leaving = true;
                }
                else
                {
                    reap_finished_locked(finished);
                }
            }
            if(finished.joinable())
            {
                finished.join();
            }
            if(leaving)
            {
                // The listener is closed by this thread only, below.
                break;
            }

            int const fd = accept_one();
            if(fd == -2)
            {
                // A permanent poll/accept error (e.g. the listener became
                // invalid): stop the loop rather than spin forever. Mark the
                // daemon stopping and shut the live session down, then join
                // that thread, so this exit matches a normal stop().
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    stopping.store(true);
                    if(session_fd >= 0)
                    {
                        ::shutdown(session_fd, SHUT_RDWR);
                    }
                }
                if(session_thread.joinable())
                {
                    session_thread.join();
                }
                break;
            }
            if(fd < 0)
            {
                std::lock_guard<std::mutex> lock(mutex);
                if(stopping)
                {
                    break;
                }
                continue;
            }

            bool stop_now = false;
            bool busy = false;
            std::thread previous;
            {
                std::lock_guard<std::mutex> lock(mutex);
                reap_finished_locked(previous);
                if(stopping)
                {
                    stop_now = true;
                }
                else if(session_fd >= 0 || session_running)
                {
                    busy = true;
                }
                else
                {
                    session_fd = fd;
                    session_running = true;
                }
            }
            if(previous.joinable())
            {
                previous.join();
            }
            if(stop_now)
            {
                ::close(fd);
                break;
            }
            if(busy)
            {
                // Answer inline, before holding the hand-off mutex: the
                // bounded drain must not hold stop() up.
                send_error_and_close(fd, "Busy",
                    "another session is already active", &stopping);
                ::close(fd);
                continue;
            }
            try
            {
                session_thread = std::thread([this, fd]() { serve(fd); });
            }
            catch(...)
            {
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    if(session_fd == fd)
                    {
                        session_fd = -1;
                    }
                    session_running = false;
                }
                ::close(fd);
            }
        }
        if(listen_fd >= 0)
        {
            ::close(listen_fd);
            listen_fd = -1;
        }
    }

    void serve(int fd) noexcept;

    //! The public default: the version-only exchange of W-11.
    void default_handshake(int fd);

    //! Returns true once the handshake completed, so a failed handshake
    //! is not counted as a session.
    bool serve_impl(int fd);
};

void ExecutionDaemon::Impl::serve(int fd) noexcept
{
    bool started = false;
    try
    {
        started = serve_impl(fd);
    }
    catch(...)
    {
        // Never let a session take the daemon down.
    }
    {
        // S-10: clear the slot under the mutex before the descriptor is
        // closed, so stop() never shuts down a closed descriptor.
        std::lock_guard<std::mutex> lock(mutex);
        if(session_fd == fd)
        {
            session_fd = -1;
        }
        session_running = false;
    }
    ::close(fd);
    if(started)
    {
        std::fprintf(stderr, "nntile-executiond: session end\n");
    }
}

void ExecutionDaemon::Impl::default_handshake(int fd)
{
    // W-11: one absolute deadline covers the prefix, header and payload.
    // Each recv is given only the time that remains, so a peer that
    // trickles one byte at a time cannot stretch the bound.
    SteadyClock::time_point const deadline =
        SteadyClock::now() + handshake_timeout();

    WireFrame frame;
    try
    {
        if(!wire_read_until(fd, frame, &deadline))
        {
            // W-11: a silent handshake peer is simply closed.
            throw HandshakeClosed();
        }
    }
    catch(WireError const &)
    {
        // A framing violation is Protocol/Limit; serve() maps it.
        throw;
    }
    catch(HandshakeClosed const &)
    {
        throw;
    }
    catch(std::exception const &)
    {
        // W-11: a timeout is a silent close, like end of stream.
        throw HandshakeClosed();
    }

    // Evaluate every handshake field inside one try: an unsigned JSON
    // integer above INT64_MAX makes get<int64_t>() throw out_of_range,
    // which must become Protocol rather than a silent close.
    bool bad_handshake = false;
    try
    {
        bad_handshake =
            frame.header.value("type", std::string()) != "Handshake" ||
            !frame.header.contains("protocol_version") ||
            !frame.header["protocol_version"].is_number_integer() ||
            frame.header["protocol_version"].get<std::int64_t>() != 2;
    }
    catch(std::exception const &)
    {
        bad_handshake = true;
    }
    if(bad_handshake)
    {
        throw WireError("Protocol", "expected Handshake v2");
    }

    // W-11: the handshake is the only bounded receive.
    timeval const no_timeout{0, 0};
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &no_timeout,
        sizeof(no_timeout));

    wire_write(fd, {
        {"type", "HandshakeOk"},
        {"protocol_version", 2},
        {"device", device_name},
    });
}

bool ExecutionDaemon::Impl::serve_impl(int fd)
{
    // GIL: set_handshake_handler() is forbidden after start(), so the
    // std::function is immutable for the daemon's lifetime. Use it by
    // reference, never copy it here: a private handler may own Python
    // objects, and this session thread holds no GIL guarantee.
    HandshakeHandler const &handler = handshake_handler;
    try
    {
        if(handler)
        {
            handler(fd);
        }
        else
        {
            default_handshake(fd);
        }
    }
    catch(WireError const &err)
    {
        // A handler may throw WireError; the daemon maps it to one Error.
        send_error_and_close(fd, err.code, err.what());
        return false;
    }
    catch(HandshakeClosed const &)
    {
        return false;
    }
    catch(std::exception const &)
    {
        return false;
    }
    catch(...)
    {
        return false;
    }

    std::fprintf(stderr, "nntile-executiond: session start\n");

    PhaseSession session;
    while(true)
    {
        WireFrame message;
        try
        {
            if(!wire_read(fd, message))
            {
                break;
            }
        }
        catch(WireError const &err)
        {
            send_error_and_close(fd, err.code, err.what());
            break;
        }
        catch(std::exception const &)
        {
            break;
        }

        std::string const type = message.header["type"].get<std::string>();
        if(type == "Ingress")
        {
            std::int64_t node_id = 0;
            try
            {
                node_id = parse_int_field(message.header, "node_id");
            }
            catch(std::exception const &err)
            {
                send_error_and_close(fd, "Protocol", err.what());
                break;
            }
            catch(...)
            {
                send_error_and_close(fd, "Protocol",
                    "malformed Ingress header");
                break;
            }
            try
            {
                session.stage_ingress(node_id, std::move(message.payload));
            }
            catch(...)
            {
                send_error_and_close(fd, "Internal",
                    "ingress staging failed");
                break;
            }
            try
            {
                wire_write(fd, {{"type", "IngressDone"}});
            }
            catch(...)
            {
                break;
            }
        }
        else if(type == "Flush")
        {
            nlohmann::json phase_ir;
            std::vector<std::int64_t> gather_ids;
            std::vector<std::int64_t> invalidate_ids;
            try
            {
                auto const phase_it = message.header.find("phase_ir");
                if(phase_it == message.header.end() ||
                    !phase_it->is_object())
                {
                    throw std::runtime_error(
                        "Flush has no object 'phase_ir'");
                }
                phase_ir = *phase_it;
                gather_ids = parse_id_array(message.header, "gather_ids");
                invalidate_ids = parse_id_array(
                    message.header, "invalidate_ids");
            }
            catch(std::exception const &err)
            {
                send_error_and_close(fd, "Protocol", err.what());
                break;
            }
            catch(...)
            {
                send_error_and_close(fd, "Protocol",
                    "malformed Flush header");
                break;
            }

            std::vector<std::uint8_t> payload;
            try
            {
                payload = session.flush(
                    phase_ir, gather_ids, invalidate_ids);
            }
            catch(PhaseSessionError const &err)
            {
                // The per-Flush trace is emitted for failures too, with the
                // same fields as the success line where they exist.
                std::fprintf(stderr,
                    "nntile-executiond: flush failed ops=%zu gather=%zu "
                    "compile=%.3fms run=%.3fms resident=%zu code=%s "
                    "message=%s\n",
                    session.last_phase_ops(),
                    session.last_gather_bytes(),
                    session.last_compile_ms(), session.last_run_ms(),
                    session.resident_nodes(), err.code.c_str(), err.what());
                send_error_and_close(fd, err.code, err.what());
                break;
            }
            catch(std::exception const &err)
            {
                std::fprintf(stderr,
                    "nntile-executiond: flush failed ops=%zu gather=%zu "
                    "compile=%.3fms run=%.3fms resident=%zu code=Internal "
                    "message=%s\n",
                    session.last_phase_ops(),
                    session.last_gather_bytes(),
                    session.last_compile_ms(), session.last_run_ms(),
                    session.resident_nodes(), err.what());
                send_error_and_close(fd, "Internal", err.what());
                break;
            }
            catch(...)
            {
                std::fprintf(stderr,
                    "nntile-executiond: flush failed ops=%zu gather=%zu "
                    "compile=%.3fms run=%.3fms resident=%zu code=Internal "
                    "message=unknown exception\n",
                    session.last_phase_ops(),
                    session.last_gather_bytes(),
                    session.last_compile_ms(), session.last_run_ms(),
                    session.resident_nodes());
                send_error_and_close(fd, "Internal",
                    "unknown exception in Flush");
                break;
            }

            std::fprintf(stderr,
                "nntile-executiond: flush ops=%zu gather=%zu "
                "compile=%.3fms run=%.3fms resident=%zu\n",
                session.last_phase_ops(), session.last_gather_bytes(),
                session.last_compile_ms(), session.last_run_ms(),
                session.resident_nodes());
            try
            {
                wire_write(fd, {{"type", "FlushDone"}}, payload);
            }
            catch(WireError const &err)
            {
                // A WireError is thrown before any byte is written (header
                // validation, serialisation or a size cap; the write_all
                // failures are plain exceptions), so the client has not seen
                // a partial FlushDone: send one Error and drain.
                send_error_and_close(fd, err.code, err.what());
                break;
            }
            catch(...)
            {
                // The write failed after it may have started: an Error frame
                // now would follow a partial FlushDone and desync the client.
                // Close without appending anything.
                std::fprintf(stderr,
                    "nntile-executiond: failed to write FlushDone; "
                    "closing the connection\n");
                try
                {
                    ::shutdown(fd, SHUT_WR);
                    drain_after_error(fd);
                }
                catch(...)
                {
                }
                break;
            }
        }
        else
        {
            send_error_and_close(fd, "Protocol",
                "unexpected frame " + type);
            break;
        }
    }

    session.teardown();
    return true;
}

ExecutionDaemon::ExecutionDaemon(std::string listen):
    impl_(std::make_unique<Impl>(std::move(listen)))
{
}

ExecutionDaemon::~ExecutionDaemon()
{
    stop();
}

void ExecutionDaemon::start()
{
    // The lifecycle mutex is held across state publication and thread
    // creation. stop() takes the same mutex (and signals stop_requested
    // before waiting), so a concurrent stop cannot be lost and cannot
    // free state under a starting loop.
    std::lock_guard<std::mutex> lifecycle(impl_->lifecycle_mutex);
    if(impl_->attempted)
    {
        throw DaemonError(64, "start() may be called only once");
    }
    {
        std::lock_guard<std::mutex> slot(g_daemon_slot_mutex);
        if(g_daemon_slot_live)
        {
            throw DaemonError(64,
                "another ExecutionDaemon is already live in this process");
        }
        g_daemon_slot_live = true;
    }
    impl_->holds_slot = true;
    impl_->attempted = true;
    impl_->starting.store(true);
    impl_->stop_requested.store(false);

    auto release_slot = [this]()
    {
        if(impl_->holds_slot)
        {
            std::lock_guard<std::mutex> slot(g_daemon_slot_mutex);
            g_daemon_slot_live = false;
            impl_->holds_slot = false;
        }
    };

    int listen_fd = -1;
    Address address;
    bool bound = false;
    bool published = false;
    try
    {
        address = parse_address(impl_->listen);
        listen_fd = address.unix_socket
            ? bind_unix(address) : bind_tcp(address);
        bound = true;

        // CUDA is initialised last, after the listener is up and probed,
        // so a second daemon exits 3 without touching a context.
        if(!context_initialized())
        {
            try
            {
                impl_->ctx = std::make_unique<Context>(-1);
            }
            catch(std::exception const &err)
            {
                throw DaemonError(1,
                    std::string("cannot initialise the engine: ") +
                    err.what());
            }
        }
        impl_->device_name = device_name_or_default();

        if(impl_->stop_requested.load())
        {
            // stop() arrived while start() was publishing: roll back and
            // leave the daemon stopped rather than run a loop nobody owns.
            ::close(listen_fd);
            if(address.unix_socket)
            {
                ::unlink(address.path.c_str());
            }
            impl_->ctx.reset();
            impl_->starting.store(false);
            release_slot();
            return;
        }

        impl_->address = std::move(address);
        impl_->listen_fd = listen_fd;
        published = true;
        impl_->stopping.store(false);
        impl_->session_fd = -1;
        impl_->session_running = false;
        try
        {
            impl_->loop_thread = std::thread([this]() { impl_->loop(); });
        }
        catch(std::exception const &err)
        {
            // address is now impl_->address; the local is moved from.
            ::close(listen_fd);
            impl_->listen_fd = -1;
            if(impl_->address.unix_socket)
            {
                ::unlink(impl_->address.path.c_str());
            }
            try
            {
                impl_->ctx.reset();
            }
            catch(...)
            {
            }
            impl_->starting.store(false);
            release_slot();
            // A resource failure creating the accept-loop thread. Code 1 is
            // "the engine/daemon failed to start"; a failed start leaves no
            // listener behind and a second start is refused with 64.
            throw DaemonError(1,
                std::string("cannot start the accept loop thread: ") +
                err.what());
        }
        catch(...)
        {
            ::close(listen_fd);
            impl_->listen_fd = -1;
            if(impl_->address.unix_socket)
            {
                ::unlink(impl_->address.path.c_str());
            }
            try
            {
                impl_->ctx.reset();
            }
            catch(...)
            {
            }
            impl_->starting.store(false);
            release_slot();
            throw DaemonError(1, "cannot start the accept loop thread");
        }
        impl_->starting.store(false);
    }
    catch(...)
    {
        if(!published)
        {
            if(bound)
            {
                ::close(listen_fd);
                if(address.unix_socket)
                {
                    ::unlink(address.path.c_str());
                }
            }
            try
            {
                impl_->ctx.reset();
            }
            catch(...)
            {
            }
            impl_->starting.store(false);
            release_slot();
        }
        throw;
    }
}

void ExecutionDaemon::set_handshake_handler(HandshakeHandler handler)
{
    // start() holds the same mutex from its first instruction, so this
    // check cannot race a start that is publishing the listener.
    std::lock_guard<std::mutex> lifecycle(impl_->lifecycle_mutex);
    if(impl_->attempted)
    {
        throw DaemonError(64,
            "set_handshake_handler() must be called before start()");
    }
    if(impl_->handshake_handler_set)
    {
        throw DaemonError(64,
            "set_handshake_handler() may be called only once");
    }
    if(!handler)
    {
        // An empty std::function would silently select the default
        // handshake, hiding a broken custom policy.
        throw DaemonError(64,
            "set_handshake_handler() requires a non-empty handler");
    }
    impl_->handshake_handler = std::move(handler);
    impl_->handshake_handler_set = true;
}

void ExecutionDaemon::stop() noexcept
{
    std::lock_guard<std::mutex> stop_lock(impl_->stop_mutex);
    if(impl_->starting.load())
    {
        // Signal a start() that is still publishing to roll back. It holds
        // the lifecycle mutex until it has done so or published the loop.
        impl_->stop_requested.store(true);
    }
    bool joinable = false;
    {
        std::lock_guard<std::mutex> lifecycle(impl_->lifecycle_mutex);
        joinable = impl_->loop_thread.joinable();
        if(!joinable && !impl_->starting.load() && impl_->holds_slot)
        {
            std::lock_guard<std::mutex> slot(g_daemon_slot_mutex);
            g_daemon_slot_live = false;
            impl_->holds_slot = false;
        }
    }
    if(!joinable)
    {
        return;
    }
    {
        std::lock_guard<std::mutex> lock(impl_->mutex);
        impl_->stopping.store(true);
        if(impl_->session_fd >= 0)
        {
            ::shutdown(impl_->session_fd, SHUT_RDWR);
        }
    }
    impl_->loop_thread.join();
    if(impl_->session_thread.joinable())
    {
        impl_->session_thread.join();
    }
    try
    {
        impl_->ctx.reset();
    }
    catch(...)
    {
    }
    {
        std::lock_guard<std::mutex> lifecycle(impl_->lifecycle_mutex);
        if(impl_->holds_slot)
        {
            std::lock_guard<std::mutex> slot(g_daemon_slot_mutex);
            g_daemon_slot_live = false;
            impl_->holds_slot = false;
        }
    }
}

std::string const &ExecutionDaemon::listen() const
{
    return impl_->listen;
}

std::string const &ExecutionDaemon::device_name() const
{
    return impl_->device_name;
}

} // namespace nntile
