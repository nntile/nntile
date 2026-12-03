/*! @copyright (c) 2022-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *                 2023-2026    Artificial Intelligence Research Institute
 *                              (AIRI), Russia. All rights reserved.
 *
 * NNTile is software framework for fast training of big neural networks on
 * distributed-memory heterogeneous systems with GPU acceleration.
 *
 * @file nntile/tests/tile/remote_test_client.hh
 * A minimal synchronous client for the daemon tests: one connection,
 * request/reply over wire_read/wire_write.
 *
 * @version 2.0.0
 * */

#pragma once

#include <nntile/remote_execution_driver.hh>

#include <arpa/inet.h>
#include <netdb.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/un.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace nntile
{
namespace test
{

class TestClient
{
  public:
    TestClient() = default;

    explicit TestClient(std::string const &listen)
    {
        connect(listen);
    }

    ~TestClient()
    {
        close();
    }

    TestClient(TestClient const &) = delete;
    TestClient &operator=(TestClient const &) = delete;

    TestClient(TestClient &&other) noexcept: fd(other.fd)
    {
        other.fd = -1;
    }

    TestClient &operator=(TestClient &&other) noexcept
    {
        if(this != &other)
        {
            close();
            fd = other.fd;
            other.fd = -1;
        }
        return *this;
    }

    void connect(std::string const &listen)
    {
        close();
        if(listen.empty())
        {
            throw std::runtime_error("empty test address");
        }
        if(listen[0] == '/')
        {
            fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
            if(fd < 0)
            {
                throw std::runtime_error("socket");
            }
            sockaddr_un addr{};
            addr.sun_family = AF_UNIX;
            if(listen.size() >= sizeof(addr.sun_path))
            {
                throw std::runtime_error("test socket path too long");
            }
            std::strncpy(addr.sun_path, listen.c_str(),
                sizeof(addr.sun_path) - 1);
            if(::connect(fd, reinterpret_cast<sockaddr *>(&addr),
                    sizeof(addr)) != 0)
            {
                int const err = errno;
                ::close(fd);
                fd = -1;
                throw std::runtime_error(
                    std::string("connect: ") + std::strerror(err));
            }
            set_receive_timeout();
            return;
        }
        auto const colon = listen.rfind(':');
        if(colon == std::string::npos)
        {
            throw std::runtime_error("bad test address");
        }
        std::string const host = listen.substr(0, colon);
        std::string const port = listen.substr(colon + 1);
        addrinfo hints{};
        hints.ai_family = AF_UNSPEC;
        hints.ai_socktype = SOCK_STREAM;
        addrinfo *result = nullptr;
        if(::getaddrinfo(host.c_str(), port.c_str(), &hints, &result) != 0)
        {
            throw std::runtime_error("getaddrinfo");
        }
        int last_err = ECONNREFUSED;
        for(addrinfo *ai = result; ai != nullptr; ai = ai->ai_next)
        {
            int const probe = ::socket(
                ai->ai_family, ai->ai_socktype, ai->ai_protocol);
            if(probe < 0)
            {
                last_err = errno;
                continue;
            }
            if(::connect(probe, ai->ai_addr, ai->ai_addrlen) == 0)
            {
                fd = probe;
                break;
            }
            last_err = errno;
            ::close(probe);
        }
        ::freeaddrinfo(result);
        if(fd < 0)
        {
            throw std::runtime_error(
                std::string("connect: ") + std::strerror(last_err));
        }
        set_receive_timeout();
    }

    bool is_open() const
    {
        return fd >= 0;
    }

    void close()
    {
        if(fd >= 0)
        {
            ::close(fd);
            fd = -1;
        }
    }

    void send(nlohmann::json const &header,
        std::vector<std::uint8_t> const &payload =
            std::vector<std::uint8_t>())
    {
        wire_write(fd, header, payload);
    }

    //! Write a frame without the codec's payload-per-message check, for
    //! the daemon's own protocol tests.
    void send_raw(nlohmann::json const &header,
        std::vector<std::uint8_t> const &payload)
    {
        std::string const head = header.dump();
        std::uint32_t const prefix[2] = {
            htonl(static_cast<std::uint32_t>(head.size())),
            htonl(static_cast<std::uint32_t>(payload.size()))};
        write_bytes(prefix, sizeof(prefix));
        write_bytes(head.data(), head.size());
        if(!payload.empty())
        {
            write_bytes(payload.data(), payload.size());
        }
    }

    //! Send the v2 Handshake and return its reply frame.
    WireFrame handshake(int version = 2)
    {
        send({{"type", "Handshake"}, {"protocol_version", version}});
        return read();
    }

    WireFrame read()
    {
        WireFrame frame;
        if(!wire_read(fd, frame))
        {
            throw std::runtime_error("peer closed");
        }
        return frame;
    }

    //! Read one frame, or return false on end of stream.
    bool read_if_any(WireFrame &frame)
    {
        return wire_read(fd, frame);
    }

    int fd = -1;

  private:
    //! Bound a client read so a stalled daemon fails the test instead of
    //! hanging the suite.
    void set_receive_timeout()
    {
        timeval const timeout{5, 0};
        ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
    }

    void write_bytes(void const *data, std::size_t size)
    {
        auto const *p = static_cast<std::uint8_t const *>(data);
        std::size_t offset = 0;
        while(offset < size)
        {
#ifdef MSG_NOSIGNAL
            ssize_t const sent =
                ::send(fd, p + offset, size - offset, MSG_NOSIGNAL);
#else
            ssize_t const sent = ::send(fd, p + offset, size - offset, 0);
#endif
            if(sent < 0 && errno == EINTR)
            {
                continue;
            }
            if(sent <= 0)
            {
                throw std::runtime_error("test client write failed");
            }
            offset += static_cast<std::size_t>(sent);
        }
    }
};

} // namespace test
} // namespace nntile
