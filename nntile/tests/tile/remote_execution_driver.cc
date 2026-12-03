/*! @copyright (c) 2022-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *                 2023-2026    Artificial Intelligence Research Institute
 *                              (AIRI), Russia. All rights reserved.
 *
 * NNTile is software framework for fast training of big neural networks on
 * distributed-memory heterogeneous systems with GPU acceleration.
 *
 * @file nntile/tests/tile/remote_execution_driver.cc
 * Test wire v2 framing and message heads (W-1..W-7).
 *
 * @version 2.0.0
 * */

#include <nntile/remote_execution_driver.hh>

#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>

#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <cstring>
#include <vector>

using namespace nntile;

namespace
{

struct SocketPair
{
    int fds[2] = {-1, -1};

    SocketPair()
    {
        REQUIRE(::socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0);
    }

    ~SocketPair()
    {
        if(fds[0] >= 0)
        {
            ::close(fds[0]);
        }
        if(fds[1] >= 0)
        {
            ::close(fds[1]);
        }
    }
};

void write_raw(int fd, void const *data, std::size_t size)
{
    auto const *p = static_cast<std::uint8_t const *>(data);
    std::size_t offset = 0;
    while(offset < size)
    {
        ssize_t const sent = ::write(fd, p + offset, size - offset);
        REQUIRE(sent > 0);
        offset += static_cast<std::size_t>(sent);
    }
}

} // namespace

TEST_CASE("remote wire round trips a frame and a payload", "[remote_execution_driver]")
{
    SocketPair pair;
    WireFrame frame;
    nlohmann::json const handshake = {
        {"type", "Handshake"}, {"protocol_version", 2}};
    wire_write(pair.fds[0], handshake);
    REQUIRE(wire_read(pair.fds[1], frame));
    REQUIRE(frame.header == handshake);
    REQUIRE(frame.payload.empty());

    std::vector<std::uint8_t> const payload{1, 2, 3, 4};
    nlohmann::json const done = {{"type", "FlushDone"}};
    wire_write(pair.fds[0], done, payload);
    REQUIRE(wire_read(pair.fds[1], frame));
    REQUIRE(frame.header == done);
    REQUIRE(frame.payload == payload);
}

TEST_CASE("remote wire rejects malformed heads", "[remote_execution_driver]")
{
    SECTION("not an object")
    {
        SocketPair pair;
        REQUIRE_THROWS_AS(
            wire_write(pair.fds[0], nlohmann::json::array()), WireError);
    }
    SECTION("no string type")
    {
        SocketPair pair;
        REQUIRE_THROWS_AS(
            wire_write(pair.fds[0], nlohmann::json{{"type", 7}}), WireError);
    }
    SECTION("unknown type")
    {
        SocketPair pair;
        REQUIRE_THROWS_AS(
            wire_write(pair.fds[0], nlohmann::json{{"type", "Bogus"}}),
            WireError);
    }
    SECTION("payload on a head that forbids it")
    {
        SocketPair pair;
        REQUIRE_THROWS_AS(
            wire_write(pair.fds[0], nlohmann::json{{"type", "Handshake"}},
                std::vector<std::uint8_t>{1}),
            WireError);
    }
}

TEST_CASE("remote wire reads a protocol error from bytes", "[remote_execution_driver]")
{
    SocketPair pair;
    std::string const bad = "not json";
    std::uint32_t prefix[2] = {htonl(static_cast<std::uint32_t>(bad.size())),
        htonl(0)};
    write_raw(pair.fds[0], prefix, sizeof(prefix));
    write_raw(pair.fds[0], bad.data(), bad.size());
    WireFrame frame;
    bool threw = false;
    try
    {
        wire_read(pair.fds[1], frame);
    }
    catch(WireError const &err)
    {
        threw = true;
        REQUIRE(err.code == "Protocol");
    }
    REQUIRE(threw);
}

TEST_CASE("remote wire caps the counts before payload", "[remote_execution_driver]")
{
    SECTION("header over 64 MiB")
    {
        SocketPair pair;
        std::uint32_t prefix[2] = {htonl(kWireMaxHeader + 1), htonl(0)};
        write_raw(pair.fds[0], prefix, sizeof(prefix));
        WireFrame frame;
        bool threw = false;
        try
        {
            wire_read(pair.fds[1], frame);
        }
        catch(WireError const &err)
        {
            threw = true;
            REQUIRE(err.code == "Limit");
        }
        REQUIRE(threw);
    }
    SECTION("payload over 2 GiB")
    {
        SocketPair pair;
        std::uint32_t prefix[2] = {htonl(2), htonl(kWireMaxPayload + 1)};
        write_raw(pair.fds[0], prefix, sizeof(prefix));
        WireFrame frame;
        bool threw = false;
        try
        {
            wire_read(pair.fds[1], frame);
        }
        catch(WireError const &err)
        {
            threw = true;
            REQUIRE(err.code == "Limit");
        }
        REQUIRE(threw);
    }
}

TEST_CASE("remote wire treats a cut frame as end of stream", "[remote_execution_driver]")
{
    SECTION("no bytes")
    {
        SocketPair pair;
        ::close(pair.fds[0]);
        pair.fds[0] = -1;
        WireFrame frame;
        REQUIRE_FALSE(wire_read(pair.fds[1], frame));
    }
    SECTION("part of the prefix")
    {
        SocketPair pair;
        std::uint32_t const first = htonl(10);
        write_raw(pair.fds[0], &first, 3);
        ::close(pair.fds[0]);
        pair.fds[0] = -1;
        WireFrame frame;
        REQUIRE_FALSE(wire_read(pair.fds[1], frame));
    }
    SECTION("header cut short")
    {
        SocketPair pair;
        std::uint32_t prefix[2] = {htonl(10), htonl(0)};
        write_raw(pair.fds[0], prefix, sizeof(prefix));
        ::close(pair.fds[0]);
        pair.fds[0] = -1;
        WireFrame frame;
        REQUIRE_FALSE(wire_read(pair.fds[1], frame));
    }
    SECTION("payload cut short")
    {
        SocketPair pair;
        std::string const head = "{\"type\":\"Ingress\"}";
        std::uint32_t prefix[2] = {
            htonl(static_cast<std::uint32_t>(head.size())), htonl(8)};
        write_raw(pair.fds[0], prefix, sizeof(prefix));
        write_raw(pair.fds[0], head.data(), head.size());
        ::close(pair.fds[0]);
        pair.fds[0] = -1;
        WireFrame frame;
        REQUIRE_FALSE(wire_read(pair.fds[1], frame));
    }
}

TEST_CASE("remote wire rejects malformed heads on read", "[remote_execution_driver]")
{
    auto feed = [](char const *head)
    {
        SocketPair pair;
        std::uint32_t prefix[2] = {
            htonl(static_cast<std::uint32_t>(std::strlen(head))), htonl(0)};
        write_raw(pair.fds[0], prefix, sizeof(prefix));
        write_raw(pair.fds[0], head, std::strlen(head));
        WireFrame frame;
        bool threw = false;
        try
        {
            wire_read(pair.fds[1], frame);
        }
        catch(WireError const &err)
        {
            threw = true;
            REQUIRE(err.code == "Protocol");
        }
        REQUIRE(threw);
    };
    feed("[]");
    feed("{}");
    feed("{\"type\":7}");
    feed("{\"type\":\"Bogus\"}");
}

namespace
{

std::size_t wire_itemsize(std::string const &dtype)
{
    if(dtype == "float16" || dtype == "bfloat16")
    {
        return 2;
    }
    if(dtype == "float32" || dtype == "int32")
    {
        return 4;
    }
    if(dtype == "float64" || dtype == "int64")
    {
        return 8;
    }
    if(dtype == "bool")
    {
        return 1;
    }
    FAIL("unsupported test dtype " << dtype);
    return 0;
}

std::size_t wire_nelems(std::vector<std::int64_t> const &shape)
{
    std::size_t count = 1;
    for(std::int64_t dim: shape)
    {
        count *= static_cast<std::size_t>(dim);
    }
    return count;
}

} // namespace

TEST_CASE("remote wire round trips every message type", "[remote_execution_driver]")
{
    auto round_trip = [](nlohmann::json const &header,
                         std::vector<std::uint8_t> const &payload)
    {
        SocketPair pair;
        wire_write(pair.fds[0], header, payload);
        WireFrame frame;
        REQUIRE(wire_read(pair.fds[1], frame));
        REQUIRE(frame.header == header);
        REQUIRE(frame.payload == payload);
    };

    round_trip({{"type", "Handshake"}, {"protocol_version", 2}}, {});
    round_trip({{"type", "HandshakeOk"}, {"device", "test-gpu"}}, {});
    round_trip({{"type", "Ingress"}, {"id", 5}, {"dtype", "float32"}},
        std::vector<std::uint8_t>{1, 2, 3, 4});
    round_trip({{"type", "IngressDone"}}, {});
    round_trip({
        {"type", "Flush"},
        {"phase_ir", {
            {"nodes", nlohmann::json::array()},
            {"ops", nlohmann::json::array()},
        }},
        {"gather_ids", {1, 2}},
        {"invalidate_ids", {3}},
    }, {});
    round_trip({{"type", "FlushDone"}, {"gather_ids", {1}}},
        std::vector<std::uint8_t>{9, 9, 9, 9});
    round_trip({{"type", "Error"}, {"code", "Protocol"},
        {"message", "bad head"}}, {});
}

TEST_CASE("remote FlushDone framing round trips a multi-id payload",
    "[remote_execution_driver]")
{
    struct Spec
    {
        std::int64_t id;
        std::vector<std::int64_t> shape;
        char const *dtype;
    };
    std::vector<Spec> const specs = {
        {7, {2, 3}, "float32"},
        {9, {4}, "float64"},
        {11, {5}, "int64"},
    };

    // Framing only: this test sizes and writes its own payload. The
    // production rule that PhaseSession::flush returns exactly the gather
    // sum is asserted in phase_session.cc; the client's reconciliation of
    // the same sum is test_remote_client_errors.py's. The ids are explicit
    // so the frame still carries a multi-id FlushDone header.
    std::vector<std::int64_t> gather_ids;
    std::size_t expected = 0;
    for(Spec const &spec: specs)
    {
        gather_ids.push_back(spec.id);
        expected += wire_nelems(spec.shape) * wire_itemsize(spec.dtype);
    }
    REQUIRE(expected == 6 * 4 + 4 * 8 + 5 * 8);

    nlohmann::json const header = {
        {"type", "FlushDone"}, {"gather_ids", gather_ids}};
    std::vector<std::uint8_t> const payload(expected, 0x5a);
    SocketPair pair;
    wire_write(pair.fds[0], header, payload);
    WireFrame frame;
    REQUIRE(wire_read(pair.fds[1], frame));
    REQUIRE(frame.header == header);
    REQUIRE(frame.payload.size() == expected);
    REQUIRE(frame.payload == payload);
}
