/*! @copyright (c) 2022-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *                 2023-2026    Artificial Intelligence Research Institute
 *                              (AIRI), Russia. All rights reserved.
 *
 * NNTile is software framework for fast training of big neural networks on
 * distributed-memory heterogeneous systems with GPU acceleration.
 *
 * @file nntile/tests/tile/execution_daemon.cc
 * Test ExecutionDaemon v2: address handling, handshake, one session at a
 * time, stop/start lifecycle and session teardown (6.2).
 *
 * @version 2.0.0
 * */

#include <nntile/remote_execution_driver.hh>

#include "remote_test_client.hh"

#include <nntile/context.hh>

#include "context_fixture.hh"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

#include <catch2/catch_test_macros.hpp>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace nntile;
using nntile::test::TestClient;

namespace
{

std::string make_temp_dir()
{
    char pattern[] = "/tmp/nntile-daemon-XXXXXX";
    char *dir = ::mkdtemp(pattern);
    REQUIRE(dir != nullptr);
    return dir;
}

void remove_dir(std::string const &path)
{
    if(DIR *dir = ::opendir(path.c_str()))
    {
        while(dirent *entry = ::readdir(dir))
        {
            std::string const name(entry->d_name);
            if(name == "." || name == "..")
            {
                continue;
            }
            ::unlink((path + "/" + name).c_str());
        }
        ::closedir(dir);
    }
    ::rmdir(path.c_str());
}

std::string unix_path(std::string const &dir, char const *name)
{
    return dir + "/" + name;
}

int free_port()
{
    int const fd = ::socket(AF_INET, SOCK_STREAM, 0);
    REQUIRE(fd >= 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    REQUIRE(::bind(fd, reinterpret_cast<sockaddr *>(&addr),
        sizeof(addr)) == 0);
    socklen_t len = sizeof(addr);
    REQUIRE(::getsockname(fd, reinterpret_cast<sockaddr *>(&addr),
        &len) == 0);
    int const port = ntohs(addr.sin_port);
    ::close(fd);
    return port;
}

//! Connect and handshake, retrying while a previous session is still
//! being torn down. Returns the open, handshaken client.
TestClient connect_ready(std::string const &listen)
{
    for(int attempt = 0; attempt < 500; ++attempt)
    {
        try
        {
            TestClient client(listen);
            WireFrame reply = client.handshake();
            if(reply.header.value("type", std::string()) == "HandshakeOk")
            {
                return client;
            }
        }
        catch(std::exception const &)
        {
        }
        ::usleep(10000);
    }
    FAIL("the daemon did not become ready: " << listen);
    return TestClient();
}

int start_code(std::string const &listen)
{
    ExecutionDaemon daemon(listen);
    try
    {
        daemon.start();
    }
    catch(DaemonError const &err)
    {
        return err.code;
    }
    return 0;
}

WireFrame expect_error(TestClient &client, char const *code)
{
    WireFrame reply = client.read();
    REQUIRE(reply.header.value("type", std::string()) == "Error");
    REQUIRE(reply.header.value("code", std::string()) == code);
    return reply;
}

//! A Flush that fills node 0 with ``value``; used to compare a gathered
//! value across sessions and daemons (finding 6).
nlohmann::json const &fill_phase()
{
    static nlohmann::json const phase = {
        {"nodes", nlohmann::json::array({
            {{"id", 0}, {"shape", {4}}, {"dtype", "float32"},
                {"name", "a"}},
        })},
        {"ops", nlohmann::json::array({
            {{"op_name", "FILL"}, {"inputs", nlohmann::json::array()},
                {"outputs", {0}}, {"attrs", {{"val", 2.5}}}},
        })},
    };
    return phase;
}

std::vector<float> flush_fill(TestClient &client)
{
    client.send({
        {"type", "Flush"},
        {"phase_ir", fill_phase()},
        {"gather_ids", {0}},
        {"invalidate_ids", nlohmann::json::array()},
    });
    WireFrame const reply = client.read();
    REQUIRE(reply.header.value("type", std::string()) == "FlushDone");
    REQUIRE(reply.payload.size() == 4 * sizeof(float));
    std::vector<float> values(reply.payload.size() / sizeof(float));
    std::memcpy(values.data(), reply.payload.data(), reply.payload.size());
    return values;
}

nlohmann::json empty_flush()
{
    return {
        {"type", "Flush"},
        {"phase_ir", {{"nodes", nlohmann::json::array()},
            {"ops", nlohmann::json::array()}}},
        {"gather_ids", nlohmann::json::array()},
        {"invalidate_ids", nlohmann::json::array()},
    };
}

struct UnixListener
{
    int fd = -1;
    std::string path;

    UnixListener(std::string path_, bool listening):
        path(std::move(path_))
    {
        fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
        REQUIRE(fd >= 0);
        sockaddr_un addr{};
        addr.sun_family = AF_UNIX;
        std::strncpy(addr.sun_path, path.c_str(),
            sizeof(addr.sun_path) - 1);
        REQUIRE(::bind(fd, reinterpret_cast<sockaddr *>(&addr),
            sizeof(addr)) == 0);
        if(listening)
        {
            REQUIRE(::listen(fd, 16) == 0);
        }
    }

    ~UnixListener()
    {
        if(fd >= 0)
        {
            ::close(fd);
        }
    }
};

} // namespace

TEST_CASE_METHOD(nntile::test::ContextFixture,
    "ExecutionDaemon handshake succeeds with a device name",
    "[execution_daemon]")
{
    std::string const dir = make_temp_dir();
    std::string const path = unix_path(dir, "sock");
    {
        ExecutionDaemon daemon(path);
        REQUIRE_NOTHROW(daemon.start());
        REQUIRE(daemon.listen() == path);

        TestClient client(path);
        WireFrame reply = client.handshake();
        REQUIRE(reply.header.value("type", std::string()) == "HandshakeOk");
        REQUIRE(reply.header.value("protocol_version", 0) == 2);
        REQUIRE(reply.header.contains("device"));
        REQUIRE(reply.header["device"].is_string());
        REQUIRE_FALSE(reply.header["device"].get<std::string>().empty());
        REQUIRE(daemon.device_name() ==
            reply.header["device"].get<std::string>());
        client.close();
    }
    remove_dir(dir);
}

TEST_CASE("ExecutionDaemon start initialises the engine when none is up",
    "[execution_daemon]")
{
    // No ContextFixture: the daemon reads context_initialized(), creates the
    // engine itself, and a second Context is refused while the daemon owns
    // it. stop() releases the engine.
    REQUIRE_FALSE(context_initialized());
    std::string const dir = make_temp_dir();
    std::string const path = unix_path(dir, "sock");
    {
        ExecutionDaemon daemon(path);
        REQUIRE_NOTHROW(daemon.start());
        REQUIRE(context_initialized());
        REQUIRE_THROWS_AS(Context(), std::runtime_error);
        REQUIRE_NOTHROW(daemon.stop());
        REQUIRE_FALSE(context_initialized());
    }
    remove_dir(dir);
}

TEST_CASE_METHOD(nntile::test::ContextFixture,
    "ExecutionDaemon enforces one absolute handshake deadline",
    "[execution_daemon]")
{
    struct TimeoutEnv
    {
        TimeoutEnv()
        {
            ::setenv("NNHAUL_HANDSHAKE_TIMEOUT_MS", "1000", 1);
        }
        ~TimeoutEnv()
        {
            ::unsetenv("NNHAUL_HANDSHAKE_TIMEOUT_MS");
        }
    } const timeout_env;

    std::string const dir = make_temp_dir();
    std::string const path = unix_path(dir, "sock");
    {
        ExecutionDaemon daemon(path);
        REQUIRE_NOTHROW(daemon.start());
        TestClient client(path);
        // One byte of the eight-byte prefix, then silence. A per-recv
        // timeout would let the peer restart the clock; one absolute
        // deadline must close this connection at about one second.
        std::uint8_t const byte = 0;
        REQUIRE(::write(client.fd, &byte, 1) == 1);
        auto const begin = std::chrono::steady_clock::now();
        WireFrame frame;
        REQUIRE_FALSE(client.read_if_any(frame));
        auto const elapsed = std::chrono::steady_clock::now() - begin;
        REQUIRE(elapsed < std::chrono::seconds(3));
        client.close();

        // The daemon is still serving after the silent close.
        TestClient next = connect_ready(path);
        next.close();
    }
    remove_dir(dir);
}

TEST_CASE_METHOD(nntile::test::ContextFixture,
    "ExecutionDaemon replaces the default with a custom handshake handler",
    "[execution_daemon]")
{
    std::string const dir = make_temp_dir();
    std::string const path = unix_path(dir, "sock");
    {
        ExecutionDaemon daemon(path);
        // The handler demands a token and answers with one of its own. The
        // protocol version is deliberately not 2, so the public default
        // would have rejected this first frame.
        daemon.set_handshake_handler([](int fd)
        {
            WireFrame frame;
            if(!wire_read(fd, frame))
            {
                throw std::runtime_error("handshake closed");
            }
            if(frame.header.value("token", std::string()) !=
                "client-token")
            {
                throw WireError("Protocol", "missing client token");
            }
            wire_write(fd, {
                {"type", "HandshakeOk"},
                {"protocol_version", 2},
                {"device", "custom-device"},
                {"token", "server-token"},
            });
        });
        REQUIRE_NOTHROW(daemon.start());

        TestClient client(path);
        client.send({
            {"type", "Handshake"},
            {"protocol_version", 42},
            {"token", "client-token"},
        });
        WireFrame const reply = client.read();
        REQUIRE(reply.header.value("type", std::string()) == "HandshakeOk");
        REQUIRE(reply.header.value("token", std::string()) ==
            "server-token");
        REQUIRE(reply.header.value("device", std::string()) ==
            "custom-device");
        client.close();
    }
    remove_dir(dir);
}

TEST_CASE_METHOD(nntile::test::ContextFixture,
    "ExecutionDaemon installs a handshake handler only once before start",
    "[execution_daemon]")
{
    std::string const dir = make_temp_dir();
    std::string const path = unix_path(dir, "sock");
    {
        ExecutionDaemon daemon(path);
        // An empty handler must not silently fall back to the default.
        bool empty_threw = false;
        try
        {
            daemon.set_handshake_handler(HandshakeHandler{});
        }
        catch(DaemonError const &err)
        {
            empty_threw = true;
            REQUIRE(err.code == 64);
        }
        REQUIRE(empty_threw);
        // The rejected empty handler did not consume the one slot.
        REQUIRE_NOTHROW(
            daemon.set_handshake_handler([](int) {}));
        bool threw = false;
        try
        {
            daemon.set_handshake_handler([](int) {});
        }
        catch(DaemonError const &err)
        {
            threw = true;
            REQUIRE(err.code == 64);
        }
        REQUIRE(threw);

        REQUIRE_NOTHROW(daemon.start());
        threw = false;
        try
        {
            daemon.set_handshake_handler([](int) {});
        }
        catch(DaemonError const &err)
        {
            threw = true;
            REQUIRE(err.code == 64);
        }
        REQUIRE(threw);
    }
    remove_dir(dir);
}

TEST_CASE_METHOD(nntile::test::ContextFixture,
    "ExecutionDaemon refuses the first handler install after start",
    "[execution_daemon]")
{
    // A fresh daemon that never installed a handler: the first call after
    // start() must fail on the attempted check, not on the
    // "already installed" check.
    std::string const dir = make_temp_dir();
    std::string const path = unix_path(dir, "sock");
    {
        ExecutionDaemon daemon(path);
        REQUIRE_NOTHROW(daemon.start());
        bool threw = false;
        try
        {
            daemon.set_handshake_handler([](int) {});
        }
        catch(DaemonError const &err)
        {
            threw = true;
            REQUIRE(err.code == 64);
        }
        REQUIRE(threw);
    }
    remove_dir(dir);
}

TEST_CASE_METHOD(nntile::test::ContextFixture,
    "ExecutionDaemon custom-handler errors end only that session",
    "[execution_daemon]")
{
    std::string const dir = make_temp_dir();
    std::string const path = unix_path(dir, "sock");
    SECTION("a WireError becomes exactly one Protocol Error")
    {
        ExecutionDaemon daemon(path);
        daemon.set_handshake_handler([](int fd)
        {
            WireFrame frame;
            if(!wire_read(fd, frame))
            {
                throw std::runtime_error("handshake closed");
            }
            if(frame.header.value("token", std::string()) != "good")
            {
                throw WireError("Protocol", "wrong token");
            }
            wire_write(fd, {
                {"type", "HandshakeOk"},
                {"protocol_version", 2},
                {"device", "custom"},
            });
        });
        REQUIRE_NOTHROW(daemon.start());

        TestClient client(path);
        client.send({{"type", "Handshake"}, {"token", "bad"}});
        expect_error(client, "Protocol");
        // Exactly one Error, then a silent EOF: no second reply.
        WireFrame extra;
        REQUIRE_FALSE(client.read_if_any(extra));
        client.close();
    }
    SECTION("a runtime_error is a silent close")
    {
        ExecutionDaemon daemon(path);
        std::atomic<int> attempts{0};
        daemon.set_handshake_handler([&attempts](int fd)
        {
            WireFrame frame;
            if(!wire_read(fd, frame))
            {
                throw std::runtime_error("handshake closed");
            }
            if(attempts.fetch_add(1) == 0)
            {
                throw std::runtime_error("handler failed");
            }
            wire_write(fd, {
                {"type", "HandshakeOk"},
                {"protocol_version", 2},
                {"device", "custom"},
            });
        });
        REQUIRE_NOTHROW(daemon.start());

        TestClient client(path);
        client.send({{"type", "Handshake"}, {"token", "good"}});
        WireFrame frame;
        REQUIRE_FALSE(client.read_if_any(frame));
        client.close();

        // The daemon still serves the next client after the silent close.
        TestClient next = connect_ready(path);
        next.close();
    }
    remove_dir(dir);
}

TEST_CASE_METHOD(nntile::test::ContextFixture,
    "ExecutionDaemon rejects a bad first frame",
    "[execution_daemon]")
{
    std::string const dir = make_temp_dir();
    std::string const path = unix_path(dir, "sock");
    {
        ExecutionDaemon daemon(path);
        REQUIRE_NOTHROW(daemon.start());
        SECTION("wrong protocol version")
        {
            TestClient client(path);
            WireFrame reply = client.handshake(1);
            REQUIRE(reply.header.value("type", std::string()) == "Error");
            REQUIRE(reply.header.value("code", std::string()) == "Protocol");
            client.close();
        }
        SECTION("not a Handshake")
        {
            TestClient client(path);
            client.send({{"type", "Ingress"}, {"node_id", 1}});
            expect_error(client, "Protocol");
            client.close();
        }
        SECTION("Handshake with a payload")
        {
            TestClient client(path);
            client.send_raw({{"type", "Handshake"}, {"protocol_version", 2}},
                std::vector<std::uint8_t>{1, 2, 3});
            expect_error(client, "Protocol");
            client.close();
        }
        SECTION("protocol version above INT64_MAX")
        {
            // A JSON unsigned integer above INT64_MAX must be a Protocol
            // error, not an out_of_range swallowed into a silent close.
            TestClient client(path);
            client.send({
                {"type", "Handshake"},
                {"protocol_version",
                    std::numeric_limits<std::uint64_t>::max()},
            });
            expect_error(client, "Protocol");
            client.close();
        }
        // The daemon keeps serving after every rejected first frame.
        TestClient client = connect_ready(path);
        client.close();
    }
    remove_dir(dir);
}

TEST_CASE_METHOD(nntile::test::ContextFixture,
    "ExecutionDaemon serves one session and answers Busy over Unix",
    "[execution_daemon]")
{
    std::string const dir = make_temp_dir();
    std::string const path = unix_path(dir, "sock");
    {
        ExecutionDaemon daemon(path);
        REQUIRE_NOTHROW(daemon.start());
        TestClient first(path);
        REQUIRE(first.handshake().header.value("type", std::string()) ==
            "HandshakeOk");

        TestClient second(path);
        second.send({{"type", "Handshake"}, {"protocol_version", 2}});
        expect_error(second, "Busy");
        second.close();

        first.close();
        TestClient next = connect_ready(path);
        next.close();
    }
    remove_dir(dir);
}

TEST_CASE_METHOD(nntile::test::ContextFixture,
    "ExecutionDaemon serves one session and answers Busy over TCP",
    "[execution_daemon]")
{
    int const port = free_port();
    std::string const listen = "127.0.0.1:" + std::to_string(port);
    {
        ExecutionDaemon daemon(listen);
        REQUIRE_NOTHROW(daemon.start());
        TestClient first(listen);
        REQUIRE(first.handshake().header.value("type", std::string()) ==
            "HandshakeOk");

        TestClient second(listen);
        second.send({{"type", "Handshake"}, {"protocol_version", 2}});
        expect_error(second, "Busy");
        second.close();

        first.close();
        TestClient next = connect_ready(listen);
        next.close();
    }
}

TEST_CASE_METHOD(nntile::test::ContextFixture,
    "ExecutionDaemon stop is prompt with a silent session",
    "[execution_daemon]")
{
    std::string const dir = make_temp_dir();
    std::string const path = unix_path(dir, "sock");
    {
        ExecutionDaemon daemon(path);
        REQUIRE_NOTHROW(daemon.start());
        TestClient client(path);
        REQUIRE(client.handshake().header.value("type", std::string()) ==
            "HandshakeOk");

        auto const begin = std::chrono::steady_clock::now();
        daemon.stop();
        auto const elapsed = std::chrono::steady_clock::now() - begin;
        REQUIRE(std::chrono::duration_cast<std::chrono::seconds>(elapsed)
                    .count() < 3);
        client.close();
    }
    remove_dir(dir);
}

TEST_CASE_METHOD(nntile::test::ContextFixture,
    "ExecutionDaemon start and stop lifecycle",
    "[execution_daemon]")
{
    std::string const dir = make_temp_dir();
    std::string const path = unix_path(dir, "sock");
    {
        ExecutionDaemon daemon(path);
        // Stop before start is a no-op, and so is stopping twice.
        REQUIRE_NOTHROW(daemon.stop());
        REQUIRE_NOTHROW(daemon.stop());
        REQUIRE_NOTHROW(daemon.start());
        // A second start after a successful one is refused.
        try
        {
            daemon.start();
            FAIL("a second start() must throw");
        }
        catch(DaemonError const &err)
        {
            REQUIRE(err.code == 64);
        }
        REQUIRE_NOTHROW(daemon.stop());
        REQUIRE_NOTHROW(daemon.stop());
        // A start after stop is refused too.
        try
        {
            daemon.start();
            FAIL("start() after stop() must throw");
        }
        catch(DaemonError const &err)
        {
            REQUIRE(err.code == 64);
        }
    }
    remove_dir(dir);
}

TEST_CASE_METHOD(nntile::test::ContextFixture,
    "ExecutionDaemon failed start leaves no listener and refuses a retry",
    "[execution_daemon]")
{
    std::string const dir = make_temp_dir();
    std::string const path = dir + "/missing/sub/sock";
    {
        ExecutionDaemon daemon(path);
        try
        {
            daemon.start();
            FAIL("start() with a missing parent directory must throw");
        }
        catch(DaemonError const &err)
        {
            REQUIRE(err.code == 3);
        }
        // This is the pre-bind bind failure (the parent directory does not
        // exist), so the assertion is that bind created nothing. A failure
        // after bind (CUDA init) also unlinking its socket is untested; see
        // the plan's Not-tested list.
        struct stat st{};
        REQUIRE(::lstat(path.c_str(), &st) != 0);
        // A failed start consumed the one attempt: a retry is 64.
        try
        {
            daemon.start();
            FAIL("start() after a failed start must throw");
        }
        catch(DaemonError const &err)
        {
            REQUIRE(err.code == 64);
        }
        // A first handler install after a failed start is also 64: the
        // attempt, not the install, is what start() consumed.
        bool handler_threw = false;
        try
        {
            daemon.set_handshake_handler([](int) {});
        }
        catch(DaemonError const &err)
        {
            handler_threw = true;
            REQUIRE(err.code == 64);
        }
        REQUIRE(handler_threw);
    }
    remove_dir(dir);
}

TEST_CASE_METHOD(nntile::test::ContextFixture,
    "ExecutionDaemon survives a client that closes mid-frame",
    "[execution_daemon]")
{
    std::string const dir = make_temp_dir();
    std::string const path = unix_path(dir, "sock");
    {
        ExecutionDaemon daemon(path);
        REQUIRE_NOTHROW(daemon.start());
        TestClient client(path);
        REQUIRE(client.handshake().header.value("type", std::string()) ==
            "HandshakeOk");
        std::uint32_t const partial = htonl(16);
        REQUIRE(::write(client.fd, &partial, 3) == 3);
        client.close();

        TestClient next = connect_ready(path);
        next.close();
    }
    remove_dir(dir);
}

TEST_CASE_METHOD(nntile::test::ContextFixture,
    "ExecutionDaemon ends a session on an Error and serves the next",
    "[execution_daemon]")
{
    std::string const dir = make_temp_dir();
    std::string const path = unix_path(dir, "sock");
    std::vector<float> expected;
    {
        ExecutionDaemon daemon(path);
        REQUIRE_NOTHROW(daemon.start());
        {
            TestClient client(path);
            REQUIRE(client.handshake().header.value("type", std::string())
                == "HandshakeOk");
            // A real Flush gives a value to compare across sessions.
            expected = flush_fill(client);
            REQUIRE(expected == std::vector<float>(4, 2.5f));
            // A framing-valid but malformed Flush is Protocol.
            client.send({
                {"type", "Flush"},
                {"phase_ir", nlohmann::json::array()},
                {"gather_ids", nlohmann::json::array()},
                {"invalidate_ids", nlohmann::json::array()},
            });
            expect_error(client, "Protocol");
            // The daemon ends the session: the test does NOT close the
            // first client; it must observe EOF on its own.
            WireFrame eof;
            REQUIRE_FALSE(client.read_if_any(eof));
        }
        // Reconnect: a fresh session on the same daemon gathers the same
        // value.
        std::vector<float> next_values;
        {
            TestClient next = connect_ready(path);
            next_values = flush_fill(next);
        }
        REQUIRE(next_values == expected);

        // A fresh daemon (after the first is stopped, because only one
        // may live) produces the same gathered value.
        daemon.stop();
        std::string const fresh_path = unix_path(dir, "fresh");
        ExecutionDaemon fresh(fresh_path);
        REQUIRE_NOTHROW(fresh.start());
        TestClient fresh_client(fresh_path);
        REQUIRE(fresh_client.handshake().header.value("type", std::string())
            == "HandshakeOk");
        REQUIRE(flush_fill(fresh_client) == expected);
        fresh_client.close();
    }
    remove_dir(dir);
}

TEST_CASE_METHOD(nntile::test::ContextFixture,
    "ExecutionDaemon rejects bad addresses with 64",
    "[execution_daemon]")
{
    std::string const dir = make_temp_dir();
    REQUIRE(start_code("relative.sock") == 64);
    REQUIRE(start_code("/" + std::string(200, 'x')) == 64);
    REQUIRE(start_code("127.0.0.1:0") == 64);
    REQUIRE(start_code("127.0.0.1:abc") == 64);
    REQUIRE(start_code("127.0.0.1:70000") == 64);
    REQUIRE(start_code(":12345") == 64);
    REQUIRE(start_code("no-such-host.invalid:12345") == 64);
    remove_dir(dir);
}

TEST_CASE_METHOD(nntile::test::ContextFixture,
    "ExecutionDaemon reports an unusable address with 3",
    "[execution_daemon]")
{
    std::string const dir = make_temp_dir();
    SECTION("missing parent directory")
    {
        std::string const path = dir + "/missing/sub/sock";
        REQUIRE(start_code(path) == 3);
        struct stat st{};
        REQUIRE(::lstat(path.c_str(), &st) != 0);
    }
    SECTION("TCP port already in use")
    {
        int const port = free_port();
        int const holder = ::socket(AF_INET, SOCK_STREAM, 0);
        REQUIRE(holder >= 0);
        int const one = 1;
        ::setsockopt(holder, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        addr.sin_port = htons(static_cast<std::uint16_t>(port));
        REQUIRE(::bind(holder, reinterpret_cast<sockaddr *>(&addr),
            sizeof(addr)) == 0);
        REQUIRE(::listen(holder, 16) == 0);
        REQUIRE(start_code("127.0.0.1:" + std::to_string(port)) == 3);
        ::close(holder);
    }
    SECTION("existing regular file is untouched")
    {
        std::string const path = unix_path(dir, "file");
        std::string const content = "do not remove me";
        {
            std::ofstream out(path, std::ios::binary);
            out << content;
        }
        REQUIRE(start_code(path) == 3);
        std::ifstream in(path, std::ios::binary);
        std::string got((std::istreambuf_iterator<char>(in)),
            std::istreambuf_iterator<char>());
        REQUIRE(got == content);
        ::unlink(path.c_str());
    }
    remove_dir(dir);
}

TEST_CASE_METHOD(nntile::test::ContextFixture,
    "ExecutionDaemon probes before binding and refuses a live socket",
    "[execution_daemon]")
{
    std::string const dir = make_temp_dir();
    std::string const path = unix_path(dir, "live");
    {
        UnixListener live(path, true);
        REQUIRE(start_code(path) == 3);
        // The live listener is neither unlinked nor replaced.
        struct stat st{};
        REQUIRE(::lstat(path.c_str(), &st) == 0);
        REQUIRE(S_ISSOCK(st.st_mode));
        TestClient probe(path);
        probe.close();
    }
    remove_dir(dir);
}

TEST_CASE_METHOD(nntile::test::ContextFixture,
    "ExecutionDaemon replaces a stale Unix socket",
    "[execution_daemon]")
{
    std::string const dir = make_temp_dir();
    std::string const path = unix_path(dir, "stale");
    {
        UnixListener stale(path, false);
    }
    struct stat st{};
    REQUIRE(::lstat(path.c_str(), &st) == 0);
    REQUIRE(S_ISSOCK(st.st_mode));
    {
        ExecutionDaemon daemon(path);
        REQUIRE_NOTHROW(daemon.start());
        TestClient client(path);
        REQUIRE(client.handshake().header.value("type", std::string()) ==
            "HandshakeOk");
        client.close();
    }
    remove_dir(dir);
}

TEST_CASE_METHOD(nntile::test::ContextFixture,
    "ExecutionDaemon survives a rejected frame written to a closed peer",
    "[execution_daemon]")
{
    // Regression: without MSG_NOSIGNAL the daemon's Error write to a peer
    // that closed without reading raises SIGPIPE, killing the daemon.
    std::string const dir = make_temp_dir();
    std::string const path = unix_path(dir, "sock");
    {
        ExecutionDaemon daemon(path);
        REQUIRE_NOTHROW(daemon.start());
        {
            TestClient client(path);
            REQUIRE(client.handshake().header.value("type", std::string())
                == "HandshakeOk");
            // Framing-valid, but the daemon answers Protocol.
            client.send({
                {"type", "Flush"},
                {"phase_ir", nlohmann::json::array()},
                {"gather_ids", nlohmann::json::array()},
                {"invalidate_ids", nlohmann::json::array()},
            });
            // Force an RST on close so the daemon's write fails hard.
            linger reset{1, 0};
            ::setsockopt(client.fd, SOL_SOCKET, SO_LINGER, &reset,
                sizeof(reset));
            client.close();
        }
        // The same daemon must still handshake.
        TestClient next = connect_ready(path);
        next.close();
    }
    remove_dir(dir);
}

TEST_CASE_METHOD(nntile::test::ContextFixture,
    "ExecutionDaemon rejects an oversized Ingress prefix",
    "[execution_daemon]")
{
    std::string const dir = make_temp_dir();
    std::string const path = unix_path(dir, "sock");
    {
        ExecutionDaemon daemon(path);
        REQUIRE_NOTHROW(daemon.start());
        TestClient client(path);
        REQUIRE(client.handshake().header.value("type", std::string()) ==
            "HandshakeOk");
        // Declare a payload above 2 GiB and send no bytes: the cap check
        // fires before the payload is read.
        std::uint32_t const prefix[2] = {
            htonl(2), htonl(kWireMaxPayload + 1)};
        REQUIRE(::send(client.fd, prefix, sizeof(prefix), MSG_NOSIGNAL) ==
            static_cast<ssize_t>(sizeof(prefix)));
        expect_error(client, "Limit");
        WireFrame eof;
        REQUIRE_FALSE(client.read_if_any(eof));
        client.close();

        TestClient next = connect_ready(path);
        next.close();
    }
    remove_dir(dir);
}

TEST_CASE_METHOD(nntile::test::ContextFixture,
    "ExecutionDaemon refuses a second live daemon in the same process",
    "[execution_daemon]")
{
    std::string const dir = make_temp_dir();
    std::string const first_path = unix_path(dir, "first");
    std::string const second_path = unix_path(dir, "second");
    ExecutionDaemon first(first_path);
    REQUIRE_NOTHROW(first.start());
    ExecutionDaemon second(second_path);
    try
    {
        second.start();
        FAIL("a second live daemon must be refused");
    }
    catch(DaemonError const &err)
    {
        REQUIRE(err.code == 64);
    }
    // Stopping the first releases the process-wide slot.
    first.stop();
    REQUIRE_NOTHROW(second.start());
    second.stop();
    remove_dir(dir);
}

TEST_CASE_METHOD(nntile::test::ContextFixture,
    "ExecutionDaemon start/stop stress with concurrent connects",
    "[execution_daemon]")
{
    std::string const dir = make_temp_dir();
    std::string const path = unix_path(dir, "sock");
    constexpr int kIterations = 20;
    std::atomic<bool> finished{false};
    std::atomic<bool> failed{false};
    std::thread connector([&path, &finished]()
    {
        while(!finished.load())
        {
            try
            {
                TestClient client(path);
                client.close();
            }
            catch(std::exception const &)
            {
            }
        }
    });
    std::thread lifecycle([&path, &finished, &failed]()
    {
        for(int i = 0; i < kIterations; ++i)
        {
            try
            {
                ExecutionDaemon daemon(path);
                daemon.start();
                daemon.stop();
            }
            catch(...)
            {
                failed.store(true);
            }
        }
        finished.store(true);
    });
    lifecycle.join();
    connector.join();
    REQUIRE_FALSE(failed.load());
    remove_dir(dir);
}

TEST_CASE_METHOD(nntile::test::ContextFixture,
    "ExecutionDaemon stop is safe under concurrent connect and handshake",
    "[execution_daemon]")
{
    std::string const dir = make_temp_dir();
    std::string const path = unix_path(dir, "sock");
    constexpr int kIterations = 20;
    for(int i = 0; i < kIterations; ++i)
    {
        ExecutionDaemon daemon(path);
        REQUIRE_NOTHROW(daemon.start());
        std::atomic<bool> finished{false};
        std::thread connector([&path, &finished]()
        {
            int round = 0;
            while(!finished.load() && round < 100)
            {
                try
                {
                    TestClient client(path);
                    if(round % 2 == 0)
                    {
                        client.handshake();
                    }
                    client.close();
                }
                catch(std::exception const &)
                {
                }
                ++round;
            }
        });
        std::thread stopper([&daemon]() { daemon.stop(); });
        stopper.join();
        finished.store(true);
        connector.join();
        // After stop() returns, no listener is left to serve a session.
        bool connected = false;
        try
        {
            TestClient client(path);
            connected = true;
        }
        catch(std::exception const &)
        {
        }
        REQUIRE_FALSE(connected);
    }
    remove_dir(dir);
}

TEST_CASE_METHOD(nntile::test::ContextFixture,
    "ExecutionDaemon session survives more than 10 s of silence",
    "[execution_daemon]")
{
    // F7.2: the handshake receive timeout must be cleared, so an idle
    // session is not mistaken for a silent handshake peer.
    std::string const dir = make_temp_dir();
    std::string const path = unix_path(dir, "sock");
    {
        ExecutionDaemon daemon(path);
        REQUIRE_NOTHROW(daemon.start());
        TestClient client(path);
        REQUIRE(client.handshake().header.value("type", std::string()) ==
            "HandshakeOk");
        std::this_thread::sleep_for(std::chrono::seconds(11));
        client.send(empty_flush());
        WireFrame const reply = client.read();
        REQUIRE(reply.header.value("type", std::string()) == "FlushDone");
        REQUIRE(reply.payload.empty());
        client.close();
    }
    remove_dir(dir);
}
