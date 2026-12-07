/*! @copyright (c) 2026-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *
 * NNHaul is a task-based dynamic execution engine over N memory nodes:
 * a virtual planner builds one plan per batch from a drained snapshot,
 * and a literal executor issues exactly the planned operations on the
 * lanes of the node inventory.
 *
 * @file tests/test_worker_plugin.cc
 * A kind loaded from a library through NNHAUL_WORKERS — the null kind
 * built as a test module — and used for a real init: the description
 * names it, the runtime's device nodes are of that kind, and a task
 * bound to it runs there. A task with no worker hint resolves to the
 * default node of the first kind its codelet supports — cuda, then cpu,
 * then the further kinds — and set_default_worker moves a further
 * kind's default. The same library is loaded once per process, whatever
 * the knob lists and however its path is spelled; a second library of
 * a registered kind's name is refused, naming the knob and the file;
 * and a library the knob names that fails a check fails the init
 * before any runtime exists.
 *
 * Against a STATIC engine (NNHAUL_STATIC_HOST: NNHaul built on its own)
 * the module cannot be loaded at all: it uses the engine's own classes,
 * so it carries a second copy of the engine, and the loader's identity
 * check refuses it. The suite then asserts that refusal — the one
 * check of the loader no module can show in a shared build.
 *
 * @version 2.0.0
 * */

// SPDX-License-Identifier: MIT

#include "check.hh"
#include "knobs.hh"

#include <nnhaul/test_hooks.hh>
#include <nnhaul/worker.hh>

#include <utility>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <string>

#ifdef NNHAUL_STATIC_HOST

int main()
{
    // The refusal below is the loader's own; a library the environment
    // names would be loaded first, at the init further down. The mode is
    // set next: the shell's knob would override it.
    forget_runtime_knobs();
    nnhaul::set_simulation_mode(false);
    bool threw = false;
    std::string what;
    try
    {
        (void) nnhaul::load_worker(NNHAUL_NULL_WORKER);
    }
    catch (nnhaul::Error const &err)
    {
        threw = true;
        what = err.what();
    }
    CHECK(threw);
    CHECK(what.find("NNHAUL_WORKERS") != std::string::npos);
    CHECK(what.find(NNHAUL_NULL_WORKER) != std::string::npos);
    CHECK(what.find("contains its own static nnhaul engine")
        != std::string::npos);
    CHECK(what.find("link the shared libnnhaul instead")
        != std::string::npos);
    std::printf("worker_plugin: refused (%s)\n", what.c_str());
    // Nothing was registered: the description that names the kind is
    // refused as before, and leaves no runtime behind.
    threw = false;
    try
    {
        nnhaul::init(nnhaul::Workers{
            {nnhaul::WorkerSpec{"null", 1, 0, ""}}, 0});
    }
    catch (nnhaul::Error const &err)
    {
        threw = true;
        what = err.what();
    }
    CHECK(threw);
    // (A build without the CUDA kind has no kind registered at all
    // then, and says so in its own words.)
    CHECK(what.find("nnhaul::init") != std::string::npos
        && what.find("registered") != std::string::npos);
    threw = false;
    try
    {
        (void) nnhaul::host_worker();
    }
    catch (nnhaul::Error const &)
    {
        threw = true;
    }
    CHECK(threw);
    if (g_checks_failed != 0)
    {
        std::fprintf(stderr, "worker_plugin: %d check(s) failed\n",
            g_checks_failed);
        return 1;
    }
    std::printf("worker_plugin: all checks passed (a static engine)\n");
    return 0;
}

#else // a shared engine

namespace
{

// The body bound to the null kind: one byte pattern over the tile's
// chunks of plain memory. It records the kind it ran as and a bit per
// node it ran on (bodies run on their nodes' threads: one mutex).
std::mutex g_seen_mu;
std::string g_kind_in_body;
unsigned g_nodes_seen = 0;

void null_fill(void **buffers, void *cl_args) noexcept
{
    auto const pattern =
        static_cast<unsigned char>(*static_cast<int *>(cl_args));
    auto *buf = static_cast<nnhaul::Buffer *>(buffers[0]);
    for (std::size_t i = 0; i < buf->chunk_count(); ++i)
    {
        std::memset(buf->get_chunk_ptr<void>(i), pattern, buf->chunk_bytes(i));
    }
    std::lock_guard<std::mutex> const lock(g_seen_mu);
    g_kind_in_body = nnhaul::current_kind_name();
    g_nodes_seen |= 1u << nnhaul::device_index();
}

// The host lane's body: the same pattern, recording nothing (a body
// on the host has no device to record).
void host_fill(void **buffers, void *cl_args) noexcept
{
    auto const pattern =
        static_cast<unsigned char>(*static_cast<int *>(cl_args));
    auto *buf = static_cast<nnhaul::Buffer *>(buffers[0]);
    for (std::size_t i = 0; i < buf->chunk_count(); ++i)
    {
        std::memset(buf->get_chunk_ptr<void>(i), pattern, buf->chunk_bytes(i));
    }
}

//! The node the one Done task of codelet `name` ran on.
nnhaul::WorkerId node_of(char const *name)
{
    nnhaul::WorkerId node = nnhaul::worker_unspecified;
    std::size_t seen = 0;
    for (auto const &view : nnhaul::tasks())
    {
        if (view.phase != nnhaul::TaskPhase::Done || view.codelet != name)
        {
            continue;
        }
        node = view.worker;
        seen += 1;
    }
    CHECK(seen == 1);
    return node;
}

//! set_default_worker(kind, id) must refuse with `expected` in the error.
void default_refused(char const *kind, nnhaul::WorkerId id, char const *expected)
{
    bool threw = false;
    std::string what;
    try
    {
        nnhaul::set_default_worker(kind, id);
    }
    catch (nnhaul::Error const &err)
    {
        threw = true;
        what = err.what();
    }
    CHECK(threw);
    CHECK(what.find(expected) != std::string::npos);
}

//! Sets the knob, or unsets it for an empty list.
void workers_env(char const *list)
{
    if (::setenv("NNHAUL_WORKERS", list, 1) != 0)
    {
        CHECK(false && "setenv(NNHAUL_WORKERS) failed");
    }
}

} // namespace

int main()
{
    // Every library loaded here is this test's own choice, and the mode
    // is set next: the shell's knobs would override both.
    forget_runtime_knobs();
    workers_env(NNHAUL_NULL_WORKER);
    nnhaul::set_simulation_mode(false);
    const std::string path(NNHAUL_NULL_WORKER);

    // ---- the library loads once, and hands out one kind ----
    nnhaul::WorkerBackend &kind = nnhaul::load_worker(path.c_str());
    CHECK(std::string(kind.name()) == "null");
    CHECK(kind.test_only());
    CHECK(&nnhaul::load_worker(path.c_str()) == &kind);

    // ---- one library, however its path is spelled ---- a symlink to
    //      the file and a path with a "/./" in it are the one library:
    //      the one kind, neither a second create nor a duplicate's
    //      refusal. A second file of the same kind is that refusal, and
    //      it names the knob and the file.
    {
        std::size_t const slash = path.find_last_of('/');
        std::string const dir = path.substr(0, slash + 1);
        std::string const link = dir + "link_to_null_worker.so";
        std::filesystem::remove(link);
        std::filesystem::create_symlink(path, link);
        std::string const dotted = dir + "./" + path.substr(slash + 1);
        CHECK(&nnhaul::load_worker(link.c_str()) == &kind);
        CHECK(&nnhaul::load_worker(dotted.c_str()) == &kind);
        std::filesystem::remove(link);

        std::string const copy = dir + "copy_of_null_worker.so";
        std::filesystem::remove(copy);
        std::filesystem::copy_file(path, copy);
        bool refused = false;
        std::string why;
        try
        {
            (void) nnhaul::load_worker(copy.c_str());
        }
        catch (nnhaul::Error const &err)
        {
            refused = true;
            why = err.what();
        }
        CHECK(refused);
        CHECK(why.find("NNHAUL_WORKERS: '" + copy + "': ")
            != std::string::npos);
        CHECK(why.find("a kind 'null' is already registered")
            != std::string::npos);
        std::filesystem::remove(copy);
    }

    // ---- a real runtime over the loaded kind ----
    {
        nnhaul::Workers workers;
        workers.devices.push_back(nnhaul::WorkerSpec{"null", 2, 0, "a declared name"});
        WorkersRuntimeGuard guard(workers);
        CHECK(!nnhaul::is_simulated());
        CHECK(std::string(nnhaul::kind_of(0)) == "null");
        CHECK(std::string(nnhaul::kind_of(1)) == "null");
        CHECK(std::string(nnhaul::kind_of(2)) == "cpu");
        // The kind probes no names: the declared one is reported, then
        // the kind's own.
        CHECK(std::string(nnhaul::node_name(0)) == "a declared name");
        CHECK(std::string(nnhaul::node_name(1)) == "a declared name");
        CHECK(std::string(nnhaul::node_name(2)) == "host");
        CHECK(nnhaul::is_compute_node(0));
        CHECK(nnhaul::is_compute_node(1));
        CHECK(!nnhaul::is_compute_node(2));
        CHECK(!nnhaul::is_compute_node(nnhaul::worker_unspecified));
        CHECK(nnhaul::host_worker() == 2);
        CHECK(nnhaul::stats().memory_nodes == 3);

        // A task bound to the kind, on each node: the body runs there,
        // and an acquire returns the bytes it wrote.
        nnhaul::Codelet fill("plugin-fill", nullptr, nullptr, nullptr);
        fill.set_body("null", null_fill);
        CHECK(fill.supports_kind("null"));
        CHECK(fill.has_body("null"));
        int const pattern = 0x5a;
        nnhaul::Handle a(4096);
        nnhaul::Handle b(4096);
        {
            std::lock_guard<std::mutex> const lock(g_seen_mu);
            g_kind_in_body.clear();
            g_nodes_seen = 0;
        }
        nnhaul::insert(fill, {{&a, nnhaul::Access::Write}}, &pattern,
            sizeof(pattern), 0);
        nnhaul::insert(fill, {{&b, nnhaul::Access::Write}}, &pattern,
            sizeof(pattern), 1);
        nnhaul::wait();
        {
            auto av = a.acquire(nnhaul::Access::Read);
            auto bv = b.acquire(nnhaul::Access::Read);
            auto const *ab = static_cast<unsigned char const *>(av.get());
            auto const *bb = static_cast<unsigned char const *>(bv.get());
            CHECK(ab[0] == 0x5a && ab[4095] == 0x5a);
            CHECK(bb[0] == 0x5a && bb[4095] == 0x5a);
        }
        {
            std::lock_guard<std::mutex> const lock(g_seen_mu);
            CHECK(g_kind_in_body == "null");
            CHECK(g_nodes_seen == 3u); // one body ran on each node
        }

        // The task views: the nodes' kind, and its class.
        std::size_t null_seen = 0;
        for (auto const &view : nnhaul::tasks())
        {
            if (view.phase != nnhaul::TaskPhase::Done)
            {
                continue;
            }
            CHECK(view.kind == nnhaul::Kind::Other);
            CHECK(view.kind_name == "null");
            CHECK(view.worker == 0 || view.worker == 1);
            null_seen += 1;
        }
        CHECK(null_seen == 2);

        // ---- the default node of a kind ---- a task with no worker
        //      hint resolves to the first kind its codelet supports
        //      that has a node here: cuda, then cpu, then the further
        //      kinds. The null kind's default is its lowest node, until
        //      the setter names another one; a codelet with a CPU body
        //      resolves to the host, whatever else it supports.
        nnhaul::Codelet lowest("plugin-default-lowest", nullptr, nullptr,
            nullptr);
        lowest.set_body("null", null_fill);
        nnhaul::Codelet on_host("plugin-default-on-host", host_fill, nullptr,
            nullptr);
        on_host.set_body("null", null_fill);
        nnhaul::Codelet moved("plugin-default-moved", nullptr, nullptr,
            nullptr);
        moved.set_body("null", null_fill);
        nnhaul::Handle c(4096);
        nnhaul::Handle d(4096);
        nnhaul::Handle e(4096);
        nnhaul::insert(lowest, {{&c, nnhaul::Access::Write}}, &pattern,
            sizeof(pattern));
        nnhaul::insert(on_host, {{&d, nnhaul::Access::Write}}, &pattern,
            sizeof(pattern));
        nnhaul::set_default_worker("null", 1);
        nnhaul::insert(moved, {{&e, nnhaul::Access::Write}}, &pattern,
            sizeof(pattern));
        nnhaul::wait();
        CHECK(node_of("plugin-default-lowest") == 0);
        CHECK(node_of("plugin-default-on-host") == 2);
        CHECK(node_of("plugin-default-moved") == 1);
        // The bytes followed the tasks: each node's body wrote its own.
        {
            auto cv = c.acquire(nnhaul::Access::Read);
            auto ev = e.acquire(nnhaul::Access::Read);
            auto const *cb = static_cast<unsigned char const *>(cv.get());
            auto const *eb = static_cast<unsigned char const *>(ev.get());
            CHECK(cb[0] == 0x5a && cb[4095] == 0x5a);
            CHECK(eb[0] == 0x5a && eb[4095] == 0x5a);
        }

        // ---- the setter's refusals ---- a node of another kind (the
        //      host is no null node), an id that names no node, a kind
        //      the runtime has no node of, and no kind at all.
        default_refused("null", 2, "must name a node of that kind");
        default_refused("null", 3, "must name a node of that kind");
        default_refused("null", -1, "must name a node of that kind");
        default_refused("cuda", 0, "the runtime has no node of that kind");
        default_refused("", 0, "a kind is named by a non-empty string");
        default_refused(nullptr, 0, "a kind is named by a non-empty string");
        // The kept setter names a CUDA default: no node here is one.
        {
            bool refused = false;
            std::string text;
            try
            {
                nnhaul::set_default_cuda_worker(0);
            }
            catch (nnhaul::Error const &err)
            {
                refused = true;
                text = err.what();
            }
            CHECK(refused);
            CHECK(text.find("is of kind \"null\", not \"cuda\"")
                != std::string::npos);
        }
        // Nothing moved: the default is where the setter left it.
        nnhaul::Codelet still("plugin-default-still", nullptr, nullptr,
            nullptr);
        still.set_body("null", null_fill);
        nnhaul::Handle f(4096);
        nnhaul::insert(still, {{&f, nnhaul::Access::Write}}, &pattern,
            sizeof(pattern));
        nnhaul::wait();
        CHECK(node_of("plugin-default-still") == 1);
    }

    // The setter is loud before any init.
    {
        bool refused = false;
        std::string text;
        try
        {
            nnhaul::set_default_worker("null", 0);
        }
        catch (nnhaul::Error const &err)
        {
            refused = true;
            text = err.what();
        }
        CHECK(refused);
        CHECK(text.find("before nnhaul::init") != std::string::npos);
    }

    // ---- the knob lists paths: one load each, and the kind is there
    //      for the next runtime ----
    workers_env((path + ":" + path).c_str());
    {
        nnhaul::Workers workers;
        workers.devices.push_back(nnhaul::WorkerSpec{"null", 1, 0, ""});
        WorkersRuntimeGuard guard(workers);
        CHECK(std::string(nnhaul::kind_of(0)) == "null");
        // No declared name: the kind's own.
        CHECK(std::string(nnhaul::node_name(0)) == "null");
    }

    // ---- a library that fails a check fails the init, loudly, before
    //      any runtime exists ----
    workers_env(NNHAUL_NO_SUCH_WORKER);
    nnhaul::set_simulation_mode(false);
    bool threw = false;
    std::string what;
    try
    {
        nnhaul::init(nnhaul::Workers{
            {nnhaul::WorkerSpec{"null", 1, 0, ""}}, 0});
    }
    catch (nnhaul::Error const &e)
    {
        threw = true;
        what = e.what();
    }
    CHECK(threw);
    CHECK(what.find("NNHAUL_WORKERS") != std::string::npos);
    CHECK(what.find("cannot load") != std::string::npos);
    threw = false;
    try
    {
        (void) nnhaul::host_worker();
    }
    catch (nnhaul::Error const &)
    {
        threw = true;
    }
    CHECK(threw); // no runtime was left behind

    // An empty knob loads nothing.
    CHECK(::unsetenv("NNHAUL_WORKERS") == 0);
    threw = false;
    try
    {
        nnhaul::init(nnhaul::Workers{
            {nnhaul::WorkerSpec{"toy-absent", 1, 0, ""}}, 0});
    }
    catch (nnhaul::Error const &e)
    {
        threw = true;
        what = e.what();
    }
    CHECK(threw);
    CHECK(what.find("no worker kind 'toy-absent' is registered")
        != std::string::npos);

    return g_checks_failed == 0 ? 0 : 1;
}

#endif // a shared engine
