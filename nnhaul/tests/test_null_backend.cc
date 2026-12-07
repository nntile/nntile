/*! @copyright (c) 2026-present Skolkovo Institute of Science and
 *                              Technology (Skoltech), Russia. All rights reserved.
 *
 * NNHaul is a task-based dynamic execution engine over N memory nodes:
 * a virtual planner builds one plan per batch from a drained snapshot,
 * and a literal executor issues exactly the planned operations on the
 * lanes of the node inventory.
 *
 * @file tests/test_null_backend.cc
 * Execute mode without hardware: a kind registered in the process —
 * the null kind, a host worker lane per device node, linked directly —
 * starts a runtime through the engine's own init, and a task bound to
 * it writes bytes an acquire returns. A batch mixing the null node and
 * the host lane rides both channel directions and the host-mint twin.
 * A codelet that declares the kind without a body plans in a simulated
 * runtime and is refused in an executing one, by name, node and kind:
 * support and a body are two facts. In a build with the CUDA kind the
 * same binary adds the runtime of two kinds: one CUDA node and one
 * null node, joined by no channel, so a tile passes from the CUDA node
 * to the null one through the host, and so does a host task's result.
 * The other direction needs a CUDA lane to wait a null kind's event —
 * a tile coming from the null node, or a host block a null channel is
 * still reading — which it cannot: that is a loud refusal, never a
 * wrong order.
 *
 * @version 2.0.0
 * */

// SPDX-License-Identifier: MIT

#include "check.hh"
#include "knobs.hh"
#include "null_backend.hh"

#include <nnhaul/simulate.hh>
#include <nnhaul/test_hooks.hh>
#include <nnhaul/worker.hh>

#include <cstring>
#include <string>

#ifdef NNHAUL_CUDA_BACKEND
#include <nnhaul/cuda.hh>

#include <cuda_runtime.h>
#endif

namespace
{

// The null fill body: one byte pattern over the tile's chunks of plain
// memory.
void null_fill(void **buffers, void *cl_args) noexcept
{
    auto const pattern =
        static_cast<unsigned char>(*static_cast<int *>(cl_args));
    auto *buf = static_cast<nnhaul::Buffer *>(buffers[0]);
    for (std::size_t i = 0; i < buf->chunk_count(); ++i)
    {
        std::memset(buf->get_chunk_ptr<void>(i), pattern, buf->chunk_bytes(i));
    }
}

// The scale body, on a null node and on the host alike: b = a + 1 over
// one single-chunk tile.
void scale_by_one(void **buffers, void *cl_args) noexcept
{
    (void) cl_args;
    auto *a = static_cast<nnhaul::Buffer *>(buffers[0]);
    auto *b = static_cast<nnhaul::Buffer *>(buffers[1]);
    int const *av = a->get_ptr<int>();
    int *bv = b->get_ptr<int>();
    std::size_t const n = b->nbytes() / sizeof(int);
    for (std::size_t i = 0; i < n; ++i)
    {
        bv[i] = av[i] + 1;
    }
}

#ifdef NNHAUL_CUDA_BACKEND
// The CUDA fill body (the engine smoke test's).
void cuda_fill(void **buffers, void *cl_args) noexcept
{
    auto const pattern =
        static_cast<unsigned char>(*static_cast<int *>(cl_args));
    auto *buf = static_cast<nnhaul::Buffer *>(buffers[0]);
    for (std::size_t i = 0; i < buf->chunk_count(); ++i)
    {
        cudaMemsetAsync(buf->get_chunk_ptr<void>(i),
            pattern,
            buf->chunk_bytes(i),
            nnhaul::cuda_stream());
    }
}
#endif

} // namespace

int main()
{
    // The null kind is linked in and registered here; a library the
    // environment names would bring a second kind of that name first.
    // The mode is each case's own below, the devices are the
    // descriptions' own, and the runtimes start with the default pools:
    // the shell's knobs would override them.
    forget_runtime_knobs();
    nnhaul::register_worker(nnhaul::nnhaul_test_null_worker());

    // ---- one null node: the facts the runtime reports ----
    {
        nnhaul::Workers workers;
        workers.devices.push_back(nnhaul::WorkerSpec{"null", 1, 0, ""});
        WorkersRuntimeGuard guard(workers);
        CHECK(!nnhaul::is_simulated());
        CHECK(std::string(nnhaul::kind_of(0)) == "null");
        CHECK(std::string(nnhaul::kind_of(1)) == "cpu");
        CHECK(std::string(nnhaul::node_name(0)) == "null");
        CHECK(std::string(nnhaul::node_name(1)) == "host");
        CHECK(nnhaul::is_compute_node(0));
        CHECK(!nnhaul::is_compute_node(1));
        CHECK(!nnhaul::is_compute_node(2));
        CHECK(nnhaul::host_worker() == 1);
        nnhaul::Stats st = nnhaul::stats();
        CHECK(st.memory_nodes == 2);
        CHECK(st.node.size() == 2);
        CHECK(st.node[0].kind == "null");
        CHECK(!st.node[0].host);
        CHECK(st.node[1].kind == "cpu");
        CHECK(st.node[1].host);

        // ---- the batch: a null write, a host compute, a null compute ----
        nnhaul::Codelet fill("null-fill", nullptr, nullptr, nullptr);
        CHECK(!fill.supports_kind("null"));
        fill.set_body("null", null_fill);
        CHECK(fill.supports_kind("null"));
        CHECK(fill.has_body("null"));
        CHECK(!fill.supports_kind("cuda"));
        CHECK(!fill.has_body("cuda"));
        nnhaul::Codelet host_scale("null-host-scale", scale_by_one, nullptr,
            nullptr);
        nnhaul::Codelet null_scale("null-node-scale", nullptr, nullptr,
            nullptr);
        null_scale.set_body("null", scale_by_one);
        CHECK(host_scale.supports_kind("cpu"));
        CHECK(!host_scale.supports_kind("null"));

        std::size_t const tile_bytes = 1024;
        nnhaul::Handle a(tile_bytes);
        nnhaul::Handle b(tile_bytes);
        nnhaul::Handle c(tile_bytes);
        int const pattern = 0x3c;
        nnhaul::insert(fill,
            {{&a, nnhaul::Access::Write}},
            &pattern,
            sizeof(pattern),
            0);
        nnhaul::insert(host_scale,
            {{&a, nnhaul::Access::Read}, {&b, nnhaul::Access::Write}},
            nullptr,
            0,
            nnhaul::host_worker());
        nnhaul::insert(null_scale,
            {{&b, nnhaul::Access::Read}, {&c, nnhaul::Access::Write}},
            nullptr,
            0,
            0);
        (void) nnhaul::signal_graph_end();
        nnhaul::wait();

        // Byte results: the pattern on the null node, + 1 through the
        // host body, + 1 again on the null node.
        {
            auto av = a.acquire(nnhaul::Access::Read);
            auto cv = c.acquire(nnhaul::Access::Read);
            CHECK(*av.get_ptr<int>() == 0x3c3c3c3c);
            CHECK(*cv.get_ptr<int>() == 0x3c3c3c3e);
        }

        // The plan was issued whole, and both device tasks launched.
        nnhaul::ManagerStats m = nnhaul::manager_stats();
        CHECK(m.plan_ops_planned == m.plan_ops_issued);
        CHECK(m.plan_reconcile_ok);
        CHECK(m.tile_ops == 3);
        CHECK(m.copy_ops >= 2); // a: null->host, b: host->null
        CHECK(nnhaul::kernel_launches() == 2);
        CHECK(!nnhaul::copy_log().empty());
        for (auto const &rec : nnhaul::copy_log())
        {
            CHECK(rec.src_node != rec.dst_node);
            CHECK(rec.src_node <= 1 && rec.dst_node <= 1);
        }

        // The task views: each node's kind and class.
        std::size_t null_done = 0;
        std::size_t host_done = 0;
        for (auto const &view : nnhaul::tasks())
        {
            if (view.phase != nnhaul::TaskPhase::Done)
            {
                continue;
            }
            if (view.kind == nnhaul::Kind::Cpu)
            {
                CHECK(view.kind_name == "cpu");
                CHECK(view.worker == 1);
                host_done += 1;
            }
            else
            {
                CHECK(view.kind == nnhaul::Kind::Other);
                CHECK(view.kind_name == "null");
                CHECK(view.worker == 0);
                null_done += 1;
            }
        }
        CHECK(null_done == 2);
        CHECK(host_done == 1);

        // ---- a multi-chunk tile: the arena grows, the acquire run is
        //      contiguous ----
        std::size_t const nbytes = 6 * (std::size_t{1} << 20);
        nnhaul::Handle multi(nbytes);
        nnhaul::insert(fill,
            {{&multi, nnhaul::Access::Write}},
            &pattern,
            sizeof(pattern),
            0);
        nnhaul::wait();
        CHECK(nnhaul::kernel_launches() == 3);
        {
            auto mem = multi.acquire(nnhaul::Access::Read);
            auto const *bytes =
                static_cast<unsigned char const *>(mem.get());
            std::size_t const cls = nnhaul::chunk_class_bytes();
            CHECK(bytes[0] == 0x3c);
            CHECK(bytes[cls - 1] == 0x3c);
            CHECK(bytes[cls] == 0x3c);
            CHECK(bytes[nbytes - 1] == 0x3c);
        }
        st = nnhaul::stats();
        CHECK(st.node[0].pool_blocks >= nbytes / nnhaul::chunk_class_bytes());
        multi.invalidate();
        CHECK(!nnhaul::handle_swept(multi));
        nnhaul::wait();
        CHECK(nnhaul::handle_swept(multi));

        // ---- a body bound late for a kind the runtime registered the
        //      codelet on is refused ---- Every lane keeps the body bound
        //      at the registration. fill ran on the null node and
        //      host_scale on the host: for those two kinds set_body() is
        //      loud, for any other kind it is free.
        {
            bool refused = false;
            std::string what;
            try
            {
                fill.set_body("null", scale_by_one);
            }
            catch (nnhaul::Error const &err)
            {
                refused = true;
                what = err.what();
            }
            CHECK(refused);
            CHECK(what.find("codelet \"null-fill\" is registered on a node "
                            "of that kind") != std::string::npos);
            CHECK(what.find("nnhaul::shutdown()") != std::string::npos);
            CHECK(fill.has_body("null")); // nothing changed
            refused = false;
            try
            {
                host_scale.set_body("cpu", nullptr);
            }
            catch (nnhaul::Error const &err)
            {
                refused = true;
                what = err.what();
            }
            CHECK(refused);
            CHECK(what.find("codelet \"null-host-scale\" is registered")
                != std::string::npos);
            CHECK(host_scale.has_body("cpu"));
            // "cpu" for fill: the runtime registered it on the null
            // node only.
            fill.set_body("cpu", scale_by_one);
            CHECK(fill.has_body("cpu"));
            fill.set_body("cpu", nullptr);
            CHECK(!fill.has_body("cpu"));
            CHECK(fill.supports_kind("cpu")); // the declaration stays
        }
    }

    // ---- the notes are the runtime's ---- Once the runtime has ended,
    //      the same codelet binds again; a simulated runtime runs no
    //      body, so it freezes nothing.
    {
        nnhaul::set_simulation_mode(false);
        nnhaul::Codelet late("late-bind", nullptr, nullptr, nullptr);
        late.set_body("null", null_fill);
        int const pattern = 0x5a;
        {
            nnhaul::Workers workers;
            workers.devices.push_back(nnhaul::WorkerSpec{"null", 1, 0, ""});
            WorkersRuntimeGuard guard(workers);
            nnhaul::Handle h(1024);
            nnhaul::insert(late, {{&h, nnhaul::Access::Write}}, &pattern,
                sizeof(pattern), 0);
            nnhaul::wait();
            bool refused = false;
            try
            {
                late.set_body("null", scale_by_one);
            }
            catch (nnhaul::Error const &)
            {
                refused = true;
            }
            CHECK(refused);
        }
        late.set_body("null", scale_by_one); // the runtime ended
        nnhaul::set_simulation_mode(true);
        {
            nnhaul::Workers workers;
            workers.devices.push_back(nnhaul::WorkerSpec{"null", 1, 0, ""});
            WorkersRuntimeGuard guard(workers);
            CHECK(nnhaul::is_simulated());
            nnhaul::Handle g(1024);
            nnhaul::insert(late, {{&g, nnhaul::Access::Write}}, &pattern,
                sizeof(pattern), 0);
            nnhaul::wait();
            late.set_body("null", null_fill);
            CHECK(late.has_body("null"));
        }
        nnhaul::set_simulation_mode(false);
    }

    // ---- unbinding keeps the declaration the binding implied ----
    //      support and a body are two facts, for the two built-in
    //      kinds as for any other.
    {
        nnhaul::Codelet bound("unbind", nullptr, scale_by_one, nullptr);
        CHECK(bound.has_body("cuda"));
        CHECK(bound.supports_kind("cuda"));
        CHECK(bound.has_cuda());
        bound.set_body("cuda", nullptr);
        CHECK(!bound.has_body("cuda"));
        CHECK(!bound.has_cuda());
        CHECK(bound.supports_kind("cuda"));
        CHECK(!bound.supports_kind("cpu"));
        bound.set_body("cpu", scale_by_one);
        CHECK(bound.has_body("cpu") && bound.has_cpu());
        CHECK(!bound.has_body("cuda"));
    }

    // ---- a kind declared without a body: it plans, and it does not
    //      run ---- A simulated runtime checks the kinds a codelet
    //      DECLARES; an executing one needs the body. (A build without
    //      a kind's bodies declares the kind for exactly this: it
    //      plans what a build with them plans.)
    {
        nnhaul::set_simulation_mode(true);
        nnhaul::Workers workers;
        workers.devices.push_back(nnhaul::WorkerSpec{"null", 1, 0, ""});
        WorkersRuntimeGuard guard(workers); // init() honours the switch
        nnhaul::Codelet ghost("null-ghost", nullptr, nullptr, nullptr);
        ghost.declare_kind("null");
        CHECK(ghost.supports_kind("null"));
        CHECK(!ghost.has_body("null"));
        CHECK(!ghost.supports_kind("cpu"));
        nnhaul::Handle g(1024);
        nnhaul::insert(ghost, {{&g, nnhaul::Access::Write}}, nullptr, 0);
        nnhaul::wait();
        CHECK(nnhaul::is_simulated());
        CHECK(nnhaul::simulation_result().has_plans);
        std::size_t planned = 0;
        for (auto const &view : nnhaul::tasks())
        {
            if (view.phase != nnhaul::TaskPhase::Done)
            {
                continue;
            }
            CHECK(view.worker == 0); // declared: the default is the kind's node
            CHECK(view.kind == nnhaul::Kind::Other);
            CHECK(view.kind_name == "null");
            planned += 1;
        }
        CHECK(planned == 1);
    }
    nnhaul::set_simulation_mode(false);
    for (int c = 0; c < 2; ++c)
    {
        nnhaul::Workers workers;
        workers.devices.push_back(nnhaul::WorkerSpec{"null", 1, 0, ""});
        WorkersRuntimeGuard guard(workers);
        CHECK(!nnhaul::is_simulated());
        // c == 0: the kind declared, no body. c == 1: no kind at all.
        nnhaul::Codelet ghost("null-ghost", nullptr, nullptr, nullptr);
        if (c == 0)
        {
            ghost.declare_kind("null");
        }
        nnhaul::Handle g(1024);
        nnhaul::insert(ghost, {{&g, nnhaul::Access::Write}}, nullptr, 0,
            0); // the submit itself stays silent
        bool faulted = false;
        std::string what;
        try
        {
            nnhaul::wait();
        }
        catch (nnhaul::Error const &err)
        {
            faulted = true;
            what = err.what();
        }
        CHECK(faulted);
        CHECK(what.find("task-not-runnable") != std::string::npos);
        CHECK(what.find("codelet \"null-ghost\" on node 0 (kind \"null\")")
            != std::string::npos);
        CHECK(what.find(c == 0 ? " has no body for that kind (bind one "
                                "with Codelet::set_body)"
                              : " does not support that kind")
            != std::string::npos);
        CHECK(nnhaul::kernel_launches() == 0); // nothing was issued
    }

    // ---- a kind declared or bound after the task's symbol was first
    //      seen does not reach that symbol ---- A symbol takes its
    //      runnable-node set when it is first seen; a kind the codelet
    //      gains afterwards is for new symbols only. The old symbol's
    //      fault on that kind's node says so: in an executing runtime
    //      (a body bound late) and in a simulated one (a kind declared
    //      late).
    for (int mode = 0; mode < 2; ++mode)
    {
        nnhaul::set_simulation_mode(mode == 1);
        nnhaul::Workers workers;
        workers.devices.push_back(nnhaul::WorkerSpec{"null", 1, 0, ""});
        WorkersRuntimeGuard guard(workers);
        CHECK(nnhaul::is_simulated() == (mode == 1));
        // A CPU body alone: the symbol is first seen on the host.
        nnhaul::Codelet late("late-kind", null_fill, nullptr, nullptr);
        int const pattern = 0x33;
        nnhaul::Handle h(1024);
        nnhaul::insert(late, {{&h, nnhaul::Access::Write}}, &pattern,
            sizeof(pattern), nnhaul::host_worker());
        nnhaul::wait();
        if (mode == 0)
        {
            auto hv = h.acquire(nnhaul::Access::Read);
            CHECK(static_cast<unsigned char const *>(hv.get())[1023]
                == 0x33);
            // The null body, bound now: free, since the codelet is
            // registered on the host only.
            late.set_body("null", null_fill);
            CHECK(late.has_body("null"));
        }
        else
        {
            late.declare_kind("null");
            CHECK(late.supports_kind("null"));
        }
        // The same symbol — the same arguments and shapes — on the null
        // node.
        nnhaul::Handle g(1024);
        nnhaul::insert(late, {{&g, nnhaul::Access::Write}}, &pattern,
            sizeof(pattern), 0);
        bool faulted = false;
        std::string what;
        try
        {
            nnhaul::wait();
        }
        catch (nnhaul::Error const &err)
        {
            faulted = true;
            what = err.what();
        }
        CHECK(faulted);
        CHECK(what.find("task-not-runnable") != std::string::npos);
        CHECK(what.find("codelet \"late-kind\" on node 0 (kind \"null\")")
            != std::string::npos);
        CHECK(what.find("the codelet is runnable on that kind now")
            != std::string::npos);
        CHECK(what.find("before the first insert() of a task of the "
                        "codelet") != std::string::npos);
    }
    nnhaul::set_simulation_mode(false);

#ifdef NNHAUL_CUDA_BACKEND
    // ---- one CUDA node and one null node: no channel joins them, and
    //      a tile still passes from one to the other, through the host ----
    {
        nnhaul::Workers workers;
        workers.devices.push_back(nnhaul::WorkerSpec{"cuda", 1, 0, ""});
        workers.devices.push_back(nnhaul::WorkerSpec{"null", 1, 0, ""});
        WorkersRuntimeGuard guard(workers);
        CHECK(std::string(nnhaul::kind_of(0)) == "cuda");
        CHECK(std::string(nnhaul::kind_of(1)) == "null");
        CHECK(std::string(nnhaul::kind_of(2)) == "cpu");
        cudaDeviceProp prop{};
        CHECK(cudaGetDeviceProperties(&prop, 0) == cudaSuccess);
        CHECK(std::string(nnhaul::node_name(0)) == prop.name);
        CHECK(std::string(nnhaul::node_name(1)) == "null");
        CHECK(std::string(nnhaul::node_name(2)) == "host");
        CHECK(nnhaul::is_compute_node(0));
        CHECK(nnhaul::is_compute_node(1));
        CHECK(!nnhaul::is_compute_node(2));
        nnhaul::Stats st = nnhaul::stats();
        CHECK(st.node.size() == 3);
        CHECK(st.node[0].kind == "cuda");
        CHECK(st.node[1].kind == "null");
        CHECK(st.node[2].kind == "cpu");

        // ---- the CUDA default names a CUDA node ---- device node 1
        //      is no CUDA node, though it is a device: the kept setter
        //      refuses it, and so does the general one.
        {
            bool refused = false;
            std::string what;
            try
            {
                nnhaul::set_default_cuda_worker(1);
            }
            catch (nnhaul::Error const &err)
            {
                refused = true;
                what = err.what();
            }
            CHECK(refused);
            CHECK(what.find("node 1 is of kind \"null\", not \"cuda\"")
                != std::string::npos);
            refused = false;
            try
            {
                nnhaul::set_default_worker("cuda", 1);
            }
            catch (nnhaul::Error const &err)
            {
                refused = true;
                what = err.what();
            }
            CHECK(refused);
            CHECK(what.find("must name a node of that kind")
                != std::string::npos);
            refused = false;
            try
            {
                nnhaul::set_default_worker("null", 0);
            }
            catch (nnhaul::Error const &err)
            {
                refused = true;
                what = err.what();
            }
            CHECK(refused);
            CHECK(what.find("must name a node of that kind")
                != std::string::npos);
            // The legal ones stay legal: each kind's own node.
            nnhaul::set_default_worker("null", 1);
            nnhaul::set_default_cuda_worker(0);
        }

        nnhaul::Codelet cfill("mixed-cuda-fill", nullptr, cuda_fill, nullptr);
        nnhaul::Codelet nfill("mixed-null-fill", nullptr, nullptr, nullptr);
        nfill.set_body("null", null_fill);
        nnhaul::Codelet nscale("mixed-null-scale", nullptr, nullptr, nullptr);
        nscale.set_body("null", scale_by_one);
        std::size_t const tile_bytes = 1024;
        nnhaul::Handle p(tile_bytes);
        nnhaul::Handle q(tile_bytes);
        nnhaul::Handle r(tile_bytes);
        int const pattern = 0x27;
        // Batch 1: p is written on the CUDA node and q on the null one.
        nnhaul::insert(cfill, {{&p, nnhaul::Access::Write}}, &pattern,
            sizeof(pattern), 0);
        nnhaul::insert(nfill, {{&q, nnhaul::Access::Write}}, &pattern,
            sizeof(pattern), 1);
        (void) nnhaul::signal_graph_end();
        nnhaul::wait();
        {
            auto pv = p.acquire(nnhaul::Access::Read);
            auto qv = q.acquire(nnhaul::Access::Read);
            CHECK(*pv.get_ptr<int>() == 0x27272727);
            CHECK(*qv.get_ptr<int>() == 0x27272727);
        }
        // Batch 2: a null task reads the CUDA node's tile. No channel
        // joins the two kinds, so the tile goes CUDA -> host -> null.
        // (Its own batch: a staging hop takes a free host chunk, and a
        // copy of another tile in the same plan may hold the only one.)
        nnhaul::insert(nscale,
            {{&p, nnhaul::Access::Read}, {&r, nnhaul::Access::Write}},
            nullptr, 0, 1);
        nnhaul::wait();
        {
            auto rv = r.acquire(nnhaul::Access::Read);
            CHECK(*rv.get_ptr<int>() == 0x27272728);
        }
        nnhaul::ManagerStats m = nnhaul::manager_stats();
        CHECK(m.plan_ops_planned == m.plan_ops_issued);
        CHECK(m.plan_reconcile_ok);
        CHECK(nnhaul::kernel_launches() == 3);
        // Nothing went straight between the two kinds: every copy has
        // the host at one end, and p did travel CUDA -> host -> null.
        // (The planned/issued witness covers every plan of the runtime.)
        bool cuda_to_host = false;
        bool host_to_null = false;
        for (auto const &rec : nnhaul::copy_log())
        {
            CHECK(!(rec.src_node == 0 && rec.dst_node == 1));
            CHECK(!(rec.src_node == 1 && rec.dst_node == 0));
            cuda_to_host = cuda_to_host
                || (rec.src_node == 0 && rec.dst_node == 2);
            host_to_null = host_to_null
                || (rec.src_node == 2 && rec.dst_node == 1);
        }
        CHECK(cuda_to_host);
        CHECK(host_to_null);
        std::size_t cuda_done = 0;
        std::size_t null_done = 0;
        for (auto const &view : nnhaul::tasks())
        {
            if (view.phase != nnhaul::TaskPhase::Done)
            {
                continue;
            }
            if (view.kind == nnhaul::Kind::Cuda)
            {
                CHECK(view.kind_name == "cuda");
                CHECK(view.worker == 0);
                cuda_done += 1;
            }
            else
            {
                CHECK(view.kind == nnhaul::Kind::Other);
                CHECK(view.kind_name == "null");
                CHECK(view.worker == 1);
                null_done += 1;
            }
        }
        CHECK(cuda_done == 1);
        CHECK(null_done == 2);

        // ---- the other direction is refused, loudly ---- A CUDA task
        // reading the tile written on the null node needs the copy
        // host -> CUDA to wait the null kind's copy in: a CUDA lane
        // waits CUDA events only. The issue is refused; nothing runs in
        // a wrong order.
        CHECK(nnhaul::manager_stats().plan_reconcile_ok);
        nnhaul::Handle s(tile_bytes);
        bool faulted = false;
        std::string what;
        try
        {
            nnhaul::insert(cfill, {{&q, nnhaul::Access::Read},
                          {&s, nnhaul::Access::Write}},
                &pattern, sizeof(pattern), 0);
            nnhaul::wait();
        }
        catch (nnhaul::Error const &err)
        {
            faulted = true;
            what = err.what();
        }
        CHECK(faulted);
        CHECK(what.find("another kind's pool") != std::string::npos);
        CHECK(what.find("refused") != std::string::npos);
    }

    // ---- the host lane's product reaches the null node, and a HOST
    //      BLOCK is the second hazard ---- A host task's tile goes to a
    //      null task in one plan: the copy host -> null waits the host
    //      task's mint, a twin of the CUDA kind's pool, through that
    //      pool's join. Then the host pool's blocks are every kind's to
    //      use: the null channel's copy of the acquired tile takes the
    //      block p's host copy held, and the next host task brings p
    //      back from the CUDA node into that block — a CUDA channel's
    //      copy that must wait the null channel's read. The same loud
    //      refusal as above. (The block the planner picks is its LRU's;
    //      with these four tiles it is p's old one.)
    {
        nnhaul::Workers workers;
        workers.devices.push_back(nnhaul::WorkerSpec{"cuda", 1, 0, ""});
        workers.devices.push_back(nnhaul::WorkerSpec{"null", 1, 0, ""});
        WorkersRuntimeGuard guard(workers);
        nnhaul::Codelet cfill("block-cuda-fill", nullptr, cuda_fill, nullptr);
        nnhaul::Codelet hscale("block-host-scale", scale_by_one, nullptr,
            nullptr);
        nnhaul::Codelet nscale("block-null-scale", nullptr, nullptr, nullptr);
        nscale.set_body("null", scale_by_one);
        std::size_t const tile_bytes = 1024;
        nnhaul::Handle p(tile_bytes);
        nnhaul::Handle q(tile_bytes);
        nnhaul::Handle r(tile_bytes);
        int const pattern = 0x27;
        nnhaul::insert(cfill, {{&p, nnhaul::Access::Write}}, &pattern,
            sizeof(pattern), 0);
        (void) nnhaul::signal_graph_end();
        nnhaul::wait();
        {
            auto pv = p.acquire(nnhaul::Access::Read);
            CHECK(*pv.get_ptr<int>() == 0x27272727);
        }
        // One plan: the host task, then the null task reading its tile.
        nnhaul::insert(hscale,
            {{&p, nnhaul::Access::Read}, {&q, nnhaul::Access::Write}},
            nullptr, 0, nnhaul::host_worker());
        nnhaul::insert(nscale,
            {{&q, nnhaul::Access::Read}, {&r, nnhaul::Access::Write}},
            nullptr, 0, 1);
        (void) nnhaul::signal_graph_end();
        nnhaul::wait();
        {
            auto rv = r.acquire(nnhaul::Access::Read);
            // +1 on the host, +1 on the null node.
            CHECK(*rv.get_ptr<int>() == 0x27272729);
        }
        CHECK(nnhaul::manager_stats().plan_reconcile_ok);
        bool p_to_host = false;
        bool host_to_null = false;
        for (auto const &rec : nnhaul::copy_log())
        {
            p_to_host = p_to_host || (rec.src_node == 0 && rec.dst_node == 2);
            host_to_null = host_to_null
                || (rec.src_node == 2 && rec.dst_node == 1);
        }
        CHECK(p_to_host);
        CHECK(host_to_null);
        // The host task once more: p returns to the host, into the
        //      block the null channel's copy took.
        bool faulted = false;
        std::string what;
        try
        {
            nnhaul::insert(hscale,
                {{&p, nnhaul::Access::Read}, {&q, nnhaul::Access::Write}},
                nullptr, 0, nnhaul::host_worker());
            nnhaul::wait();
        }
        catch (nnhaul::Error const &err)
        {
            faulted = true;
            what = err.what();
        }
        CHECK(faulted);
        CHECK(what.find("another kind's pool") != std::string::npos);
    }
#endif

    return g_checks_failed == 0 ? 0 : 1;
}
