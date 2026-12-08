/*! @copyright (c) 2026-present Skolkovo Institute of Science and
 *                              Technology (Skoltech), Russia. All rights reserved.
 *
 * @file tests/test_simulate.cc
 * Simulate-only mode and the public PlanSimulator: one kind or several,
 * none of them linked; and the planner set_planner names, which the next
 * runtime takes. Simulation cases make no CUDA device call; the few that
 * need a device (two that collect its samples, one that plans a batch
 * through the planner set in process) skip without one.
 *
 * @version 2.0.0
 * */

// SPDX-License-Identifier: MIT

#include "check.hh"
#include "knobs.hh"

#include "nnhaul/plan_simulator.hh"
#include "nnhaul/planner.hh"
#include "nnhaul/profile.hh"
#include "nnhaul/simulate.hh"
#include "nnhaul/test_hooks.hh"
// The CUDA runtime is needed by the three device-gated cases only; they
// exist when the CUDA device kind is built.
#ifdef NNHAUL_CUDA_BACKEND
#include <cuda_runtime.h>
#endif

#include <cstdint>
#include <cmath>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <string>
#include <thread>
#include <unistd.h>

namespace
{

void noop_body(void **, void *) noexcept
{
}

// Profiling is always on; every test that does not name its own profile
// still must stay away from $HOME/.nnhaul. The PID keeps concurrent test
// processes from sharing the scratch file.
std::string const &test_profile_path()
{
    static std::string const path =
        "/tmp/nnhaul-test-simulate-" + std::to_string(::getpid()) + ".profile";
    return path;
}

// Named scratch files are per-process too, so concurrent test binaries
// cannot remove or reload each other's profiles.
char const *scratch_path(char const *leaf)
{
    static std::map<std::string, std::string> paths;
    auto it = paths.find(leaf);
    if (it == paths.end())
    {
        it = paths.emplace(leaf,
            "/tmp/nnhaul-" + std::to_string(::getpid()) + "-" + leaf).first;
    }
    return it->second.c_str();
}

void reset_profile_path()
{
    // Start each case from a missing file, so a previous case's saved
    // samples cannot leak into an env-loaded profile.
    std::remove(test_profile_path().c_str());
    setenv("NNHAUL_PROFILE_PATH", test_profile_path().c_str(), 1);
}


void test_missing_model_is_zero_mean_infinite_rmse()
{
    nnhaul::init_simulated(1, {}, 0, 0);
    {
        nnhaul::Handle h(1024);
        nnhaul::Codelet w("miss-w", &noop_body, nullptr, nullptr);
        nnhaul::insert(w, {{&h, nnhaul::Access::Write}}, nullptr, 0);
        nnhaul::signal_graph_end();
        nnhaul::SimulationResult const res = nnhaul::simulation_result();
        CHECK(res.run_makespan == 0.0);
        CHECK(std::isinf(res.run_makespan_rmse));
        CHECK(!res.trace.empty());
        CHECK(std::isinf(res.trace[0].rmse));
    }
    nnhaul::shutdown();
}

void test_device_acquire_prices_copy()
{
    nnhaul::init_simulated(1, {}, 0, 0);
    {
        nnhaul::Handle h(1024);
        nnhaul::Codelet w("dev-w", nullptr, &noop_body, nullptr);
        nnhaul::set_duration(w, nnhaul::cuda_worker, 10);
        nnhaul::set_channel_rate(nnhaul::cuda_worker,
            nnhaul::host_worker(), 102.4); // 1024 B in 10 us
        nnhaul::insert(w, {{&h, nnhaul::Access::Write}}, nullptr, 0, 0);
        nnhaul::signal_graph_end();
        nnhaul::SimulationResult const before = nnhaul::simulation_result();
        CHECK(before.trace.size() == 1);
        CHECK(before.run_makespan == 10);
        {
            nnhaul::Acquired const a = h.acquire(nnhaul::Access::Read);
            nnhaul::SimulationResult const after = nnhaul::simulation_result();
            CHECK(after.trace.size() == 2);
            CHECK(after.trace[1].kind == nnhaul::SimOpKind::Copy);
            CHECK(after.run_makespan == 20);
            CHECK(after.run_makespan_rmse == 0.0);
        }
    }
    nnhaul::shutdown();
}

void test_plan_simulator_rejects_invalid()
{
    namespace sim = nnhaul::simulate;
    sim::Inventory inv;
    inv.device_count = 1;
    sim::PlanSimulator p(inv);
    p.grow(0, 1);
    // A COPY of an unregistered tile with no LINK: the checker must
    // reject it rather than price it.
    p.copy(99, 0, nnhaul::ChunkLoc{0, 0}, nnhaul::ChunkLoc{1, 0});
    bool threw = false;
    try
    {
        (void)p.run();
    }
    catch (nnhaul::Error const &)
    {
        threw = true;
    }
    CHECK(threw);

    // A device pair with no channel is copy-no-channel at check time.
    sim::Inventory none;
    none.device_count = 2;
    none.peer.assign(4, 0);
    sim::PlanSimulator q(none);
    q.add_tile(1, 128);
    q.grow(0, 1);
    q.grow(1, 1);
    q.link(1, 0, 0, 0);
    q.link(1, 0, 1, 0);
    q.copy(1, 0, nnhaul::ChunkLoc{0, 0}, nnhaul::ChunkLoc{1, 0});
    threw = false;
    try
    {
        (void)q.run();
    }
    catch (nnhaul::Error const &)
    {
        threw = true;
    }
    CHECK(threw);
}




void test_write_acquire_outdates_device()
{
    nnhaul::init_simulated(1, {}, 0, 0);
    {
        nnhaul::Handle h(1024);
        nnhaul::Codelet dev("pub-dev", nullptr, &noop_body, nullptr);
        nnhaul::insert(dev, {{&h, nnhaul::Access::Write}}, nullptr, 0, 0);
        nnhaul::signal_graph_end();
        {
            nnhaul::Acquired a = h.acquire(nnhaul::Access::Write);
            static_cast<unsigned char *>(a.get())[0] = 1;
        }
        std::size_t const before = nnhaul::simulation_result().trace.size();
        nnhaul::insert(dev, {{&h, nnhaul::Access::Read}}, nullptr, 0, 0);
        nnhaul::signal_graph_end();
        nnhaul::SimulationResult const r = nnhaul::simulation_result();
        bool saw_h2d = false;
        for (std::size_t i = before; i < r.trace.size(); ++i)
        {
            saw_h2d = saw_h2d || r.trace[i].kind == nnhaul::SimOpKind::Copy;
        }
        CHECK(saw_h2d); // the outdated device replica must be refetched
    }
    nnhaul::shutdown();
}

void test_bind_via_acquire_then_read()
{
    nnhaul::init_simulated(1, {}, 0, 0);
    {
        nnhaul::Handle h(1024);
        {
            nnhaul::Acquired a = h.acquire(nnhaul::Access::Write);
            static_cast<unsigned char *>(a.get())[0] = 7;
        }
        nnhaul::Codelet r("bind-r", &noop_body, nullptr, nullptr);
        nnhaul::insert(r, {{&h, nnhaul::Access::Read}}, nullptr, 0);
        nnhaul::signal_graph_end();
        // The publish plan and the read plan are both simulated.
        CHECK(nnhaul::simulation_result().trace.size() == 2);
    }
    nnhaul::shutdown();
}

void test_stale_host_and_repeated_reads()
{
    nnhaul::init_simulated(1, {}, 0, 0);
    {
        nnhaul::Handle h(1024);
        nnhaul::Codelet host_w("stale-host", &noop_body, nullptr, nullptr);
        nnhaul::Codelet dev_w("stale-dev", nullptr, &noop_body, nullptr);
        nnhaul::insert(host_w, {{&h, nnhaul::Access::Write}}, nullptr, 0);
        nnhaul::signal_graph_end();
        nnhaul::insert(dev_w, {{&h, nnhaul::Access::Write}}, nullptr, 0, 0);
        nnhaul::signal_graph_end();
        {
            nnhaul::Acquired const a = h.acquire(nnhaul::Access::Read);
            nnhaul::SimulationResult const r = nnhaul::simulation_result();
            CHECK(r.trace.size() == 3); // tile, tile, D2H refresh
        }
        std::size_t const plans_after_refresh =
            nnhaul::simulation_result().plans.size();
        {
            nnhaul::Acquired const a = h.acquire(nnhaul::Access::Read);
            CHECK(nnhaul::simulation_result().plans.size() ==
                plans_after_refresh); // no second refresh
        }
        // The next plan must accept the unique host binding.
        nnhaul::insert(host_w, {{&h, nnhaul::Access::Read}}, nullptr, 0);
        nnhaul::signal_graph_end();
    }
    nnhaul::shutdown();
}

void test_readwrite_refreshes()
{
    nnhaul::init_simulated(1, {}, 0, 0);
    {
        nnhaul::Handle h(1024);
        nnhaul::Codelet host_w("rw-host", &noop_body, nullptr, nullptr);
        nnhaul::Codelet dev_w("rw-dev", nullptr, &noop_body, nullptr);
        nnhaul::insert(host_w, {{&h, nnhaul::Access::Write}}, nullptr, 0);
        nnhaul::signal_graph_end();
        nnhaul::insert(dev_w, {{&h, nnhaul::Access::Write}}, nullptr, 0, 0);
        nnhaul::signal_graph_end();
        std::size_t const before = nnhaul::simulation_result().trace.size();
        {
            nnhaul::Acquired const a = h.acquire(nnhaul::Access::ReadWrite);
            CHECK(nnhaul::simulation_result().trace.size() == before + 1);
        }
    }
    nnhaul::shutdown();
}

void test_pending_acquire_flushes()
{
    nnhaul::init_simulated(1, {}, 0, 0);
    {
        nnhaul::Handle h(1024);
        nnhaul::Codelet dev_w("pending-dev", nullptr, &noop_body, nullptr);
        nnhaul::insert(dev_w, {{&h, nnhaul::Access::Write}}, nullptr, 0, 0);
        // No signal_graph_end: acquire must close the pending batch.
        {
            nnhaul::Acquired const a = h.acquire(nnhaul::Access::Read);
            nnhaul::SimulationResult const r = nnhaul::simulation_result();
            CHECK(r.trace.size() == 2); // user tile + D2H
            CHECK(r.trace[1].kind == nnhaul::SimOpKind::Copy);
        }
    }
    nnhaul::shutdown();
}

void test_shutdown_with_live_handles()
{
    nnhaul::init_simulated(1, {}, 0, 0);
    nnhaul::Handle *live = new nnhaul::Handle(1024);
    {
        nnhaul::Codelet w("live-w", &noop_body, nullptr, nullptr);
        nnhaul::insert(w, {{live, nnhaul::Access::Write}}, nullptr, 0);
        nnhaul::signal_graph_end();
    }
    nnhaul::shutdown();
    delete live; // destructor after shutdown: registry only
    CHECK(!nnhaul::is_simulated());
}






void test_plan_simulator_entry_and_checked_exit()
{
    namespace sim = nnhaul::simulate;
    sim::Inventory inv;
    inv.device_count = 1;
    sim::PlanSimulator p(inv);
    p.add_tile(1, 1024);
    p.grow(0, 1);
    // A read with no LINK needs an actual entry binding.
    nnhaul::Operand const op{1, 0, nnhaul::Access::Read, 0, 0};
    p.tile_op(7, 0, {op});
    nnhaul::Profile::global().clear();
    nnhaul::Profile::global().set_task("task=7@node=0", 10);
    bool threw = false;
    try
    {
        (void)p.run();
    }
    catch (nnhaul::Error const &)
    {
        threw = true;
    }
    CHECK(threw); // missing entry is rejected

    p.set_entry({nnhaul::EntryBinding{0, 0, 1, 0, true}});
    std::vector<nnhaul::EntryBinding> bogus{
        nnhaul::EntryBinding{1, 0, 1, 0, true}};
    p.set_exit(bogus);
    nnhaul::SimulationResult const r = p.run();
    CHECK(r.has_plans);
    CHECK(p.predicted_exit() == bogus);      // prediction untouched
    CHECK(p.checked_exit() != bogus);        // checker's real fold
    CHECK(!p.checked_exit().empty());
}



void test_write_acquire_eviction_prices_no_d2h()
{
    std::size_t const cls = nnhaul::chunk_class_bytes();
    nnhaul::init_simulated(1, {}, cls, 0);
    {
        nnhaul::Handle c(1024);
        {
            nnhaul::Acquired w = c.acquire(nnhaul::Access::Write);
        }
        nnhaul::Handle b(1024);
        nnhaul::Codelet dev("wa-dev", nullptr, &noop_body, nullptr);
        nnhaul::insert(dev, {{&b, nnhaul::Access::Write}}, nullptr, 0, 0);
        nnhaul::signal_graph_end();
        std::size_t const before = nnhaul::simulation_result().trace.size();
        {
            // Host pool full; a Write acquire evicts/rescues c but must
            // never read b's device bytes back to the host.
            nnhaul::Acquired w = b.acquire(nnhaul::Access::Write);
        }
        std::size_t copies = 0;
        for (std::size_t i = before; i < nnhaul::simulation_result().trace.size();
             ++i)
        {
            if (nnhaul::simulation_result().trace[i].kind ==
                nnhaul::SimOpKind::Copy)
            {
                ++copies;
            }
        }
        CHECK(copies == 1); // the rescue only
    }
    nnhaul::shutdown();
}

void test_release_after_simulated_fault()
{
    nnhaul::init_simulated(1, {}, 0, 0);
    nnhaul::Handle h(1024);
    nnhaul::Codelet w("fault-w", &noop_body, nullptr, nullptr);
    nnhaul::set_duration(w, nnhaul::host_worker(),
        std::numeric_limits<double>::max());
    {
        nnhaul::Acquired a = h.acquire(nnhaul::Access::Write);
        nnhaul::insert(w, {{&h, nnhaul::Access::Write}}, nullptr, 0);
        nnhaul::insert(w, {{&h, nnhaul::Access::Read}}, nullptr, 0);
        bool threw = false;
        try
        {
            nnhaul::signal_graph_end();
        }
        catch (nnhaul::Error const &)
        {
            threw = true;
        }
        CHECK(threw);
        // Leaving the Acquired must not terminate: publish is skipped on
        // the latched fault.
    }
    nnhaul::shutdown();
}

void test_shutdown_flushes_unsignaled_pending()
{
    std::uint64_t const before = nnhaul::simulated_plans_total();
    nnhaul::init_simulated(1, {}, 0, 0);
    nnhaul::Handle h(1024);
    nnhaul::Codelet w("flush-w", &noop_body, nullptr, nullptr);
    nnhaul::insert(w, {{&h, nnhaul::Access::Write}}, nullptr, 0);
    // No signal_graph_end: shutdown must simulate the pending batch.
    nnhaul::shutdown();
    CHECK(nnhaul::simulated_plans_total() > before);
}

void test_pinned_host_binding_not_evicted()
{
    std::size_t const cls = nnhaul::chunk_class_bytes();
    nnhaul::init_simulated(1, {}, 2 * cls, 0);
    {
        nnhaul::Handle a(2 * cls);
        nnhaul::Acquired pin = a.acquire(nnhaul::Access::Write);
        nnhaul::Handle b(2 * cls);
        bool threw = false;
        try
        {
            nnhaul::Acquired w = b.acquire(nnhaul::Access::Write);
        }
        catch (nnhaul::Error const &)
        {
            threw = true;
        }
        CHECK(threw); // the pinned run is never evicted
    }
    nnhaul::shutdown();
}

void test_multi_rescue_distinct_slots()
{
    std::size_t const cls = nnhaul::chunk_class_bytes();
    nnhaul::init_simulated(1, {}, 2 * cls, 0);
    {
        nnhaul::Handle a(2 * cls);
        {
            nnhaul::Acquired w = a.acquire(nnhaul::Access::Write);
        }
        nnhaul::Handle b(2 * cls);
        {
            nnhaul::Acquired w = b.acquire(nnhaul::Access::Write);
        }
        nnhaul::Codelet dev("multi-rescue", nullptr, &noop_body, nullptr);
        nnhaul::insert(dev, {{&a, nnhaul::Access::Read}}, nullptr, 0, 0);
        nnhaul::signal_graph_end(); // distinct rescue slots, no duplicate
        CHECK(nnhaul::simulation_result().has_plans);
    }
    nnhaul::shutdown();
}

void test_host_cap_eviction_rescues()
{
    std::size_t const cap = 2 * nnhaul::chunk_class_bytes();
    nnhaul::init_simulated(1, {}, cap, 0);
    {
        nnhaul::Handle a(1024);
        nnhaul::Codelet dev("ev-dev", nullptr, &noop_body, nullptr);
        nnhaul::insert(dev, {{&a, nnhaul::Access::Write}}, nullptr, 0, 0);
        nnhaul::signal_graph_end();
        {
            nnhaul::Acquired w = a.acquire(nnhaul::Access::Write);
            static_cast<unsigned char *>(w.get())[0] = 1;
        }
        nnhaul::Handle b(2 * nnhaul::chunk_class_bytes());
        std::size_t const before = nnhaul::simulation_result().trace.size();
        {
            nnhaul::Acquired w = b.acquire(nnhaul::Access::Write);
        }
        nnhaul::SimulationResult const mid = nnhaul::simulation_result();
        bool rescue = false;
        for (std::size_t i = before; i < mid.trace.size(); ++i)
        {
            rescue = rescue || mid.trace[i].kind == nnhaul::SimOpKind::Copy;
        }
        CHECK(rescue); // the last actual replica was rescued
        nnhaul::insert(dev, {{&a, nnhaul::Access::Read}}, nullptr, 0, 0);
        nnhaul::signal_graph_end(); // must not throw: a still has data
    }
    nnhaul::shutdown();
}

void test_whole_run_host_tasks()
{
    nnhaul::init_simulated(1, {}, 0, 0);
    CHECK(nnhaul::is_simulated());
    {
        nnhaul::Handle h(1024);
        h.set_name("sim-a");
        nnhaul::Codelet w("w", &noop_body, nullptr, nullptr);
        nnhaul::Codelet r("r", &noop_body, nullptr, nullptr);
        nnhaul::set_duration(w, nnhaul::host_worker(), 100);
        nnhaul::set_duration(r, nnhaul::host_worker(), 100);
        nnhaul::insert(w, {{&h, nnhaul::Access::Write}}, nullptr, 0);
        nnhaul::insert(r, {{&h, nnhaul::Access::Read}}, nullptr, 0);
        nnhaul::GraphEnd const end = nnhaul::signal_graph_end();
        CHECK(!end.run_pending);
        CHECK(end.issued_seq == 1);
        nnhaul::SimulationResult const res = nnhaul::simulation_result();
        CHECK(res.has_plans);
        CHECK(res.plans.size() == 1);
        CHECK(res.trace.size() == 2);
        CHECK(res.run_makespan == 200);
        CHECK(res.plans[0].local_makespan == 200);
        CHECK(res.trace[0].start == 0);
        CHECK(res.trace[0].end == 100);
        CHECK(res.trace[1].start == 100);
        CHECK(res.trace[1].end == 200);
        CHECK(!res.swimlanes_full.empty());
        CHECK(!res.lanes_full.empty());
        CHECK(std::isfinite(res.run_makespan_rmse));
        CHECK(res.last_batch == 1);
        CHECK(res.last_plan_seq == 0);
        CHECK(res.lanes_touched.size() < res.lanes_full.size());

        // The second batch must start on the same host lane clock.
        nnhaul::Handle h2(1024);
        nnhaul::insert(r, {{&h2, nnhaul::Access::Write}}, nullptr, 0);
        nnhaul::signal_graph_end();
        nnhaul::SimulationResult const res2 = nnhaul::simulation_result();
        CHECK(res2.plans.size() == 2);
        CHECK(res2.run_makespan == 300);
        CHECK(res2.trace.back().plan_seq == 1);
        CHECK(res2.trace.back().start == 200);

        nnhaul::Stats const st = nnhaul::stats();
        CHECK(st.simulated);
        CHECK(st.memory_nodes == 2);
        nnhaul::ManagerStats const m = nnhaul::manager_stats();
        CHECK(m.simulated);
        CHECK(m.plan_ops_issued == 0);
        CHECK(m.plan_ops_simulated == m.plan_ops_planned);
        CHECK(!m.plan_reconcile_ok);
        CHECK(m.simulate_makespan == 300);

        // A virtual acquire hands out a zero-filled placeholder.
        {
            nnhaul::Acquired a = h.acquire(nnhaul::Access::Read);
            CHECK(a.get() != nullptr);
            CHECK(static_cast<unsigned char const *>(a.get())[0] == 0);
        }
    }
    nnhaul::shutdown();
    CHECK(!nnhaul::is_simulated());
    CHECK(!nnhaul::simulation_result().has_plans);
}

void test_env_init_simulation()
{
    char const *old = std::getenv("NNHAUL_SIMULATE");
    std::string const saved = old == nullptr ? "" : old;
    bool const had = old != nullptr;
    setenv("NNHAUL_SIMULATE", "1", 1);
    nnhaul::init(0, 1, 0, 0);
    CHECK(nnhaul::is_simulated());
    {
        nnhaul::Handle h(1024);
        nnhaul::Codelet w("env-w", &noop_body, nullptr, nullptr);
        nnhaul::set_duration(w, nnhaul::host_worker(), 7);
        nnhaul::insert(w, {{&h, nnhaul::Access::Write}}, nullptr, 0);
        nnhaul::signal_graph_end();
        nnhaul::SimulationResult const res = nnhaul::simulation_result();
        CHECK(res.has_plans);
        CHECK(res.run_makespan == 7);
    }
    nnhaul::shutdown();
    if (had)
    {
        setenv("NNHAUL_SIMULATE", saved.c_str(), 1);
    }
    else
    {
        unsetenv("NNHAUL_SIMULATE");
    }
}


// A planner that plans nothing: the engine's own check then refuses the
// plan and names the planner.
class EmptyPlanner final: public nnhaul::planner::Planner
{
  public:
    explicit EmptyPlanner(char const *planner_name = "test.empty"):
        name_(planner_name)
    {
    }

    char const *name() const override
    {
        return name_;
    }

    void plan(nnhaul::PlanRequest const &, nnhaul::planner::Topology const &,
        nnhaul::planner::Sink &) override
    {
        ++calls;
    }

    char const *name_;
    int calls = 0;
};

//! What the two set_planner tests change, put back however the test
//! ends: the knob, left set, would be read by every init after it, and
//! the pointer, left at a planner of the test's own, would dangle.
struct SetPlannerState
{
    char const *const shell_planner = std::getenv("NNHAUL_PLANNER");
    std::string const saved = shell_planner == nullptr ? "" : shell_planner;

    ~SetPlannerState()
    {
        nnhaul::set_planner(nullptr);
        if(shell_planner == nullptr)
        {
            unsetenv("NNHAUL_PLANNER");
        }
        else
        {
            setenv("NNHAUL_PLANNER", saved.c_str(), 1);
        }
    }
};

// The planner set_planner names is the one the next runtime plans
// through, whatever NNHAUL_PLANNER says: with the knob naming a library
// that does not open, and with it naming one that opens, the one set in
// process is still asked, and its empty plan is refused by the engine,
// which names it. With the pointer cleared, the knob is the one read: a
// library that does not open fails the init and leaves no runtime behind,
// and one that opens plans the batch. A runtime takes its planner at its
// initialization: one set while the runtime is live is the next
// runtime's, not this batch's. With neither, the in-tree planner plans
// the same batch and the empty one is not asked again. A planner set on
// another thread is the one a runtime started here takes: the pointer is
// the process's, not a thread's.
void test_set_planner()
{
    SetPlannerState const put_back;
    reset_profile_path();
    std::string const no_library = scratch_path("no-such-planner.so");
    std::remove(no_library.c_str());
    EmptyPlanner empty;
    nnhaul::set_planner(&empty);
    setenv("NNHAUL_PLANNER", no_library.c_str(), 1);
    nnhaul::init_simulated(1, {}, 0, 0);
    EmptyPlanner set_while_live("test.empty.set-while-live");
    nnhaul::set_planner(&set_while_live);
    {
        nnhaul::Handle h(1024);
        nnhaul::Codelet w("set-w", &noop_body, nullptr, nullptr);
        nnhaul::insert(w, {{&h, nnhaul::Access::Write}}, nullptr, 0);
        std::string what;
        try
        {
            nnhaul::signal_graph_end();
        }
        catch(nnhaul::Error const &err)
        {
            what = err.what();
        }
        CHECK(empty.calls == 1);
        CHECK(set_while_live.calls == 0);
        CHECK(what.find("planner 'test.empty' did not set") != std::string::npos);
    }
    nnhaul::shutdown();

    // The next runtime's: started while that planner is still set, it
    // plans through it.
    nnhaul::init_simulated(1, {}, 0, 0);
    {
        nnhaul::Handle h(1024);
        nnhaul::Codelet w("set-w-next", &noop_body, nullptr, nullptr);
        nnhaul::insert(w, {{&h, nnhaul::Access::Write}}, nullptr, 0);
        std::string what;
        try
        {
            nnhaul::signal_graph_end();
        }
        catch(nnhaul::Error const &err)
        {
            what = err.what();
        }
        CHECK(set_while_live.calls == 1);
        CHECK(empty.calls == 1);
        CHECK(what.find("planner 'test.empty.set-while-live' did not set")
              != std::string::npos);
    }
    nnhaul::shutdown();

    // The pointer cleared, the knob is the one read: the init fails on
    // the library it names, and leaves no runtime behind.
    nnhaul::set_planner(nullptr);
    bool threw = false;
    std::string what;
    try
    {
        nnhaul::init_simulated(1, {}, 0, 0);
    }
    catch(nnhaul::Error const &err)
    {
        threw = true;
        what = err.what();
    }
    CHECK(threw);
    CHECK(what.find("NNHAUL_PLANNER") != std::string::npos);
    CHECK(what.find(no_library) != std::string::npos);
    threw = false;
    try
    {
        (void) nnhaul::host_worker();
    }
    catch(nnhaul::Error const &)
    {
        threw = true;
    }
    CHECK(threw);

    // The knob naming a library that opens, and nothing set in process:
    // the plugin plans, and its empty plan is refused, which names the
    // plugin.
    setenv("NNHAUL_PLANNER", NNHAUL_EMPTY_PLANNER, 1);
    nnhaul::init_simulated(1, {}, 0, 0);
    {
        nnhaul::Handle h(1024);
        nnhaul::Codelet w("set-w-plugin", &noop_body, nullptr, nullptr);
        nnhaul::insert(w, {{&h, nnhaul::Access::Write}}, nullptr, 0);
        std::string what;
        try
        {
            nnhaul::signal_graph_end();
        }
        catch(nnhaul::Error const &err)
        {
            what = err.what();
        }
        CHECK(what.find("planner 'test.plugin-empty' did not set")
              != std::string::npos);
        CHECK(empty.calls == 1);
    }
    nnhaul::shutdown();

    // The one set in process comes first though the knob's opens too.
    nnhaul::set_planner(&empty);
    nnhaul::init_simulated(1, {}, 0, 0);
    {
        nnhaul::Handle h(1024);
        nnhaul::Codelet w("set-w-both", &noop_body, nullptr, nullptr);
        nnhaul::insert(w, {{&h, nnhaul::Access::Write}}, nullptr, 0);
        std::string what;
        try
        {
            nnhaul::signal_graph_end();
        }
        catch(nnhaul::Error const &err)
        {
            what = err.what();
        }
        CHECK(empty.calls == 2);
        CHECK(what.find("planner 'test.empty' did not set") != std::string::npos);
    }
    nnhaul::shutdown();

    // Neither: the in-tree planner.
    nnhaul::set_planner(nullptr);
    unsetenv("NNHAUL_PLANNER");
    nnhaul::init_simulated(1, {}, 0, 0);
    {
        nnhaul::Handle h(1024);
        nnhaul::Codelet w("set-w-again", &noop_body, nullptr, nullptr);
        nnhaul::insert(w, {{&h, nnhaul::Access::Write}}, nullptr, 0);
        nnhaul::signal_graph_end();
        nnhaul::SimulationResult const res = nnhaul::simulation_result();
        CHECK(res.has_plans);
        CHECK(empty.calls == 2);
    }
    nnhaul::shutdown();

    // Set on another thread, which has ended: a runtime started here
    // takes it. The knob names a library that does not open, so were the
    // pointer this thread's own the init would fail on it.
    {
        std::thread setter([&empty] { nnhaul::set_planner(&empty); });
        setter.join();
        setenv("NNHAUL_PLANNER", no_library.c_str(), 1);
        nnhaul::init_simulated(1, {}, 0, 0);
        nnhaul::Handle h(1024);
        nnhaul::Codelet w("set-w-thread", &noop_body, nullptr, nullptr);
        nnhaul::insert(w, {{&h, nnhaul::Access::Write}}, nullptr, 0);
        std::string what;
        try
        {
            nnhaul::signal_graph_end();
        }
        catch(nnhaul::Error const &err)
        {
            what = err.what();
        }
        CHECK(empty.calls == 3);
        CHECK(what.find("planner 'test.empty' did not set") != std::string::npos);
    }
    nnhaul::shutdown();
}


// node_name() over a simulated inventory: the host node is "host", and
// a device node carries the name the kind's probe read — which a
// simulated inventory has none of, so it carries its kind's name
// instead when its spec declared none. A name really probed from a
// device is the CUDA suites' business (test_engine_smoke).
void test_node_names()
{
    // Without a runtime the accessor is loud.
    bool threw = false;
    try
    {
        (void) nnhaul::node_name(0);
    }
    catch (nnhaul::Error const &err)
    {
        threw = std::string(err.what()).find(
                    "nnhaul::node_name before nnhaul::init") !=
            std::string::npos;
    }
    CHECK(threw);
    nnhaul::init_simulated(2);
    CHECK(std::string(nnhaul::node_name(0)) == "cuda");
    CHECK(std::string(nnhaul::node_name(1)) == "cuda");
    CHECK(std::string(nnhaul::node_name(nnhaul::host_worker())) == "host");
    // An id that names no node is loud too, on either side of the range.
    for (nnhaul::WorkerId bad : {nnhaul::WorkerId(-1), nnhaul::WorkerId(3)})
    {
        threw = false;
        try
        {
            (void) nnhaul::node_name(bad);
        }
        catch (nnhaul::Error const &err)
        {
            threw = std::string(err.what()).find("no such node") !=
                std::string::npos;
        }
        CHECK(threw);
    }
    nnhaul::shutdown();
}


// Does the simulated inventory's lane list name a channel between two
// device nodes? (The host channels are always there.)
bool has_device_channel(std::vector<nnhaul::SimLane> const &lanes,
    int a, int b)
{
    std::string const name = "chan(" + std::to_string(a) + "," +
        std::to_string(b) + ")";
    for (nnhaul::SimLane const &lane : lanes)
    {
        if (lane.name == name)
        {
            return true;
        }
    }
    return false;
}

// A simulated inventory of two kinds, neither of them linked (a
// simulated inventory needs names, not backends): the kinds are kept,
// a device is named as its spec declared, the kinds' devices are
// joined within their kind and never across, and a batch with a task
// on each kind plans and is timed.
void test_two_kinds_simulated()
{
    // A transfer between the kinds is a host staging hop, and the
    // planner's hop takes a free host chunk without growing the pool:
    // the host pool must not start empty. (Found on the base revision;
    // recorded with PR 3's evidence as "staging hop".)
    char const *const knob = "NNHAUL_PREALLOC_CPU_MEM";
    char const *old = std::getenv(knob);
    std::string const saved = old == nullptr ? "" : old;
    bool const had = old != nullptr;
    setenv(knob, "8", 1);
    nnhaul::Workers workers;
    workers.devices.push_back(nnhaul::WorkerSpec{"cuda", 1, 0, "some gpu"});
    workers.devices.push_back(nnhaul::WorkerSpec{"not-linked", 2, 0, ""});
    nnhaul::init_simulated(workers);
    CHECK(nnhaul::is_simulated());
    CHECK(std::string(nnhaul::kind_of(0)) == "cuda");
    CHECK(std::string(nnhaul::kind_of(1)) == "not-linked");
    CHECK(std::string(nnhaul::kind_of(2)) == "not-linked");
    CHECK(std::string(nnhaul::kind_of(3)) == "cpu");
    CHECK(std::string(nnhaul::node_name(0)) == "some gpu");
    CHECK(std::string(nnhaul::node_name(1)) == "not-linked");
    CHECK(std::string(nnhaul::node_name(2)) == "not-linked");
    CHECK(std::string(nnhaul::node_name(nnhaul::host_worker())) == "host");
    CHECK(nnhaul::is_compute_node(0));
    CHECK(nnhaul::is_compute_node(1));
    CHECK(nnhaul::is_compute_node(2));
    CHECK(!nnhaul::is_compute_node(nnhaul::host_worker()));
    {
        nnhaul::Handle a(1024);
        nnhaul::Handle b(1024);
        nnhaul::Handle c(1024);
        // A CUDA codelet with no body anywhere (a CUDA-free build's
        // NNTile codelet): declared, so its plans exist.
        nnhaul::Codelet cw("two-cuda", nullptr, nullptr, nullptr);
        cw.declare_kind(nnhaul::kind_cuda);
        // A codelet of a kind no backend serves: declared, and bound.
        nnhaul::Codelet nw("two-not-linked", nullptr, nullptr, nullptr);
        nw.set_body("not-linked", &noop_body);
        nnhaul::set_duration(cw, 0, 100);
        nnhaul::set_duration(nw, 1, 70);
        nnhaul::set_duration(nw, 2, 50);
        // One byte per microsecond on every hop the batch takes.
        nnhaul::set_channel_rate(0, 3, 1); // cuda -> host
        nnhaul::set_channel_rate(3, 1, 1); // host -> not-linked
        nnhaul::set_channel_rate(1, 2, 1); // not-linked -> not-linked
        // The codelet of the walk-order case below (its own batch, but
        // the duration model is read-only once the first plan closed).
        nnhaul::Codelet declared("two-cpu-declared-cuda", &noop_body,
            nullptr, nullptr);
        declared.declare_kind(nnhaul::kind_cuda);
        nnhaul::set_duration(declared, 0, 10);
        nnhaul::set_duration(declared, nnhaul::host_worker(), 10);
        nnhaul::insert(cw, {{&a, nnhaul::Access::Write}}, nullptr, 0, 0);
        nnhaul::insert(nw,
            {{&a, nnhaul::Access::Read}, {&b, nnhaul::Access::Write}},
            nullptr, 0, 1);
        nnhaul::insert(nw,
            {{&b, nnhaul::Access::Read}, {&c, nnhaul::Access::Write}},
            nullptr, 0, 2);
        (void) nnhaul::signal_graph_end();
        nnhaul::SimulationResult const res = nnhaul::simulation_result();
        CHECK(res.has_plans);
        // a: 100 on the CUDA node, host-staged to the other kind (no
        // channel joins them): 1024 + 1024; b: 70 on node 1, straight
        // to node 2 (one kind): 1024; c: 50 on node 2.
        CHECK(res.run_makespan == 100 + 1024 + 1024 + 70 + 1024 + 50);
        CHECK(std::isfinite(res.run_makespan_rmse));
        CHECK(res.lanes_full.size() == 12); // 4 exec, 6 host, 2 peer
        CHECK(has_device_channel(res.lanes_full, 1, 2));
        CHECK(has_device_channel(res.lanes_full, 2, 1));
        CHECK(!has_device_channel(res.lanes_full, 0, 1));
        CHECK(!has_device_channel(res.lanes_full, 0, 2));
        CHECK(!has_device_channel(res.lanes_full, 1, 0));
        CHECK(!has_device_channel(res.lanes_full, 2, 0));
        // Every task landed on a node of its codelet's kind.
        std::size_t cuda_done = 0;
        std::size_t other_done = 0;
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
                CHECK(view.kind_name == "not-linked");
                CHECK(view.worker == 1 || view.worker == 2);
                other_done += 1;
            }
        }
        CHECK(cuda_done == 1);
        CHECK(other_done == 2);

        // ---- the walk order, for the shape a build without CUDA
        //      bodies gives every NNTile codelet: a CPU body beside a
        //      declared cuda kind ---- an unhinted task resolves to the
        //      CUDA node, as it does in a build with the body, never to
        //      the host.
        CHECK(!declared.has_cuda());
        CHECK(declared.has_cpu());
        CHECK(declared.supports_kind(nnhaul::kind_cuda));
        nnhaul::Handle d(1024);
        nnhaul::insert(declared, {{&d, nnhaul::Access::Write}}, nullptr, 0);
        // ... and hinted for the host, it is runnable there too.
        nnhaul::Handle e(1024);
        nnhaul::insert(declared, {{&e, nnhaul::Access::Write}}, nullptr, 0,
            nnhaul::host_worker());
        (void) nnhaul::signal_graph_end();
        std::size_t declared_cuda = 0;
        std::size_t declared_host = 0;
        for (auto const &view : nnhaul::tasks())
        {
            if (view.phase != nnhaul::TaskPhase::Done
                || view.codelet != "two-cpu-declared-cuda")
            {
                continue;
            }
            if (view.worker == 0)
            {
                CHECK(view.kind == nnhaul::Kind::Cuda);
                declared_cuda += 1;
            }
            else
            {
                CHECK(view.worker == nnhaul::host_worker());
                CHECK(view.kind == nnhaul::Kind::Cpu);
                declared_host += 1;
            }
        }
        CHECK(declared_cuda == 1);
        CHECK(declared_host == 1);
        CHECK(nnhaul::simulation_result().has_plans);
    }
    nnhaul::shutdown();

    // A given matrix: its bits between devices of different kinds are
    // forced to 0, whatever it says.
    std::vector<std::uint8_t> peer(9, 0);
    peer[0 * 3 + 1] = 1; // cuda -> not-linked: asked for, not kept
    peer[1 * 3 + 2] = 1; // within the kind: kept
    nnhaul::init_simulated(workers, peer);
    {
        // The lane list is the inventory's; read it once a plan exists.
        nnhaul::Handle h(1024);
        nnhaul::Codelet w("two-matrix", &noop_body, nullptr, nullptr);
        nnhaul::insert(w, {{&h, nnhaul::Access::Write}}, nullptr, 0);
        (void) nnhaul::signal_graph_end();
        std::vector<nnhaul::SimLane> const lanes =
            nnhaul::simulation_result().lanes_full;
        // 4 exec, 6 host, and the one peer channel the matrix gave.
        CHECK(has_device_channel(lanes, 1, 2));
        CHECK(!has_device_channel(lanes, 2, 1));
        CHECK(!has_device_channel(lanes, 0, 1));
        CHECK(lanes.size() == 11);
    }
    nnhaul::shutdown();
    if (had)
    {
        setenv(knob, saved.c_str(), 1);
    }
    else
    {
        unsetenv(knob);
    }
}

void test_profile_roundtrip_and_precedence()
{
    auto &prof = nnhaul::Profile::global();
    prof.clear();
    prof.set_task("codelet=prof@node=1", 7);
    prof.set_channel("chan(0,1)", 512);
    CHECK(prof.task_count() == 1);
    CHECK(prof.channel_count() == 1);
    std::string const text = prof.text();
    char const *path = scratch_path("nnhaul-profile-test.txt");
    nnhaul::save_profile(path);
    prof.clear();
    nnhaul::load_profile(path);
    CHECK(prof.task("codelet=prof@node=1").has_value());
    CHECK(prof.task("codelet=prof@node=1")->mean() == 7);
    CHECK(prof.channel("chan(0,1)")->mean_rate() == 512);
    prof.clear();
    prof.add_task_sample("task=stats@node=0", 5);
    prof.add_task_sample("task=stats@node=0", 15);
    auto st = prof.task("task=stats@node=0");
    CHECK(st.has_value());
    CHECK(st->mean() == 10.0);
    CHECK(std::abs(st->rmse() - 5.0) < 1e-12);
    prof.clear();
    prof.set_task("codelet=prof@node=1", 7);
    prof.set_channel("chan(0,1)", 512);
    CHECK(text.find("# nnhaul profile 1") != std::string::npos);
    CHECK(text.find("codelet=prof@node=1") != std::string::npos);

    // The Profile is the only cost source.
    nnhaul::init_simulated(1, {}, 0, 0);
    {
        nnhaul::Handle h(1024);
        nnhaul::Codelet w("prof", &noop_body, nullptr, nullptr);
        nnhaul::set_duration(w, nnhaul::host_worker(), 7);
        nnhaul::set_channel_rate(0, nnhaul::host_worker(), 123);
        CHECK(nnhaul::profile_text().find("codelet=prof@node=1") !=
            std::string::npos);
        CHECK(nnhaul::profile_text().find("chan(0,1)") !=
            std::string::npos);
        nnhaul::insert(w, {{&h, nnhaul::Access::Write}}, nullptr, 0);
        nnhaul::signal_graph_end();
        CHECK(nnhaul::simulation_result().run_makespan == 7);
    }
    nnhaul::shutdown();
    std::remove(path);
}


void test_profile_only_drives_simulation()
{
    nnhaul::Profile::global().clear();
    nnhaul::Profile::global().set_task("codelet=pf-only@node=1", 4);
    char const *path = scratch_path("nnhaul-profile-only.txt");
    nnhaul::save_profile(path);
    nnhaul::Profile::global().clear(); // prove the env load supplies it
    nnhaul::Profile::global().mark_env_loaded();
    setenv("NNHAUL_PROFILE_PATH", path, 1);
    nnhaul::init_simulated(1, {}, 0, 0);
    {
        nnhaul::Handle h(1024);
        nnhaul::Codelet w("pf-only", &noop_body, nullptr, nullptr);
        nnhaul::insert(w, {{&h, nnhaul::Access::Write}}, nullptr, 0);
        nnhaul::signal_graph_end(); // no fallback: profile must satisfy it
        CHECK(nnhaul::simulation_result().run_makespan == 4);
    }
    nnhaul::shutdown();
    reset_profile_path();
    std::remove(path);
}

#ifdef NNHAUL_CUDA_BACKEND
// The device-gated cases: each starts a real runtime with init() on a
// device (the two profile ones collect its samples, the planner one plans
// a batch through the planner set in process), so each is compiled only
// with the CUDA device kind and returns early where the host has no
// device.
void test_profile_collects_execution()
{
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
    {
        return;
    }
    nnhaul::Profile::global().clear();
    // An explicit temp path so the test never touches $HOME/.nnhaul.
    char const *path = scratch_path("nnhaul-profile-collect.txt");
    std::remove(path);
    setenv("NNHAUL_PROFILE_PATH", path, 1);
    nnhaul::init(0, 1, 0, 0);
    {
        nnhaul::Handle h(1024);
        nnhaul::Codelet w("collect", &noop_body, nullptr, nullptr);
        nnhaul::insert(w, {{&h, nnhaul::Access::Write}}, nullptr, 0);
        nnhaul::signal_graph_end();
        nnhaul::wait();
    }
    nnhaul::shutdown();
    reset_profile_path();
    std::remove(path);
    bool found = false;
    bool timed = false;
    for (std::string const &key : nnhaul::profile_task_keys())
    {
        found = true;
        auto cost = nnhaul::Profile::global().task(key);
        timed = timed || (cost && cost->mean() > 0);
    }
    CHECK(found);
    CHECK(timed); // the host lane's body timing produced durations
}

// The planner set in process, taken by the executed init() as by the
// simulated one: with NNHAUL_PLANNER naming a plugin that opens, the
// planner set in process is the one asked, and its empty plan is refused
// where the batch is planned. Returns early where the host has no device,
// as the two profile cases do.
void test_set_planner_execution()
{
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
    {
        return;
    }
    SetPlannerState const put_back;
    nnhaul::Profile::global().clear();
    reset_profile_path();
    EmptyPlanner empty;
    nnhaul::set_planner(&empty);
    setenv("NNHAUL_PLANNER", NNHAUL_EMPTY_PLANNER, 1);
    nnhaul::init(0, 1, 0, 0);
    {
        nnhaul::Handle h(1024);
        nnhaul::Codelet w("set-w-exec", &noop_body, nullptr, nullptr);
        nnhaul::insert(w, {{&h, nnhaul::Access::Write}}, nullptr, 0);
        std::string what;
        try
        {
            nnhaul::signal_graph_end();
            nnhaul::wait();
        }
        catch(nnhaul::Error const &err)
        {
            what = err.what();
        }
        CHECK(empty.calls == 1);
        CHECK(what.find("planner 'test.empty'") != std::string::npos);
    }
    nnhaul::shutdown();
}

void test_profile_collects_device_pump()
{
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
    {
        return;
    }
    auto &prof = nnhaul::Profile::global();
    prof.clear();
    char const *path = scratch_path("nnhaul-profile-device.txt");
    std::remove(path);
    setenv("NNHAUL_PROFILE_PATH", path, 1);
    nnhaul::init(0, 1, 0, 0);
    {
        nnhaul::Codelet w("dev-collect", nullptr, &noop_body, nullptr);
        std::deque<nnhaul::Handle> hs;
        for (int i = 0; i < 8; ++i)
        {
            hs.emplace_back(1024);
        }
        // Several back-to-back device ops exercise pump reuse and
        // attribution to the device lane's node.
        for (nnhaul::Handle &h : hs)
        {
            nnhaul::insert(w, {{&h, nnhaul::Access::Write}}, nullptr, 0,
                nnhaul::cuda_worker);
        }
        nnhaul::signal_graph_end();
        nnhaul::wait();
    }
    nnhaul::shutdown();
    reset_profile_path();
    std::remove(path);
    bool found = false;
    for (std::string const &key : nnhaul::profile_task_keys())
    {
        if (key.find("dev-collect") == std::string::npos ||
            key.find("@node=0") == std::string::npos)
        {
            continue;
        }
        auto cost = prof.task(key);
        found = cost && cost->mean() > 0;
    }
    CHECK(found);
}
#else
// A build without the CUDA kind has no kind of its own, and this test
// registers none: execute-mode init() says so, leaves no runtime
// behind, and does not fall back to simulation — the simulated
// inventory is the caller's choice.
void test_init_without_a_device_kind()
{
    unsetenv("NNHAUL_SIMULATE");
    nnhaul::set_simulation_mode(false);
    bool threw = false;
    try
    {
        nnhaul::init(0, 1, 0, 0);
    }
    catch (nnhaul::Error const &err)
    {
        threw = true;
        // The remedy names both switches: the NNTile tree's, and
        // NNHaul's own for a standalone build of it.
        CHECK(std::string(err.what()).find(
                  "no device kind is registered; build with the CUDA "
                  "device kind (NNTILE_ENABLE_CUDA=ON, or "
                  "NNHAUL_ENABLE_CUDA=ON for NNHaul built on its own) or "
                  "use a simulated inventory") != std::string::npos);
    }
    CHECK(threw);
    CHECK(!nnhaul::is_simulated());
    // What the build can do is the caller's to start.
    nnhaul::init_simulated(1);
    CHECK(nnhaul::is_simulated());
    nnhaul::shutdown();
}
#endif

void test_profile_default_path()
{
    char const *old_home = std::getenv("HOME");
    std::string const saved_home = old_home == nullptr ? "" : old_home;
    bool const had_home = old_home != nullptr;
    char const *old_path = std::getenv("NNHAUL_PROFILE_PATH");
    std::string const saved_path = old_path == nullptr ? "" : old_path;
    bool const had_path = old_path != nullptr;

    unsetenv("NNHAUL_PROFILE_PATH");
    setenv("HOME", "/tmp/nnhaul-home", 1);
    CHECK(nnhaul::profile_path() == "/tmp/nnhaul-home/.nnhaul");
    setenv("NNHAUL_PROFILE_PATH", "/tmp/custom.prof", 1);
    CHECK(nnhaul::profile_path() == "/tmp/custom.prof");
    // "0" is an ordinary file name; it does not disable collection.
    setenv("NNHAUL_PROFILE_PATH", "0", 1);
    CHECK(nnhaul::profile_path() == "0");
    reset_profile_path();

    if (had_home)
    {
        setenv("HOME", saved_home.c_str(), 1);
    }
    else
    {
        unsetenv("HOME");
    }
    if (had_path)
    {
        setenv("NNHAUL_PROFILE_PATH", saved_path.c_str(), 1);
    }
    else
    {
        unsetenv("NNHAUL_PROFILE_PATH");
    }
}


void test_profile_editing_and_strict_load()
{
    auto &prof = nnhaul::Profile::global();
    prof.clear();
    // A single edited sample, then a measured rate; the public mean and
    // rmse follow the running statistics.
    prof.set_channel("chan(0,1)", 3.25, 4);
    auto c = prof.channel("chan(0,1)");
    CHECK(c.has_value());
    CHECK(c->mean_rate() == 3.25);
    CHECK(c->rmse_rate() == 0.0);
    prof.add_channel_sample("chan(0,1)", 10, 2); // rate 5
    c = prof.channel("chan(0,1)");
    CHECK(c.has_value());
    CHECK(std::abs(c->mean_rate() - 3.6) < 1e-12);
    CHECK(std::abs(c->rmse_rate() - 0.7) < 1e-12);

    // A fractional rate survives save/load at full precision.
    double const exact_rate = c->mean_rate();
    char const *path = scratch_path("nnhaul-profile-edit.txt");
    nnhaul::save_profile(path);
    prof.clear();
    nnhaul::load_profile(path);
    c = prof.channel("chan(0,1)");
    CHECK(c.has_value());
    CHECK(c->mean_rate() == exact_rate);
    std::remove(path);

    prof.clear();
    prof.load_text("# nnhaul profile 1\n"
                   "channel\tchan(0,1)\t256\t0\t2\t512\t362.03867196751237\n");
    auto loaded = prof.channel("chan(0,1)");
    CHECK(loaded.has_value());
    CHECK(loaded->mean_rate() == 256.0);
    CHECK(loaded->rmse_rate() == 0.0);

    prof.clear();
    prof.load_text("# nnhaul profile 1\n"
                   "task\tk@node=0\t10\t4\t4\t40\t21.540659228538015\n");
    auto loaded_task = prof.task("k@node=0");
    CHECK(loaded_task.has_value());
    CHECK(loaded_task->mean() == 10.0);
    prof.add_task_sample("k@node=0", 20);
    loaded_task = prof.task("k@node=0");
    CHECK(loaded_task->mean() == 12.0);
    CHECK(std::abs(loaded_task->rmse() - 5.366563145999495) < 1e-12);
    nnhaul::save_profile(scratch_path("nnhaul-profile-rmse.txt"));
    prof.clear();
    nnhaul::load_profile(scratch_path("nnhaul-profile-rmse.txt"));
    auto round = prof.task("k@node=0");
    CHECK(round.has_value());
    CHECK(round->mean() == 12.0);
    CHECK(std::abs(round->rmse() - 5.366563145999495) < 1e-12);
    std::remove(scratch_path("nnhaul-profile-rmse.txt"));

    bool threw = false;
    try
    {
        prof.load_text("# nnhaul profile 1\n"
                       "task\tk@node=0\t1\t1\textra\n");
    }
    catch (std::exception const &)
    {
        threw = true;
    }
    CHECK(threw);
    threw = false;
    try
    {
        prof.load_text("# nnhaul profile 1\n"
                       "task\tk@node=0\t1\t0\t1\t1\t1\n"
                       "task\tk@node=0\t2\t0\t1\t2\t2\n");
    }
    catch (std::exception const &)
    {
        threw = true;
    }
    CHECK(threw);
    threw = false;
    try
    {
        prof.load_text("# nnhaul profile 1\n"
                       "task\tk@node=0\t1\t0\t0\t1\t1\n");
    }
    catch (std::exception const &)
    {
        threw = true;
    }
    CHECK(threw);
    threw = false;
    try
    {
        prof.load_text("# nnhaul profile 1\n"
                       "channel\tchan(0,1)\t0\t0\t1\t0\t0\n");
    }
    catch (std::exception const &)
    {
        threw = true;
    }
    CHECK(threw);

    // A row must be complete; truncation is not reinterpreted.
    threw = false;
    try
    {
        prof.load_text("# nnhaul profile 1\n"
                       "task\tk@node=0\t10\t4\n");
    }
    catch (std::exception const &)
    {
        threw = true;
    }
    CHECK(threw);
    threw = false;
    try
    {
        prof.load_text("# nnhaul profile 1\n"
                       "channel\tchan(0,1)\t256\t4\t3\t768\n");
    }
    catch (std::exception const &)
    {
        threw = true;
    }
    CHECK(threw);
    threw = false;
    try
    {
        prof.load_text("# nnhaul profile 1\n"
                       "task\tk@node=0\t10\tinf\t2\t20\tinf\n");
    }
    catch (std::exception const &)
    {
        threw = true;
    }
    CHECK(threw);

    // A data line with no tab must throw, not index past the fields.
    threw = false;
    try
    {
        prof.load_text("# nnhaul profile 1\ngarbage\n");
    }
    catch (std::exception const &)
    {
        threw = true;
    }
    CHECK(threw);
    // CRLF and a UTF-8 BOM are accepted for human-edited files.
    prof.clear();
    prof.load_text("\xEF\xBB\xBF# nnhaul profile 1\r\n"
                   "task\tk@node=0\t1\t0\t1\t1\t1\r\n");
    auto crlf = prof.task("k@node=0");
    CHECK(crlf.has_value());
    CHECK(crlf->mean() == 1.0);
    // A negative task duration is rejected at load.
    threw = false;
    try
    {
        prof.load_text("# nnhaul profile 1\n"
                       "task\tk@node=0\t-1\t0\t1\t-1\t1\n");
    }
    catch (std::exception const &)
    {
        threw = true;
    }
    CHECK(threw);

    threw = false;
    try
    {
        prof.set_channel("chan(0,1)",
            std::numeric_limits<double>::infinity());
    }
    catch (std::exception const &)
    {
        threw = true;
    }
    CHECK(threw);

    // Only format version 1 exists; any other version header is loud.
    for (char const *hdr : {"# nnhaul profile 2", "# nnhaul profile 3"})
    {
        threw = false;
        try
        {
            prof.load_text(std::string(hdr) +
                "\ntask\tk@node=0\t1\t0\t1\t1\t1\n");
        }
        catch (std::exception const &)
        {
            threw = true;
        }
        CHECK(threw);
    }
    threw = false;
    try
    {
        prof.load_text("# nnhaul profile 1\n"
                       "# nnhaul profile 2\n"
                       "task\tk@node=0\t1\t0\t1\t1\t1\n");
    }
    catch (std::exception const &)
    {
        threw = true;
    }
    CHECK(threw);

    // A rejected sample must not leave a zero-count entry behind, and a
    // large finite sample must round-trip through the text form.
    prof.clear();
    threw = false;
    try
    {
        prof.add_task_sample("overflow@node=0",
            std::numeric_limits<double>::infinity());
    }
    catch (std::exception const &)
    {
        threw = true;
    }
    CHECK(threw);
    CHECK(prof.task_count() == 0);
    threw = false;
    try
    {
        prof.add_channel_sample("chan(0,1)",
            std::numeric_limits<std::uint64_t>::max(), 1e-300);
    }
    catch (std::exception const &)
    {
        threw = true;
    }
    CHECK(threw);
    CHECK(prof.channel_count() == 0);
    prof.clear();
    prof.add_task_sample("big@node=0", 1e200);
    std::string const big = prof.text();
    prof.clear();
    prof.load_text(big);
    CHECK(prof.task("big@node=0").has_value());
    CHECK(prof.task("big@node=0")->mean() == 1e200);

    // Free-function surface and a key enumerated with its node suffix
    // passed verbatim to PlanSimulator.
    nnhaul::clear_profile();
    nnhaul::set_profile_task("task=7@node=0", 9);
    nnhaul::set_profile_channel("chan(0,1)", 100.0);
    CHECK(nnhaul::profile_task_keys().size() == 1);
    CHECK(nnhaul::profile_channel_keys().size() == 1);
    namespace sim = nnhaul::simulate;
    sim::Inventory inv;
    inv.device_count = 2;
    sim::PlanSimulator p(inv);
    p.add_tile(1, 1024);
    p.grow(0, 1);
    p.link(1, 0, 0, 0);
    nnhaul::Operand const dev_op{1, 0, nnhaul::Access::Write, 0, 0};
    p.tile_op(7, 0, {dev_op});
    p.set_entry({});
    p.set_exit({});
    p.set_task_key(7, "task=7@node=0"); // already node-qualified
    CHECK(p.run().run_makespan == 9);
    nnhaul::clear_profile();
}

void test_plan_simulator()
{
    namespace sim = nnhaul::simulate;
    sim::Inventory inv;
    inv.device_count = 2;
    sim::PlanSimulator p(inv);
    p.add_tile(1, 1024);
    p.grow(0, 1);
    p.grow(2, 1);
    p.link(1, 0, 0, 0);
    p.link(1, 0, 2, 0); // host node k = 2
    nnhaul::Operand const dev_op{1, 0, nnhaul::Access::Write, 0, 0};
    p.tile_op(7, 0, {dev_op});
    p.copy(1, 0, nnhaul::ChunkLoc{0, 0}, nnhaul::ChunkLoc{2, 0});
    nnhaul::Operand const host_op{1, 0, nnhaul::Access::Read, 2, 0};
    p.tile_op(8, 2, {host_op});
    p.set_entry({});
    p.set_exit({nnhaul::EntryBinding{2, 0, 1, 0, true}});

    nnhaul::Profile::global().clear();
    nnhaul::Profile::global().set_task("task=7@node=0", 10);
    nnhaul::Profile::global().set_task("task=8@node=2", 20);
    nnhaul::Profile::global().set_channel("chan(0,2)", 256);

    nnhaul::SimulationResult const res = p.run();
    CHECK(res.has_plans);
    CHECK(res.trace.size() == 3);
    CHECK(res.plans.size() == 1);
    CHECK(res.run_makespan == 34);
    CHECK(res.run_makespan_rmse == 0.0);
    CHECK(res.trace[0].rmse == 0.0);
    CHECK(res.trace[0].start == 0);
    CHECK(res.trace[0].end == 10);
    CHECK(res.trace[1].start == 10);
    CHECK(res.trace[1].end == 14);
    CHECK(res.trace[2].start == 14);
    CHECK(res.trace[2].end == 34);
    CHECK(!res.swimlanes_full.empty());
    CHECK(p.lane_name(0) == "exec(0)");
    CHECK(p.predicted_exit().size() == 1);
    CHECK(!p.checked_exit().empty());
}

void test_direct_setting()
{
    unsetenv("NNHAUL_SIMULATE");
    nnhaul::set_simulation_mode(true);
    CHECK(nnhaul::simulation_requested());
    nnhaul::init(0, 1, 0, 0);
    CHECK(nnhaul::is_simulated());
    {
        nnhaul::Handle h(1024);
        nnhaul::Codelet w("set-w", &noop_body, nullptr, nullptr);
        nnhaul::set_duration(w, nnhaul::host_worker(), 3);
        nnhaul::insert(w, {{&h, nnhaul::Access::Write}}, nullptr, 0);
        nnhaul::signal_graph_end();
        CHECK(nnhaul::simulation_result().run_makespan == 3);
    }
    nnhaul::shutdown();
    CHECK(!nnhaul::simulation_requested()); // no sticky mode
    nnhaul::set_simulation_mode(false);
}

void test_env_profile_malformed_and_untouched_save()
{
    auto &prof = nnhaul::Profile::global();
    char const *bad = scratch_path("nnhaul-profile-bad.txt");
    {
        std::ofstream out(bad);
        out << "# nnhaul profile 1\n"
               "task\tk@node=0\t1\n"; // malformed: missing samples
    }
    prof.clear();
    prof.mark_env_loaded(); // test starts from the env default state
    setenv("NNHAUL_PROFILE_PATH", bad, 1);
    bool threw = false;
    try
    {
        nnhaul::init_simulated(1, {}, 0, 0);
    }
    catch (std::exception const &)
    {
        threw = true;
    }
    CHECK(threw);
    reset_profile_path();
    std::remove(bad);

    // A missing env path is an empty profile, and an untouched simulate
    // run must not create the file at shutdown.
    char const *missing = scratch_path("nnhaul-profile-missing.txt");
    std::remove(missing);
    prof.clear();
    prof.add_task_sample("task=stale@node=0", 5);
    prof.mark_env_loaded(); // a non-explicit entry from an earlier run
    setenv("NNHAUL_PROFILE_PATH", missing, 1);
    nnhaul::init_simulated(1, {}, 0, 0);
    CHECK(prof.task_count() == 0); // missing path starts empty
    nnhaul::shutdown();
    reset_profile_path();
    CHECK(!std::ifstream(missing).good());

    // An edit during simulation is saved at shutdown.
    char const *path = scratch_path("nnhaul-profile-edit-save.txt");
    {
        std::ofstream out(path);
        out << "# nnhaul profile 1\n";
    }
    prof.clear();
    prof.mark_env_loaded();
    setenv("NNHAUL_PROFILE_PATH", path, 1);
    nnhaul::init_simulated(1, {}, 0, 0);
    nnhaul::set_profile_task("task=9@node=0", 11);
    nnhaul::shutdown();
    reset_profile_path();
    CHECK(nnhaul::Profile::global().task("task=9@node=0").has_value());
    {
        std::ifstream in(path);
        std::string text((std::istreambuf_iterator<char>(in)),
            std::istreambuf_iterator<char>());
        CHECK(text.find("task=9@node=0") != std::string::npos);
    }
    std::remove(path);

    // An edit made before init_simulated is also saved at shutdown.
    char const *pre = scratch_path("nnhaul-profile-preinit-save.txt");
    {
        std::ofstream out(pre);
        out << "# nnhaul profile 1\n";
    }
    prof.clear();
    prof.mark_env_loaded();
    nnhaul::set_profile_task("task=pre@node=0", 7);
    setenv("NNHAUL_PROFILE_PATH", pre, 1);
    nnhaul::init_simulated(1, {}, 0, 0);
    nnhaul::shutdown();
    reset_profile_path();
    {
        std::ifstream in(pre);
        std::string text((std::istreambuf_iterator<char>(in)),
            std::istreambuf_iterator<char>());
        CHECK(text.find("task=pre@node=0") != std::string::npos);
    }
    std::remove(pre);
}

void test_plan_simulator_exact_key_wins()
{
    namespace sim = nnhaul::simulate;
    nnhaul::Profile::global().clear();
    nnhaul::set_profile_task("codelet=c;shapes=1:2@node=0", 5);
    nnhaul::set_profile_task("codelet=c@node=0", 9);
    sim::Inventory inv;
    inv.device_count = 1;
    sim::PlanSimulator p(inv);
    p.add_tile(1, 1024);
    p.grow(0, 1);
    p.link(1, 0, 0, 0);
    nnhaul::Operand const op{1, 0, nnhaul::Access::Write, 0, 0};
    p.tile_op(7, 0, {op});
    p.set_entry({});
    p.set_exit({});
    p.set_task_key(7, "codelet=c;shapes=1:2");
    CHECK(p.run().run_makespan == 5);
    nnhaul::clear_profile();
}

} // namespace

int main()
{
    // Tests use a scratch profile, never the developer's $HOME/.nnhaul.
    std::remove(test_profile_path().c_str());
    reset_profile_path();
    // The cases below choose their own runtime; the shell's knobs must
    // not choose it for them. The planner's library among them: the
    // helper leaves it, since the engine smoke suite is run once with it
    // naming the example planner.
    forget_runtime_knobs();
    unsetenv("NNHAUL_PLANNER");
    test_whole_run_host_tasks();
    test_env_init_simulation();
    test_set_planner();
    test_node_names();
    test_two_kinds_simulated();
    test_profile_roundtrip_and_precedence();
    test_profile_only_drives_simulation();
#ifdef NNHAUL_CUDA_BACKEND
    test_profile_collects_execution();
    test_set_planner_execution();
    test_profile_collects_device_pump();
#else
    test_init_without_a_device_kind();
#endif
    test_profile_editing_and_strict_load();
    test_profile_default_path();
    test_env_profile_malformed_and_untouched_save();
    test_plan_simulator_exact_key_wins();
    test_plan_simulator();
    test_direct_setting();
    test_missing_model_is_zero_mean_infinite_rmse();
    test_host_cap_eviction_rescues();
    test_multi_rescue_distinct_slots();
    test_pinned_host_binding_not_evicted();
    test_plan_simulator_entry_and_checked_exit();
    test_shutdown_flushes_unsignaled_pending();
    test_release_after_simulated_fault();
    test_write_acquire_eviction_prices_no_d2h();
    test_device_acquire_prices_copy();
    test_plan_simulator_rejects_invalid();
    test_bind_via_acquire_then_read();
    test_write_acquire_outdates_device();
    test_stale_host_and_repeated_reads();
    test_readwrite_refreshes();
    test_pending_acquire_flushes();
    test_shutdown_with_live_handles();
    std::remove(test_profile_path().c_str());
    return g_checks_failed != 0 ? 1 : 0;
}
