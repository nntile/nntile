/*! @copyright (c) 2026-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *                 2023-2026    Artificial Intelligence Research Institute
 *                              (AIRI), Russia. All rights reserved.
 *
 * NNTile is software framework for fast training of big neural networks on
 * distributed-memory heterogeneous systems with GPU acceleration.
 *
 * @file nntile/tests/tile/context_workers.cc
 * The NNTile context over a worker description, and the single-worker
 * limits the modular-workers plan keeps, each with the one owner it
 * names: the count of compute workers is nntile::Context's to validate
 * (the torch layer's pre-check asks it), and "the host node is not a
 * compute node" is insert_task's rule, through nnhaul::is_compute_node.
 * The description's caps meet the memory-limit knobs as the kept
 * init's arguments do: a knob that is set wins. All of it in simulate
 * mode: no device is needed — except the one case that needs no
 * runtime at all.
 *
 * @version 2.0.0
 * */

#include <nntile/constants.hh>
#include <nntile/context.hh>
#include <nntile/nnhaul/codelet.hh>

#include <nnhaul/test_hooks.hh>

#include <catch2/catch_test_macros.hpp>

#include <cstdlib>
#include <string>

using namespace nntile;

namespace
{

//! Pins the simulate-only mode for the context a case is about to
//! start; a case that starts none unpins it itself.
struct SimulationRequest
{
    SimulationRequest() { ::nnhaul::set_simulation_mode(true); }

    ~SimulationRequest() { ::nnhaul::set_simulation_mode(false); }
};

//! An environment variable set for a scope, and put back afterwards
//! (`nullptr` unsets it). A case asserts what a description means
//! whatever knobs the suite's environment carries.
class EnvVar
{
  public:
    EnvVar(char const *name, char const *value):
        name_(name)
    {
        char const *const old = ::getenv(name);
        had_ = old != nullptr;
        old_ = old == nullptr ? "" : old;
        set(value);
    }

    ~EnvVar() { set(had_ ? old_.c_str() : nullptr); }

    EnvVar(EnvVar const &) = delete;
    EnvVar &operator=(EnvVar const &) = delete;

    void set(char const *value)
    {
        if (value == nullptr)
        {
            (void) ::unsetenv(name_);
        }
        else
        {
            (void) ::setenv(name_, value, 1);
        }
    }

  private:
    char const *name_;
    bool had_ = false;
    std::string old_;
};

} // namespace

TEST_CASE("Context over a worker description", "[context][workers]")
{
    SimulationRequest const request;
    // No limit knob in the way: the gate's suite exports them.
    EnvVar cpu_knob("NNHAUL_LIMIT_CPU_MEM", nullptr);
    EnvVar const cuda_knob("NNHAUL_LIMIT_CUDA_MEM", nullptr);
    {
        ::nnhaul::Workers workers;
        workers.devices.push_back(
            ::nnhaul::WorkerSpec{"cuda", 1, 0, "a declared name"});
        // Three blocks: a cap the host pool resolves exactly.
        std::size_t const host_cap = 3 * ::nnhaul::chunk_class_bytes();
        workers.host_cap_bytes = host_cap;
        nntile::Context const ctx(workers, 0);
        CHECK(nntile::context_initialized());
        CHECK(::nnhaul::is_simulated());
        CHECK(std::string(::nnhaul::kind_of(0)) == "cuda");
        CHECK(std::string(::nnhaul::kind_of(::nnhaul::host_worker())) == "cpu");
        CHECK(std::string(::nnhaul::node_name(0)) == "a declared name");
        CHECK(::nnhaul::is_compute_node(0));
        CHECK(!::nnhaul::is_compute_node(::nnhaul::host_worker()));
        // The description's host cap is the host pool's soft limit.
        ::nnhaul::Stats const st = ::nnhaul::stats();
        CHECK(st.cpu_cap_bytes == host_cap);
    }
    CHECK(!nntile::context_initialized());
    // A knob that is set wins over the description, as over the kept
    // init's argument (64 MiB is whole blocks of either chunk class).
    // The first runtime's shutdown cleared the pin: a runtime of this
    // test is always a simulated one.
    cpu_knob.set("64");
    SimulationRequest const again;
    {
        ::nnhaul::Workers workers;
        workers.devices.push_back(
            ::nnhaul::WorkerSpec{"cuda", 1, 0, ""});
        workers.host_cap_bytes = 3 * ::nnhaul::chunk_class_bytes();
        nntile::Context const ctx(workers, 0);
        CHECK(::nnhaul::stats().cpu_cap_bytes == (std::size_t{64} << 20));
    }
}

TEST_CASE("validate_compute_worker_count owns the single-worker limit",
    "[context][workers]")
{
    // A count at or below zero selects the one default worker.
    nntile::Context::validate_compute_worker_count(0);
    nntile::Context::validate_compute_worker_count(-1);
    nntile::Context::validate_compute_worker_count(1);
    for (int n : {2, 8})
    {
        bool threw = false;
        std::string what;
        try
        {
            nntile::Context::validate_compute_worker_count(n);
        }
        catch (std::runtime_error const &err)
        {
            threw = true;
            what = err.what();
        }
        CHECK(threw);
        CHECK(what.find("one compute worker") != std::string::npos);
    }
}

TEST_CASE("Context over a worker description refuses two compute workers",
    "[context][workers]")
{
    SimulationRequest const request;
    std::size_t const cases = 2;
    for (std::size_t c = 0; c < cases; ++c)
    {
        ::nnhaul::Workers workers;
        if (c == 0)
        {
            workers.devices.push_back(::nnhaul::WorkerSpec{"cuda", 2, 0, ""});
        }
        else
        {
            workers.devices.push_back(::nnhaul::WorkerSpec{"cuda", 1, 0, ""});
            workers.devices.push_back(::nnhaul::WorkerSpec{"cuda", 1, 0, ""});
        }
        bool threw = false;
        std::string what;
        try
        {
            nntile::Context const ctx(workers, 0);
        }
        catch (std::runtime_error const &err)
        {
            threw = true;
            what = err.what();
        }
        CHECK(threw);
        CHECK(what.find("one compute worker") != std::string::npos);
        CHECK(!nntile::context_initialized());
        CHECK(!::nnhaul::is_simulated()); // no runtime was left behind
    }
}

TEST_CASE("insert_task refuses a worker hint that names no compute node",
    "[context][workers]")
{
    SimulationRequest const request;
    ::nnhaul::Workers workers;
    workers.devices.push_back(::nnhaul::WorkerSpec{"cuda", 1, 0, ""});
    nntile::Context const ctx(workers, 0);
    ::nnhaul::WorkerId const host = ::nnhaul::host_worker();
    REQUIRE(!::nnhaul::is_compute_node(host));
    REQUIRE(::nnhaul::is_compute_node(0));
    nntile::nnhaul::Codelet codelet("hint-check", nullptr, nullptr, nullptr);
    // The host node, and an id that names no node at all.
    for (::nnhaul::WorkerId hint : {host, ::nnhaul::WorkerId(7)})
    {
        bool threw = false;
        std::string what;
        try
        {
            nntile::nnhaul::insert_task(codelet.raw, hint, {}, nullptr, 0);
        }
        catch (std::runtime_error const &err)
        {
            threw = true;
            what = err.what();
        }
        CHECK(threw);
        CHECK(what.find("names no compute node") != std::string::npos);
    }
    CHECK(::nnhaul::tasks().empty());
}

TEST_CASE("Context rejects NNHAUL_DEVICES, whichever constructor",
    "[context][workers]")
{
    // The refusal comes before any runtime starts, so none is needed.
    EnvVar const knob("NNHAUL_DEVICES", "0");
    ::nnhaul::Workers workers;
    workers.devices.push_back(::nnhaul::WorkerSpec{"cuda", 1, 0, ""});
    for (int ctor = 0; ctor < 2; ++ctor)
    {
        bool threw = false;
        std::string what;
        try
        {
            if (ctor == 0)
            {
                nntile::Context const ctx(workers, 0);
            }
            else
            {
                nntile::Context const ctx(1, 0);
            }
        }
        catch (std::runtime_error const &err)
        {
            threw = true;
            what = err.what();
        }
        CHECK(threw);
        CHECK(what.find("NNHAUL_DEVICES is not supported") != std::string::npos);
        CHECK(!nntile::context_initialized());
    }
}

TEST_CASE("insert_task before any init reports NNHaul's own refusal",
    "[context][workers]")
{
    // No SimulationRequest and no context: nothing is initialized.
    REQUIRE(!nntile::context_initialized());
    nntile::nnhaul::Codelet codelet("before-init", nullptr, nullptr, nullptr);
    // Device node 0 is no compute node before an init, but that is not
    // the caller's error to hear: no node exists yet.
    bool threw = false;
    std::string what;
    try
    {
        nntile::nnhaul::insert_task(codelet.raw, 0, {}, nullptr, 0);
    }
    catch (std::runtime_error const &err)
    {
        threw = true;
        what = err.what();
    }
    CHECK(threw);
    CHECK(what.find("before nnhaul::init") != std::string::npos);
    CHECK(what.find("names no compute node") == std::string::npos);
}
