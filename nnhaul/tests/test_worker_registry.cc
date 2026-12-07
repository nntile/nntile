/*! @copyright (c) 2026-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *
 * NNHaul is a task-based dynamic execution engine over N memory nodes:
 * a virtual planner builds one plan per batch from a drained snapshot,
 * and a literal executor issues exactly the planned operations on the
 * lanes of the node inventory.
 *
 * @file tests/test_worker_registry.cc
 * The registry of device kinds and what a worker description must
 * satisfy, none of it touching a device: a kind registers once and a
 * duplicate is refused; an unknown kind, a malformed description, two
 * real kinds and NNHAUL_DEVICES over several kinds are loud before any
 * runtime exists; a kind flagged test_only may join a real one. The
 * kinds here are toys whose probe refuses — where a description stops
 * tells accepted from refused — or answers with the wrong size, a
 * defect of the kind that init refuses before any runtime exists.
 *
 * @version 2.0.0
 * */

// SPDX-License-Identifier: MIT

#include "knobs.hh"

#include <nnhaul/worker.hh>

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

namespace
{

int g_failed = 0;

void check(bool ok, char const *what)
{
    if(!ok)
    {
        std::fprintf(stderr, "CHECK failed: %s\n", what);
        g_failed += 1;
    }
}

//! How a toy kind answers the engine's probe.
enum class Probe
{
    Refusing,   //!< Loudly, counted: the description stops at it.
    Short,      //!< With one device fewer than its WorkerSpec asks.
    WrongPeers  //!< With the devices asked, and not one peer bit.
};

//! A kind that exists to be registered. Its probe refuses, loudly and
//! counted: a description that passes the registry's checks reaches
//! the probe and stops there, before any runtime exists. The two other
//! answers are a defect of the kind, which the engine must refuse as
//! loudly: it asks each kind for its spec's own devices and for its
//! peer bits over exactly those.
class ToyKind final: public nnhaul::WorkerBackend
{
  public:
    ToyKind(char const *name, bool test_only,
        Probe probe = Probe::Refusing):
        name_(name),
        test_only_(test_only),
        probe_(probe)
    {
    }

    char const *name() const override { return name_; }
    bool test_only() const override { return test_only_; }

    std::vector<nnhaul::DeviceSpec> probe(int count) override
    {
        probes += 1;
        if(probe_ == Probe::Short)
        {
            return std::vector<nnhaul::DeviceSpec>(
                static_cast<std::size_t>(count - 1));
        }
        if(probe_ == Probe::WrongPeers)
        {
            return std::vector<nnhaul::DeviceSpec>(
                static_cast<std::size_t>(count));
        }
        throw nnhaul::Error(std::string("the toy kind ") + name_ +
            " probes nothing (a test)");
    }

    std::vector<std::uint8_t> probe_peers(
        std::vector<nnhaul::DeviceSpec> const &) override
    {
        peer_probes += 1;
        return {};
    }

    void enable_peers(std::vector<nnhaul::DeviceSpec> const &,
        std::vector<std::uint8_t> const &) override
    {
    }

    std::unique_ptr<nnhaul::EventPool> make_event_pool(
        nnhaul::DeviceSpec const &, std::size_t) override
    {
        return nullptr;
    }

    std::unique_ptr<nnhaul::ExecLane> make_exec_lane(
        nnhaul::DeviceSpec const &, nnhaul::LaneConfig const &,
        nnhaul::EventPool &) override
    {
        return nullptr;
    }

    std::unique_ptr<nnhaul::TransferChannel> make_channel(
        nnhaul::Endpoint const &, nnhaul::Endpoint const &,
        nnhaul::EventPool &) override
    {
        return nullptr;
    }

    std::unique_ptr<nnhaul::NodeResources> make_node_resources(
        nnhaul::DeviceSpec const &, nnhaul::ExecLane const &,
        std::size_t) override
    {
        return nullptr;
    }

    nnhaul::BodyLauncher make_launcher(nnhaul::NodeResources const &,
        nnhaul::Codelet::Kernel) override
    {
        return nullptr;
    }

    std::function<void(nnhaul::EventHandle)> make_host_mint_recorder(
        nnhaul::DeviceSpec const &, nnhaul::EventPool &) override
    {
        return nullptr;
    }

    int probes = 0; // the probe count of this object
    int peer_probes = 0; // ... and of its peer probe

  private:
    char const *name_;
    bool test_only_;
    Probe probe_;
};

//! init(description) must refuse with every `expected` piece of text in
//! the error and must leave no runtime behind. The refusal comes
//! before any kind's probe, unless `to_the_probe` says the description
//! was meant to pass the registry's checks and stop at `toy`'s.
void refused(nnhaul::Workers const &workers,
    std::vector<char const *> const &expected, ToyKind const &toy,
    bool to_the_probe = false)
{
    nnhaul::set_simulation_mode(false);
    int const probes_before = toy.probes;
    bool threw = false;
    std::string what;
    try
    {
        nnhaul::init(workers);
    }
    catch(nnhaul::Error const &e)
    {
        threw = true;
        what = e.what();
    }
    catch(std::exception const &e)
    {
        threw = true;
        what = e.what();
    }
    check(threw, "a refused description started a runtime");
    for(char const *piece : expected)
    {
        check(what.find(piece) != std::string::npos,
            (std::string("the refusal lacks \"") + piece + "\": " + what)
                .c_str());
    }
    check(toy.probes == probes_before + (to_the_probe ? 1 : 0),
        to_the_probe
            ? "an accepted description did not reach the kind's probe"
            : "a refused description reached a kind's probe");
    threw = false;
    try
    {
        (void) nnhaul::host_worker();
    }
    catch(nnhaul::Error const &)
    {
        threw = true;
    }
    check(threw, "a refused description left a runtime behind");
}

} // namespace

int main()
{
    // The descriptions below are refused by their own kinds, in an
    // executing init(): a library the environment names would be loaded
    // first and answer for them, a simulated runtime probes no kind, and
    // the devices are the descriptions' own.
    forget_runtime_knobs();

    ToyKind real_a("toy-real-a", false);
    ToyKind real_b("toy-real-b", false);
    ToyKind test_only("toy-test", true);

    // ---- register ----
    nnhaul::register_worker(real_a);
    nnhaul::register_worker(real_b);
    nnhaul::register_worker(test_only);

    // ---- a duplicate kind is refused, by name ----
    ToyKind again("toy-real-a", false);
    bool threw = false;
    std::string what;
    try
    {
        nnhaul::register_worker(again);
    }
    catch(nnhaul::Error const &e)
    {
        threw = true;
        what = e.what();
    }
    check(threw && what.find("'toy-real-a' is already registered")
            != std::string::npos,
        "a second kind of a registered name was accepted");
    // ... and the first one stays the registered one: a description
    // names it, and its probe is the one refused descriptions never
    // reach and accepted ones do.

    // ---- an unknown kind, before any runtime exists ----
    // (A build with the CUDA kind has it registered too: the list is
    // not spelled out here, only that it is given.)
    refused(nnhaul::Workers{{nnhaul::WorkerSpec{"toy-absent", 1, 0, ""}}, 0},
        {"nnhaul::init", "no worker kind 'toy-absent' is registered",
         "registered kinds:", "toy-test"}, real_a);

    // ---- a malformed description ----
    refused(nnhaul::Workers{{nnhaul::WorkerSpec{"", 1, 0, ""}}, 0},
        {"nnhaul::init", "names no kind"}, real_a);
    refused(nnhaul::Workers{{nnhaul::WorkerSpec{"toy-real-a", 0, 0, ""}}, 0},
        {"nnhaul::init", "has count 0"}, real_a);
    refused(nnhaul::Workers{{nnhaul::WorkerSpec{"toy-real-a", -1, 0, ""}}, 0},
        {"nnhaul::init", "has count -1"}, real_a);
    refused(nnhaul::Workers{{nnhaul::WorkerSpec{"toy-real-a", 256, 0, ""}}, 0},
        {"nnhaul::init: devices = 256", "at most 255 device nodes"}, real_a);
    refused(nnhaul::Workers{
        {nnhaul::WorkerSpec{"toy-real-a", 255, 0, ""},
         nnhaul::WorkerSpec{"toy-test", 1, 0, ""}}, 0},
        {"nnhaul::init: devices = 256", "at most 255 device nodes"}, real_a);
    // No device node at all is the inventory's own rule.
    refused(nnhaul::Workers{{}, 0},
        {"nnhaul::init: devices == 0", "at least one device node"}, real_a);

    // ---- two real kinds in one runtime ----
    refused(nnhaul::Workers{
        {nnhaul::WorkerSpec{"toy-real-a", 1, 0, ""},
         nnhaul::WorkerSpec{"toy-real-b", 1, 0, ""}}, 0},
        {"nnhaul::init", "device nodes of two real kinds",
         "'toy-real-a' and 'toy-real-b'", "at most one real device kind"},
        real_a);
    // The same kind twice would ask it for its first devices under two
    // NodeIds — one device, two nodes: one spec per kind, loud before
    // any probe.
    refused(nnhaul::Workers{
        {nnhaul::WorkerSpec{"toy-real-a", 1, 0, ""},
         nnhaul::WorkerSpec{"toy-real-a", 2, 0, ""}}, 0},
        {"nnhaul::init", "the kind \"toy-real-a\" is named by two "
         "WorkerSpecs", "one spec per kind"}, real_a);
    // The host node's kind is no spec's: the host exists exactly once.
    refused(nnhaul::Workers{{nnhaul::WorkerSpec{"cpu", 1, 0, ""}}, 0},
        {"nnhaul::init", "WorkerSpec \"cpu\" names the host node's kind"},
        real_a);

    // ---- a kind flagged test_only may join the real one ----
    refused(nnhaul::Workers{
        {nnhaul::WorkerSpec{"toy-real-a", 1, 0, ""},
         nnhaul::WorkerSpec{"toy-test", 1, 0, ""}}, 0},
        {"the toy kind toy-real-a probes nothing"}, real_a, true);
    check(test_only.probes == 0, "the real kind's probe did not come first");

    // ---- the real kind owns device node 0: the host-mint twins are
    //      its kind's there ----
    refused(nnhaul::Workers{
        {nnhaul::WorkerSpec{"toy-test", 1, 0, ""},
         nnhaul::WorkerSpec{"toy-real-a", 1, 0, ""}}, 0},
        {"nnhaul::init", "device node 0 is of kind 'toy-test'",
         "the runtime's real kind is 'toy-real-a'",
         "name the real kind's spec first"}, real_a);
    // The same kinds, the real one first: accepted.
    refused(nnhaul::Workers{
        {nnhaul::WorkerSpec{"toy-real-a", 2, 0, ""},
         nnhaul::WorkerSpec{"toy-test", 1, 0, ""}}, 0},
        {"the toy kind toy-real-a probes nothing"}, real_a, true);

    // ---- NNHAUL_DEVICES lists the devices of ONE kind ----
    ToyKind test_b("toy-test-b", true);
    nnhaul::register_worker(test_b);
    if(::setenv("NNHAUL_DEVICES", "0", 1) != 0)
    {
        check(false, "setenv(NNHAUL_DEVICES) failed");
    }
    // One kind: the knob keeps its single-kind meaning, and the
    // description goes on to the probe.
    refused(nnhaul::Workers{{nnhaul::WorkerSpec{"toy-test-b", 1, 0, ""}}, 0},
        {"the toy kind toy-test-b probes nothing"}, test_b, true);
    // Several kinds: loud, before any probe.
    refused(nnhaul::Workers{
        {nnhaul::WorkerSpec{"toy-real-a", 1, 0, ""},
         nnhaul::WorkerSpec{"toy-test", 1, 0, ""}}, 0},
        {"nnhaul::init", "NNHAUL_DEVICES selects the devices of one kind",
         "toy-real-a, toy-test", "unset it"}, real_a);
    check(::unsetenv("NNHAUL_DEVICES") == 0, "unsetenv failed");
    // real_a was probed twice above (with the test_only kind beside
    // it, and again first before it) and not again since.
    check(real_a.probes == 2, "real_a was not probed exactly twice");
    check(test_b.probes == 1, "NNHAUL_DEVICES over one kind was refused");

    // ---- a kind that answers its probe with the wrong size is a
    //      defect of the kind: loud at init, before any runtime exists
    //      ---- A short answer would make every later node another
    //      device than the one it names; a short peer matrix would be
    //      read past its end.
    ToyKind short_probe("toy-short-probe", true, Probe::Short);
    ToyKind wrong_peers("toy-wrong-peers", true, Probe::WrongPeers);
    nnhaul::register_worker(short_probe);
    nnhaul::register_worker(wrong_peers);
    refused(nnhaul::Workers{
        {nnhaul::WorkerSpec{"toy-short-probe", 2, 0, ""}}, 0},
        {"nnhaul::init: the toy-short-probe kind probed 1 devices "
         "where its WorkerSpec asks 2 — a defect of the kind"},
        short_probe, true);
    check(short_probe.peer_probes == 0,
        "a kind with a short probe was asked for peer bits");
    refused(nnhaul::Workers{
        {nnhaul::WorkerSpec{"toy-wrong-peers", 2, 0, ""}}, 0},
        {"nnhaul::init: the toy-wrong-peers kind probed 0 peer bits "
         "where 2 devices give 4 — a defect of the kind"},
        wrong_peers, true);
    check(wrong_peers.peer_probes == 1,
        "a kind was not asked for peer bits over its own devices");

    // ---- what a simulated description refuses: its structure, and
    //      never its kinds (a simulated inventory needs names only) ----
    threw = false;
    try
    {
        nnhaul::init_simulated(nnhaul::Workers{
            {nnhaul::WorkerSpec{"not-linked-at-all", 0, 0, ""}}, 0});
    }
    catch(nnhaul::Error const &e)
    {
        threw = true;
        what = e.what();
    }
    check(threw && what.find("nnhaul::init_simulated") != std::string::npos
            && what.find("has count 0") != std::string::npos,
        "a malformed simulated description was accepted");
    // The same structural rule: the host's kind is no spec's there
    // either.
    threw = false;
    try
    {
        nnhaul::init_simulated(nnhaul::Workers{
            {nnhaul::WorkerSpec{"cpu", 1, 0, ""}}, 0});
    }
    catch(nnhaul::Error const &e)
    {
        threw = true;
        what = e.what();
    }
    check(threw && what.find("nnhaul::init_simulated") != std::string::npos
            && what.find("names the host node's kind") != std::string::npos,
        "a simulated description named the host's kind as a device kind");
    {
        nnhaul::Workers workers{
            {nnhaul::WorkerSpec{"not-linked-at-all", 2, 0, "some gpu"},
             nnhaul::WorkerSpec{"also-not-linked", 1, 0, ""}}, 0};
        nnhaul::init_simulated(workers);
        check(std::string(nnhaul::kind_of(0)) == "not-linked-at-all"
                && std::string(nnhaul::kind_of(1)) == "not-linked-at-all"
                && std::string(nnhaul::kind_of(2)) == "also-not-linked"
                && std::string(nnhaul::kind_of(3)) == "cpu",
            "a simulated inventory did not keep its kinds");
        // A spec's declared name is its every device's; a device of a
        // spec that declared none is reported by its kind.
        check(std::string(nnhaul::node_name(0)) == "some gpu"
                && std::string(nnhaul::node_name(1)) == "some gpu"
                && std::string(nnhaul::node_name(2)) == "also-not-linked",
            "node_name is not probed, declared, then the kind");
        check(nnhaul::is_compute_node(0) && nnhaul::is_compute_node(2)
                && !nnhaul::is_compute_node(3) && !nnhaul::is_compute_node(-1),
            "is_compute_node misread a simulated inventory");
        nnhaul::shutdown();
    }

    if(g_failed != 0)
    {
        std::fprintf(stderr, "worker_registry: %d check(s) failed\n",
            g_failed);
        return 1;
    }
    std::printf("worker_registry: all checks passed\n");
    return 0;
}
