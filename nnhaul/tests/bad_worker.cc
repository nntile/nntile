/*! @copyright (c) 2026-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *
 * NNHaul is a task-based dynamic execution engine over N memory nodes:
 * a virtual planner builds one plan per batch from a drained snapshot,
 * and a literal executor issues exactly the planned operations on the
 * lanes of the node inventory.
 *
 * @file tests/bad_worker.cc
 * Deliberately unacceptable worker libraries, one fault per build of
 * this file (NNHAUL_BAD_WORKER_FAULT): a kind that reports another API
 * version, a library that lacks an entry point, a create that returns
 * no worker, and a kind whose name() throws (at the loader's first
 * ask, or at the registry's second). The loader must refuse each.
 *
 * @version 2.0.0
 * */

// SPDX-License-Identifier: MIT

#include <nnhaul/worker.hh>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <vector>

namespace
{

// The obligations, never reached: a refused library makes no kind. The
// loader asks a created kind for its name before anything else, and the
// registry asks again, so a kind can misbehave at either.
class Bad final: public nnhaul::WorkerBackend
{
  public:
    //! `throw_on_call`: 0 never, 1 at the loader's ask, 2 at the
    //! registry's.
    explicit Bad(int throw_on_call = 0): throw_on_call_(throw_on_call)
    {
    }

    char const *name() const override
    {
        name_calls_ += 1;
        if(name_calls_ == throw_on_call_)
        {
            throw std::runtime_error("a kind's name() is broken");
        }
        return "bad";
    }

    std::vector<nnhaul::DeviceSpec> probe(int) override { return {}; }
    std::vector<std::uint8_t> probe_peers(
        std::vector<nnhaul::DeviceSpec> const &) override
    {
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

  private:
    int throw_on_call_;
    mutable int name_calls_ = 0;
};

Bad g_bad;

} // namespace

#if NNHAUL_BAD_WORKER_FAULT == 1
// Another API version.
extern "C" std::uint32_t nnhaul_worker_api_version()
{
    return 999;
}
extern "C" nnhaul::WorkerBackend *nnhaul_create_worker()
{
    return &g_bad;
}
#elif NNHAUL_BAD_WORKER_FAULT == 2
// No version entry point.
extern "C" nnhaul::WorkerBackend *nnhaul_create_worker()
{
    return &g_bad;
}
#elif NNHAUL_BAD_WORKER_FAULT == 3
// A create that returns no worker.
extern "C" std::uint32_t nnhaul_worker_api_version()
{
    return nnhaul::kWorkerApiVersion;
}
extern "C" nnhaul::WorkerBackend *nnhaul_create_worker()
{
    return nullptr;
}
#elif NNHAUL_BAD_WORKER_FAULT == 4
// A kind, made by the create, whose name() throws. The loader releases
// it: the refusal must be its own Error, not the kind's exception.
extern "C" std::uint32_t nnhaul_worker_api_version()
{
    return nnhaul::kWorkerApiVersion;
}
extern "C" nnhaul::WorkerBackend *nnhaul_create_worker()
{
    return new Bad(1);
}
#elif NNHAUL_BAD_WORKER_FAULT == 5
// A kind whose name() throws at the registry's second ask.
extern "C" std::uint32_t nnhaul_worker_api_version()
{
    return nnhaul::kWorkerApiVersion;
}
extern "C" nnhaul::WorkerBackend *nnhaul_create_worker()
{
    return new Bad(2);
}
#else
#error "NNHAUL_BAD_WORKER_FAULT must name one fault: 1 to 5"
#endif
