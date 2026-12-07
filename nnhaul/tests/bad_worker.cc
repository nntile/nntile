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
 * version, a library that lacks an entry point, and a create that
 * returns no worker. The loader must refuse each.
 *
 * @version 2.0.0
 * */

// SPDX-License-Identifier: MIT

#include <nnhaul/worker.hh>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

namespace
{

// The obligations, never reached: a refused library makes no kind.
class Bad final: public nnhaul::WorkerBackend
{
  public:
    char const *name() const override { return "bad"; }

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
#else
#error "NNHAUL_BAD_WORKER_FAULT must name one fault: 1, 2 or 3"
#endif
