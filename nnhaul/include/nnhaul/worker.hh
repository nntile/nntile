/*! @copyright (c) 2026-present Skolkovo Institute of Science and
 *                              Technology (Skoltech), Russia. All rights reserved.
 *
 * NNHaul is a task-based dynamic execution engine over N memory nodes:
 * a virtual planner builds one plan per batch from a drained snapshot,
 * and a literal executor issues exactly the planned operations on the
 * lanes of the node inventory.
 *
 * @file include/nnhaul/worker.hh
 * The provider interface of a device kind (a worker backend): the eight
 * things the engine needs from a kind to run device nodes — the probe,
 * the event pools, the execution lanes with their arenas, the transfer
 * channels, the per-device resources, the launcher that runs a codelet
 * body with them set, the host-mint twin, and the host node's memory —
 * and the registry a runtime's worker description draws its kinds from.
 * Everything here is vendor-free; a kind's own types and headers live
 * beside its realization (nnhaul/cuda.hh for the CUDA accessors).
 *
 * @version 2.0.0
 * */

// SPDX-License-Identifier: MIT

#pragma once

#include <nnhaul/backend.hh>
#include <nnhaul/nnhaul.hh>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <new>
#include <string>
#include <vector>

namespace nnhaul
{

// ---- what a kind hands the engine, and what the engine hands back ----

/*! One device of the kind as the probe found it: the kind's own number
 * for it (a CUDA ordinal) and the name the driver reports for it. A
 * device with no name is reported through node_name() under the name
 * its WorkerSpec declared, else under the kind's own. */
struct DeviceSpec
{
    int ordinal = 0;  //!< The kind's number of the device.
    std::string name; //!< The driver's name; may be empty.
};

/*! The arena an execution lane starts with, in chunks of the one
 * class. `limit_chunks` is the soft ceiling of growth (0 = unlimited:
 * growth ends at the first allocation the device refuses);
 * `initial_chunks` is the explicit preallocation head start, checked
 * against the limit. */
struct LaneConfig
{
    std::size_t limit_chunks = 0;  //!< The soft ceiling, 0 = unlimited.
    std::size_t initial_chunks = 0; //!< The preallocation head start.
};

/*! One end of a transfer channel: a device of the kind, or the host
 * node (`host` set; `device` ignored then). */
struct Endpoint
{
    bool host = false; //!< True for the host node.
    DeviceSpec device; //!< The device, when `host` is false.
};

/*! What a device node lends to a running codelet. The engine copies
 * these facts into the codelet's thread-local state; the codelet reads
 * them through workspace_ptr(), workspace_bytes(), workspace_region()
 * and device_index(). */
struct NodeFacts
{
    void *workspace = nullptr;       //!< The contiguous per-node workspace.
    std::size_t workspace_bytes = 0; //!< Its size.
    void *copy_desc = nullptr;       //!< Scratch the kind lends a codelet;
                                     //!< opaque to the engine.
    std::size_t copy_desc_bytes = 0; //!< Its size.
    std::size_t reserved_bytes = 0;  //!< The kind's other fixed
                                     //!< allocations beside the arena.
    std::uint64_t alloc_count = 0;   //!< Fixed allocations made at init.
    int device = 0;                  //!< The node's DeviceSpec::ordinal.
};

/*! A device node's resources: the facts above and whatever the kind
 * owns for the node (library handles, its own workspaces). The engine
 * reads `facts` and hands the object back to the kind's launcher. */
class NodeResources
{
  public:
    NodeResources() = default;
    virtual ~NodeResources() = default;
    NodeResources(NodeResources const &) = delete;
    NodeResources &operator=(NodeResources const &) = delete;

    NodeFacts facts; //!< The vendor-free half every codelet may read.
};

/*! A codelet body bound to one device node: runs the body with that
 * node's vendor state (its stream and library handles) set on the
 * calling thread, inside the codelet window the engine opened. */
using BodyLauncher = std::function<void(void **buffers, void *cl_args)>;

// ---- the host node's memory ----

/*! Where the host pool's segments come from, one segment at a time. A
 * realization hands out zeroed storage and takes it back; the pool owns
 * the growth ladder, the soft limit and the block table. */
class HostMemory
{
  public:
    virtual ~HostMemory() = default;

    /*! Zeroed storage of `bytes`, or nullptr when the machine cannot
     * back the ask (the pool's ladder then falls back, or flips
     * non-allocable). */
    virtual void *allocate(std::size_t bytes) = 0;

    /*! Returns storage of `bytes` obtained from allocate(). Never
     * throws; false when the storage was not released and the source
     * did not report it (the pool reports it and goes on). */
    virtual bool deallocate(void *ptr, std::size_t bytes) noexcept = 0;
};

/*! Aligned heap memory: the source of a runtime whose device kind
 * does not need pinned pages. A segment is zeroed like a pinned one, so
 * a block's first reader sees the same bytes either way. Defined here
 * in full: it is the provider interface's own default (make_host_memory),
 * so a kind that overrides nothing else needs no object of the engine,
 * and a kind built as a module against a static engine carries none. */
class HeapMemory final : public HostMemory
{
  public:
    void *allocate(std::size_t bytes) override
    {
        // One over-aligned allocation, zeroed like a pinned segment: a
        // block's first reader sees the same bytes from either source.
        void *seg = nullptr;
        try
        {
            seg = ::operator new(bytes, std::align_val_t{64});
        }
        catch (...)
        {
            return nullptr; // the ladder owns the decision
        }
        std::memset(seg, 0, bytes);
        return seg;
    }

    bool deallocate(void *ptr, std::size_t /*bytes*/) noexcept override
    {
        ::operator delete(ptr, std::align_val_t{64});
        return true;
    }
};

/*! The process-wide heap source (it carries no state). */
HostMemory &heap_memory();

// ---- the provider interface of a device kind ----

/*! What the engine needs from a device kind. The engine calls the
 * probe operations once, in order (probe, probe_peers, enable_peers),
 * then asks for pools, lanes, channels and resources once at init, for
 * the host memory and the recorder once at init from the kind of
 * device node 0 alone, and for a launcher per (task symbol, node) when
 * a symbol is first seen on that node. A realization throws
 * std::runtime_error (or nnhaul::Error) on every failure; nothing is
 * silently skipped. */
class WorkerBackend
{
  public:
    virtual ~WorkerBackend() = default;

    /*! The kind's name, as a WorkerSpec names it ("cuda" for the CUDA
     * kind, nnhaul/nnhaul.hh). */
    virtual char const *name() const = 0;

    /*! True for a kind that exists for the tests only. It executes no
     * product codelet and never stands in for a product kind. A
     * runtime has at most one real kind; a kind flagged here may join
     * it. */
    virtual bool test_only() const { return false; }

    // 1 probe
    /*! The `count` devices the run uses, in ascending NodeId order:
     * node d of the inventory is the d-th one. Asked once per runtime,
     * with the count of the one WorkerSpec that names the kind. The
     * selection is the kind's (NNHAUL_DEVICES for CUDA). */
    virtual std::vector<DeviceSpec> probe(int count) = 0;
    /*! Whether each device can copy straight into each other one: k*k
     * row-major bits, bit[i*k + j] set iff source i reaches
     * destination j. The diagonal is false; the answer is recorded as
     * the hardware gives it, never mirrored. */
    virtual std::vector<std::uint8_t> probe_peers(
        std::vector<DeviceSpec> const &devices) = 0;
    /*! Makes every device usable by the calling thread and enables the
     * probed peer paths. Must follow probe_peers. */
    virtual void enable_peers(std::vector<DeviceSpec> const &devices,
        std::vector<std::uint8_t> const &peer_bits) = 0;

    // 2 event pool          3 execution lane
    /*! One event provision of `provision` handles for the device. */
    virtual std::unique_ptr<EventPool> make_event_pool(
        DeviceSpec const &device, std::size_t provision) = 0;
    /*! The device's execution lane with its arena. `pool` is a pool
     * this kind made for the same device; the lane must not outlive
     * it. */
    virtual std::unique_ptr<ExecLane> make_exec_lane(
        DeviceSpec const &device, LaneConfig const &config,
        EventPool &pool) = 0;

    // 4 channels
    /*! The channel from `src` to `dst` (two distinct nodes). `home` is
     * the pool of the device among the two endpoints: the
     * destination's when both are devices. */
    virtual std::unique_ptr<TransferChannel> make_channel(
        Endpoint const &src, Endpoint const &dst, EventPool &home) = 0;

    // 5 resources           6 launcher
    /*! The device node's resources, with a workspace of
     * `workspace_bytes` bytes. `lane` is the device's own execution
     * lane. */
    virtual std::unique_ptr<NodeResources> make_node_resources(
        DeviceSpec const &device, ExecLane const &lane,
        std::size_t workspace_bytes) = 0;
    /*! `body` bound to the node: the function the engine calls inside
     * the codelet window. `node` is a resource object this kind made. */
    virtual BodyLauncher make_launcher(NodeResources const &node,
        Codelet::Kernel body) = 0;

    // 7 host-mint twin     8 host memory
    /*! Records an event of `pool` at once on the calling thread (the
     * host worker's) position, so a device lane can wait a mint of the
     * host lane. The returned function owns every resource it needs
     * and may be copied; the resources go when the last copy does.
     * Asked of the kind of device node 0 alone: the host-mint twins
     * are its family's, and a lane waits them natively only within its
     * own kind. */
    virtual std::function<void(EventHandle)> make_host_mint_recorder(
        DeviceSpec const &device, EventPool &pool) = 0;
    /*! Where the host pool's segments come from while the kind is in
     * use: page-locked pages when the kind copies them by DMA, aligned
     * heap otherwise. Asked of the kind of device node 0 alone. */
    virtual std::unique_ptr<HostMemory> make_host_memory()
    {
        return std::make_unique<HeapMemory>();
    }
};

// ---- the registry of device kinds ----

/*! The version of the interface above that a kind was built against.
 * A kind loaded from a library reports it (load_worker). */
inline constexpr std::uint32_t kWorkerApiVersion = 1;

/*! Registers a kind, so that a Workers description may name it. The
 * in-tree CUDA kind registers itself when the build has it; a kind
 * defined in a process calls this once, before any init. The kind is
 * borrowed: it must outlive every runtime. A second kind of the same
 * name is a loud nnhaul::Error. */
void register_worker(WorkerBackend &kind);

/*! Loads a kind from a shared library — what init() does for every
 * path NNHAUL_WORKERS lists (":"-separated). The library must export
 *   extern "C" std::uint32_t nnhaul_worker_api_version();
 *   extern "C" nnhaul::WorkerBackend* nnhaul_create_worker();
 * report kWorkerApiVersion, and share this engine's build (the checks
 * are the planner loader's). One load and one create per library per
 * process, whatever paths name it; the handle stays open, and the
 * kind lives as long as the process, registered under its name.
 * Every failure is a loud nnhaul::Error naming NNHAUL_WORKERS, the
 * path and the cause. */
WorkerBackend &load_worker(const char *path);

} // namespace nnhaul
