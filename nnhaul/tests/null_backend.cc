/*! @copyright (c) 2026-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *
 * NNHaul is a task-based dynamic execution engine over N memory nodes:
 * a virtual planner builds one plan per batch from a drained snapshot,
 * and a literal executor issues exactly the planned operations on the
 * lanes of the node inventory.
 *
 * @file tests/null_backend.cc
 * A device kind without hardware — the "null" kind, the test double
 * that proves a kind registers and runs without the engine knowing it.
 * A null device node is a host worker lane: one thread serves the
 * node's FIFO, its events are that lane's flags, and its arena is
 * plain heap memory. Its channels are the same kind of lane doing a
 * memcpy at their FIFO position. It executes no product codelet and is
 * flagged test_only: a test double, not a CPU worker.
 *
 * @version 2.0.0
 * */

// SPDX-License-Identifier: MIT

#include "null_backend.hh"

#include "../src/host_worker.hh"

#include <nnhaul/worker.hh>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace nnhaul
{

namespace
{

//! A fault one of a lane's hooks saw. A hook must not throw, so it
//! records the text here and the lane's barrier — the detection point
//! every lane uses — raises it.
class LaneFaults
{
  public:
    void record(std::string text)
    {
        std::lock_guard<std::mutex> const lock(mu_);
        if (text_.empty())
        {
            text_ = std::move(text);
        }
    }

    void raise() const
    {
        std::lock_guard<std::mutex> const lock(mu_);
        if (!text_.empty())
        {
            throw std::runtime_error("null kind lane: " + text_);
        }
    }

  private:
    mutable std::mutex mu_;
    std::string text_;
};

//! The node's arena: plain heap memory through heap_memory(), one
//! zeroed segment per growth, chunk addresses stable until the node
//! dies. The growth ladder is the CUDA arena's, with a refused host
//! allocation where the device refuses one.
class NullArena
{
  public:
    NullArena() = default;
    NullArena(NullArena const &) = delete;
    NullArena &operator=(NullArena const &) = delete;

    ~NullArena()
    {
        for (std::pair<void *, std::size_t> const &seg : segments_)
        {
            (void) heap_memory().deallocate(seg.first, seg.second);
        }
    }

    void *addr(ChunkId chunk) const
    {
        std::size_t const at = static_cast<std::size_t>(chunk);
        if (at >= chunks_.size())
        {
            throw std::runtime_error(
                "null kind: chunk " + std::to_string(at) +
                " is outside the arena of " +
                std::to_string(chunks_.size()) + " chunks");
        }
        return chunks_[at];
    }

    std::size_t cardinality() const { return chunks_.size(); }
    std::size_t segment_count() const { return segments_.size(); }
    bool hard_capped() const { return hard_capped_; }
    void set_limit(std::size_t limit_chunks) { limit_ = limit_chunks; }

    //! The planning-time growth: the tile through the ladder, then
    //! under a soft limit the remaining budget as one more event.
    std::size_t grow_to_wall(std::size_t tile_chunks)
    {
        if (tile_chunks == 0 || hard_capped_)
        {
            return 0;
        }
        std::size_t const before = chunks_.size();
        (void) alloc_event(tile_chunks);
        if (limit_ != 0 && !hard_capped_ && chunks_.size() < limit_)
        {
            (void) alloc_event(limit_ - chunks_.size());
        }
        return chunks_.size() - before;
    }

    //! The init-time preallocation ask: the ladder, up to `n` chunks.
    std::size_t grow(std::size_t n)
    {
        return chunks_.size() >= n ? 0 : alloc_event(n - chunks_.size());
    }

  private:
    bool allocate_segment(std::size_t n);

    // One event of `chunks` chunks: tile-wise first; single chunks on
    // error; a failed single chunk flips the arena non-allocable, for
    // good. The soft limit bounds every event.
    std::size_t alloc_event(std::size_t chunks)
    {
        if (chunks == 0 || hard_capped_)
        {
            return 0;
        }
        std::size_t remaining = limit_ != 0
            ? limit_ - chunks_.size()
            : std::numeric_limits<std::size_t>::max();
        if (remaining == 0)
        {
            return 0; // the soft wall: the budget is fixed
        }
        std::size_t const want = std::min(chunks, remaining);
        if (allocate_segment(want))
        {
            return want;
        }
        if (want <= 1)
        {
            hard_capped_ = true;
            return 0;
        }
        std::size_t added = 0;
        while (added < want)
        {
            remaining = limit_ != 0 ? limit_ - chunks_.size()
                                    : std::numeric_limits<std::size_t>::max();
            if (remaining == 0)
            {
                break; // the soft wall mid-event
            }
            if (!allocate_segment(1))
            {
                hard_capped_ = true; // not even one chunk: allocations off
                break;
            }
            added += 1;
        }
        return added;
    }

    std::size_t limit_ = 0; // chunks; 0 = unlimited
    bool hard_capped_ = false;
    std::vector<std::pair<void *, std::size_t>> segments_;
    std::vector<void *> chunks_;
};

bool NullArena::allocate_segment(std::size_t n)
{
    std::size_t const bytes = n * chunk_class_bytes();
    void *seg = heap_memory().allocate(bytes);
    if (seg == nullptr)
    {
        return false;
    }
    segments_.emplace_back(seg, bytes);
    auto *base = static_cast<unsigned char *>(seg);
    chunks_.reserve(chunks_.size() + n);
    for (std::size_t i = 0; i < n; ++i)
    {
        chunks_.push_back(base + i * chunk_class_bytes());
    }
    return true;
}

//! One null device node: the worker lane that is the node's own FIFO
//! (its execution lane's order), the event leases over that lane's
//! flags, the arena, and the bodies registered per task. The event
//! pool makes it, and the node's lanes and resources hold the same
//! shared pointer, so it dies when the last of them does — after the
//! engine's shutdown barriers, with the drain a lane's destructor does.
class NullNode
{
  public:
    NullNode(int ordinal, std::size_t provision):
        ordinal(ordinal),
        worker(std::make_unique<HostWorkerLane>(provision,
            [this](TaskId task, void *const *addrs) { run(task, addrs); }))
    {
    }

    NullNode(NullNode const &) = delete;
    NullNode &operator=(NullNode const &) = delete;

    //! The node's pool's join: parks the caller until the mint of `e`
    //! was served at its FIFO position. A lane that faulted or tore
    //! down first never mints it.
    void wait_minted(EventHandle e)
    {
        std::atomic<bool> const never{false};
        if (!worker->wait_flag(e, never))
        {
            throw std::runtime_error(
                "null kind: node " + std::to_string(ordinal) +
                " stopped before the mint of one of its events");
        }
    }

    // The kind's number of the device (NodeFacts::device).
    int const ordinal;
    // The bodies registered per task (the engine thread) and read at a
    // Launch (the worker): one mutex over the map, the body runs
    // outside it.
    std::map<TaskId, LaunchFn> bodies;
    std::mutex body_mu;
    // The node's arena, then its FIFO and the flag array every handle
    // of the node's pool indexes. Members die in reverse: the lane's
    // destructor drains what is still queued, and a body of the queue
    // writes through the arena's addresses (the engine's barriers leave
    // nothing queued; the order does not lean on that).
    NullArena arena;
    std::unique_ptr<HostWorkerLane> const worker;
    // The pool that made the node; a lane's own-pool test reads it.
    EventPool *pool = nullptr;

    //! One body per task on the node; a null one or a second one is a
    //! loud refusal, never serviced.
    void register_body(TaskId task, LaunchFn fn)
    {
        if (!fn)
        {
            throw std::runtime_error(
                "null kind: task " + std::to_string(task) +
                " registered a null body");
        }
        std::lock_guard<std::mutex> const lock(body_mu);
        if (!bodies.emplace(task, std::move(fn)).second)
        {
            throw std::runtime_error(
                "null kind: task " + std::to_string(task) +
                " registered twice on node " + std::to_string(ordinal));
        }
    }

  private:
    //! The node's own Launch, on the worker thread, at the item's
    //! position. A missing body faults the lane, as the host lane's
    //! own resolver does.
    void run(TaskId task, void *const *addrs)
    {
        LaunchFn const *body = nullptr;
        {
            std::lock_guard<std::mutex> const lock(body_mu);
            auto const it = bodies.find(task);
            body = it == bodies.end() ? nullptr : &it->second;
        }
        if (body == nullptr)
        {
            throw std::runtime_error(
                "null kind: task " + std::to_string(task) +
                " was launched on node " + std::to_string(ordinal) +
                " without a body registered there");
        }
        (*body)(addrs);
    }
};

// ---- the items a null lane adds to the host lane's own: each is a
//      notify hook, served once at the lane's FIFO position ----

// A copy.
struct CopyRequest
{
    void const *src;
    void *dst;
    std::size_t nbytes;
};

void copy_hook(void *arg) noexcept
{
    std::unique_ptr<CopyRequest> const req(static_cast<CopyRequest *>(arg));
    std::memcpy(req->dst, req->src, req->nbytes);
}

// The mint of a handle whose flag lives in a node's lane.
struct MintRequest
{
    NullNode *node;
    EventHandle event;
};

void mint_hook(void *arg) noexcept
{
    std::unique_ptr<MintRequest> const req(static_cast<MintRequest *>(arg));
    req->node->worker->set_flag(req->event);
}

// A wait for a handle of a pool this lane holds no flags of: the
// pool's join, so the lane's worker parks there until the mint
// completed. A refusal is the waited lane's fault text.
struct ParkRequest
{
    EventPool *pool;
    EventHandle event;
    LaneFaults *faults;
};

void park_hook(void *arg) noexcept
{
    std::unique_ptr<ParkRequest> const req(static_cast<ParkRequest *>(arg));
    try
    {
        req->pool->join(req->event);
    }
    catch (std::exception const &err)
    {
        req->faults->record(err.what());
    }
    catch (...)
    {
        req->faults->record("a wait for another pool's event failed");
    }
}

//! Enqueues a hook with its request; the request dies with the item,
//! or here when the enqueue itself is refused.
template <class Request>
void submit_item(HostWorkerLane &fifo, void (*hook)(void *) noexcept,
    Request *req)
{
    try
    {
        fifo.notify(hook, req);
    }
    catch (...)
    {
        delete req;
        throw;
    }
}

//! What both lanes of a null node keep beside their FIFO: the fault
//! record a hook fills and the barrier raises, and the park.
class NullLaneFaults
{
  public:
    void park(EventPool *pool, EventHandle e, HostWorkerLane &fifo)
    {
        submit_item(fifo, &park_hook, new ParkRequest{pool, e, &faults_});
    }

    void raise_faults() const { faults_.raise(); }

  private:
    LaneFaults faults_;
};

//! The node's execution lane: its FIFO is the node's own worker, its
//! arena the node's, its events the node's flags.
class NullExecLane final : public ExecLane
{
  public:
    NullExecLane(std::shared_ptr<NullNode> const &node,
        LaneConfig const &config):
        node_(node)
    {
        node_->arena.set_limit(config.limit_chunks);
        std::size_t const ask = config.initial_chunks;
        if (ask > 0 && node_->arena.grow(ask) < ask)
        {
            throw std::runtime_error(
                "null kind (node " + std::to_string(node_->ordinal) +
                "): the explicit preallocation of " + std::to_string(ask) +
                " chunks failed (the host backed " +
                std::to_string(node_->arena.cardinality()) + ")");
        }
    }

    NullExecLane(NullExecLane const &) = delete;
    NullExecLane &operator=(NullExecLane const &) = delete;

    std::shared_ptr<NullNode> const &node_shared() const { return node_; }

    void register_task(TaskId task, LaunchFn fn) override
    {
        node_->register_body(task, std::move(fn));
    }

    void launch(TaskId task, NodeId node, void *const *addrs) override
    {
        node_->worker->launch(task, node, addrs);
    }

    void mint(EventHandle e) override { node_->worker->mint(e); }

    void wait(EventHandle e) override { node_->worker->wait(e); }

    void wait_from(EventPool *pool, EventHandle e) override
    {
        if (pool == node_->pool)
        {
            node_->worker->wait(e); // this lane's own flag: a gate
            return;
        }
        faults_.park(pool, e, *node_->worker);
    }

    void notify(NotifyHook fn, void *arg) override
    {
        node_->worker->notify(fn, arg);
    }

    EventHandle stamp_acquire() override
    {
        return node_->worker->stamp_acquire();
    }

    void stamp_release(EventHandle h) override
    {
        node_->worker->stamp_release(h);
    }

    void stamp(EventHandle h) override { node_->worker->stamp(h); }

    StampFact stamp_read(EventHandle before, EventHandle after) override
    {
        return node_->worker->stamp_read(before, after);
    }

    void *addr(ChunkId chunk) const override
    {
        return node_->arena.addr(chunk);
    }

    std::size_t cardinality() const override
    {
        return node_->arena.cardinality();
    }

    std::size_t segment_count() const override
    {
        return node_->arena.segment_count();
    }

    std::size_t grow_to_wall(std::size_t tile_chunks) override
    {
        return node_->arena.grow_to_wall(tile_chunks);
    }

    bool hard_capped() const override { return node_->arena.hard_capped(); }

    void barrier() override
    {
        node_->worker->barrier();
        faults_.raise_faults();
    }

  private:
    // The fault record first, so it outlives the node: were this the
    // node's last owner, the lane's destructor would drain the queue
    // after it, and a park of that queue records its refusal here.
    NullLaneFaults faults_;
    std::shared_ptr<NullNode> node_;
};

//! A channel between the host node and a null device: a FIFO worker of
//! its own, whose positions are memcpys, mints of the node's flags and
//! parks on other pools' events.
class NullChannel final : public TransferChannel
{
  public:
    explicit NullChannel(std::shared_ptr<NullNode> const &home):
        home_(home),
        fifo_(kFifoProvision, nullptr)
    {
    }

    NullChannel(NullChannel const &) = delete;
    NullChannel &operator=(NullChannel const &) = delete;

    void copy(void const *src, void *dst, std::size_t nbytes) override
    {
        require_copyable_span(nbytes);
        submit_item(fifo_, &copy_hook, new CopyRequest{src, dst, nbytes});
    }

    void mint(EventHandle e) override
    {
        submit_item(fifo_, &mint_hook, new MintRequest{home_.get(), e});
    }

    void wait(EventHandle e) override { wait_from(home_->pool, e); }

    void wait_from(EventPool *pool, EventHandle e) override
    {
        faults_.park(pool, e, fifo_);
    }

    void notify(NotifyHook fn, void *arg) override { fifo_.notify(fn, arg); }

    EventHandle stamp_acquire() override { return fifo_.stamp_acquire(); }

    void stamp_release(EventHandle h) override { fifo_.stamp_release(h); }

    void stamp(EventHandle h) override { fifo_.stamp(h); }

    StampFact stamp_read(EventHandle before, EventHandle after) override
    {
        return fifo_.stamp_read(before, after);
    }

    void barrier() override
    {
        fifo_.barrier();
        faults_.raise_faults();
    }

  private:
    // The channel mints and waits the node's flags, never its own; its
    // lane's flag array only has to exist.
    static std::size_t constexpr kFifoProvision = 16;
    std::shared_ptr<NullNode> home_;
    // The fault record before the FIFO, so it outlives it: the FIFO's
    // destructor drains what is still queued, and a park of the queue
    // records its refusal here.
    NullLaneFaults faults_;
    HostWorkerLane fifo_;
};

//! The node's resources: the workspace, heap memory the kind lends a
//! codelet that asks for one.
class NullNodeResources final : public NodeResources
{
  public:
    NullNodeResources(std::shared_ptr<NullNode> const &node,
        std::size_t workspace_bytes):
        node_(node)
    {
        facts.device = node->ordinal;
        if (workspace_bytes != 0)
        {
            // calloc: the pages come on first touch, as a device's do.
            facts.workspace = std::calloc(std::size_t{1}, workspace_bytes);
            if (facts.workspace == nullptr)
            {
                throw std::runtime_error(
                    "null kind: the workspace of node " +
                    std::to_string(node->ordinal) + " was refused");
            }
            facts.workspace_bytes = workspace_bytes;
            facts.alloc_count = 1;
        }
    }

    NullNodeResources(NullNodeResources const &) = delete;
    NullNodeResources &operator=(NullNodeResources const &) = delete;

    ~NullNodeResources() override
    {
        std::free(facts.workspace);
    }

    std::shared_ptr<NullNode> const &node_shared() const { return node_; }

  private:
    std::shared_ptr<NullNode> node_;
};

//! The node's event pool: the leases of the worker lane's own
//! HostEventPool (a handle is an index into the lane's flags), and the
//! join the engine's close needs.
class NullEventPool final : public EventPool
{
  public:
    NullEventPool(int ordinal, std::size_t provision):
        node_(std::make_shared<NullNode>(ordinal, provision))
    {
        node_->pool = this;
    }

    NullEventPool(NullEventPool const &) = delete;
    NullEventPool &operator=(NullEventPool const &) = delete;

    EventHandle acquire() override { return node_->worker->pool().acquire(); }

    void release(EventHandle e) override
    {
        node_->worker->pool().release(e);
    }

    void join(EventHandle e) override { node_->wait_minted(e); }

    void extend(std::size_t new_provision) override
    {
        node_->worker->extend_provision(new_provision);
    }

    std::shared_ptr<NullNode> const &node_shared() const { return node_; }

  private:
    std::shared_ptr<NullNode> node_;
};

//! The node behind one of the null kind's own objects; another kind's
//! object is an engine defect, loud.
template <class Object, class NullObject>
std::shared_ptr<NullNode> const &node_of(Object &object, char const *what)
{
    NullObject *const own = dynamic_cast<NullObject *>(&object);
    if (own == nullptr)
    {
        throw std::runtime_error(std::string("null kind: handed the ") +
            what + " of another kind");
    }
    return own->node_shared();
}

//! The null kind.
class NullWorkerBackend final : public WorkerBackend
{
  public:
    char const *name() const override { return "null"; }

    bool test_only() const override { return true; }

    // 1 probe
    std::vector<DeviceSpec> probe(int count) override
    {
        // No probed names: node_name() then reports the declared one,
        // or the kind's own name.
        std::vector<DeviceSpec> devices;
        for (int i = 0; i < count; ++i)
        {
            devices.push_back(DeviceSpec{i, ""});
        }
        return devices;
    }

    std::vector<std::uint8_t> probe_peers(
        std::vector<DeviceSpec> const &devices) override
    {
        // No direct copy between two null devices: host-staged only.
        return std::vector<std::uint8_t>(devices.size() * devices.size(), 0);
    }

    void enable_peers(std::vector<DeviceSpec> const &,
        std::vector<std::uint8_t> const &) override
    {
    }

    // 2 event pool          3 execution lane
    std::unique_ptr<EventPool> make_event_pool(DeviceSpec const &device,
        std::size_t provision) override
    {
        return std::make_unique<NullEventPool>(device.ordinal, provision);
    }

    std::unique_ptr<ExecLane> make_exec_lane(DeviceSpec const &,
        LaneConfig const &config, EventPool &pool) override
    {
        return std::make_unique<NullExecLane>(
            node_of<EventPool, NullEventPool>(pool, "event pool"), config);
    }

    // 4 channels
    std::unique_ptr<TransferChannel> make_channel(Endpoint const &src,
        Endpoint const &dst, EventPool &home) override
    {
        (void) src;
        (void) dst;
        return std::make_unique<NullChannel>(
            node_of<EventPool, NullEventPool>(home, "event pool"));
    }

    // 5 resources           6 launcher
    std::unique_ptr<NodeResources> make_node_resources(
        DeviceSpec const &, ExecLane const &lane,
        std::size_t workspace_bytes) override
    {
        return std::make_unique<NullNodeResources>(
            node_of<ExecLane const, NullExecLane const>(lane,
                "execution lane"),
            workspace_bytes);
    }

    BodyLauncher make_launcher(NodeResources const &node,
        Codelet::Kernel body) override
    {
        // Nothing to set: a null node lends a body no vendor state. The
        // object is this kind's, or the lookup below says so.
        (void) node_of<NodeResources const, NullNodeResources const>(
            node, "node resources");
        return [body](void **buffers, void *cl_args) { body(buffers, cl_args); };
    }

    // 7 host-mint twin     8 host memory (the default: aligned heap)
    std::function<void(EventHandle)> make_host_mint_recorder(
        DeviceSpec const &, EventPool &pool) override
    {
        // The twin lives in the node's pool, so its flag is the node
        // lane's: the record is that flag's store, at the host worker's
        // FIFO position — the mint is complete the moment it is visible.
        std::shared_ptr<NullNode> const node =
            node_of<EventPool, NullEventPool>(pool, "event pool");
        return [node](EventHandle e) { node->worker->set_flag(e); };
    }
};

// The kind is stateless: this object serves the tests that link it
// directly; a plugin's create makes one more, the plugin's for the
// life of the process.
NullWorkerBackend g_null_kind;

} // namespace

WorkerBackend &nnhaul_test_null_worker()
{
    return g_null_kind;
}

} // namespace nnhaul

extern "C" std::uint32_t nnhaul_worker_api_version()
{
    return nnhaul::kWorkerApiVersion;
}

extern "C" nnhaul::WorkerBackend *nnhaul_create_worker()
{
    return new nnhaul::NullWorkerBackend();
}
