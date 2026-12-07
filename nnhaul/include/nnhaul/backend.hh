/*! @copyright (c) 2026-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *
 * NNHaul is a task-based dynamic execution engine. This file is the
 * abstract backend surface: a fixed set of backend operations rendered
 * as vendor-free C++ interfaces — the whole engine-side surface of the
 * backend contract, and the part of a device kind's contract
 * (nnhaul/worker.hh) that one lane or one pool realizes.
 *
 * @file include/nnhaul/backend.hh
 * The abstract backend surface: EventHandle and NotifyHook, StampFact,
 * ExecLane, TransferChannel, and EventPool. The surface is CLOSED: the
 * engine uses exactly these operations and nothing more, speaks only
 * this surface, and every realization speaks only its own runtime — no
 * vendor header is included anywhere below. Two disciplines bind every
 * lane and the engine plane alike, and this header states them once:
 * the ENGINE plane never queries, polls, or waits on an event or on
 * lane progress, and host knowledge comes only from notifications, the
 * stamp facts read at the queue-close join, and barriers; and every
 * enqueue records the request and returns, never blocking on and never
 * observing the state of any earlier work on any lane. The only
 * engine-initiated blocking act is the barrier. EventHandle has exactly
 * ONE home, this file: sibling types that need it (the owed registry of
 * src/dependency.hh among them) include this definition and never
 * restate it.
 *
 * @version 2.0.0
 * */

// SPDX-License-Identifier: MIT

#pragma once

#include <nnhaul/defs.h>
#include <nnhaul/nnhaul.hh>     // NodeId, Error
#include <nnhaul/planner.hh>    // TaskId, ChunkId

#include <cstddef>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>

namespace nnhaul
{

// ---- the abstract backend surface ----

// An event handle IS an index into a provisioned pool — opaque
// to the engine, provisioned at init and recycled at barrier sweeps.
// A handle is minted and waited as LANE appends — an ordering marker
// completing when everything enqueued before it completes; it carries
// no payload, no timestamp, and NO readable state, and the engine
// plane never queries, polls, or waits on one.
using EventHandle = std::uint32_t;

// NotifyHook IS the once-executed host callback at a lane position
// — after earlier-enqueued work, ordering later-enqueued work. The
// host-flag gates ride this mechanism; a hook must not throw (noexcept)
// and must not block its lane beyond its own bounded work.
using NotifyHook = void (*)(void *arg) noexcept;

// The stamp fact: the pair read's product — the op's start and end
// clock reads in the ONE steady-clock domain the trace renders, microseconds.
// Every lane's read is the HOST clock taken at the op's issue position
// (stated at each realization); the host lane's worker reads its own
// clock at its FIFO positions.
struct StampFact
{
    double start = 0.0; // microseconds, steady-clock domain
    double end = 0.0;
};

// One execution lane per node, with FULL serialization — the lane's op
// N+1 does not BEGIN until op N has COMPLETED, begin-after-completion
// with memory-ordering strength, not merely completion in enqueue
// order.
class EventPool;

/*! The registered body of one task on one lane: it receives the
 * engine-resolved array of operand chunk addresses. The body carries its
 * node's own state itself (a device kind's launcher hands it the stream
 * and the library handles); the lane never interprets the body. */
using LaunchFn = std::function<void(void *const *operand_addrs)>;

class ExecLane
{
  public:
    virtual ~ExecLane() = default;

    // Appends a TILE_OP's execution. Task identity -> executable is
    // resolved at INIT (registration); scalar arguments are
    // registration-time facts of the task symbol, never per-op plan
    // fields; `operand_addrs` is the engine-resolved array of operand
    // chunk addresses. Submission records and returns.
    virtual void launch(
        TaskId task, NodeId node, void *const *operand_addrs) = 0;

    //! Launch with a stable profile key (host lane times its body;
    //! CUDA lanes ignore the key — their stream pump does the timing).
    virtual void launch_timed(TaskId task, NodeId node,
        void *const *operand_addrs, std::string const * /*key*/)
    {
        launch(task, node, operand_addrs);
    }

    //! The registration surface: one body per TaskId on this lane,
    //! resolved at INIT. A null body or a double registration is a loud
    //! census, never serviced. Only an execution lane of a device node
    //! registers; a lane that does not override this refuses every
    //! registration, naming no lane.
    virtual void register_task(TaskId /*task*/, LaunchFn /*fn*/)
    {
        throw std::runtime_error(
            "exec lane: task registration is unsupported by this lane");
    }

    // Appends an ordering marker immediately AFTER the op's device
    // work, completing when everything enqueued on the lane before it
    // completes. Minting never allocates; handles come from the
    // init-time provision.
    virtual void mint(EventHandle e) = 0;

    // Appends a gate immediately BEFORE the consumer's own device
    // work, holding the lane's later work until the event's mint has
    // completed. Cross-lane only — same-lane waits are elided and are
    // never issued; the engine guarantees every waited mint was
    // enqueued strictly earlier.
    virtual void wait(EventHandle e) = 0;

    // Wait for a handle minted in a specific pool. A handle is an index
    // into its HOME pool, which need not be this lane's pool: a peer COPY
    // lane waits events minted by the source device's pool. The default
    // keeps the historical lane-local resolution for lanes whose waits
    // are always in their own family; CUDA lanes override it.
    virtual void wait_from(EventPool * /*pool*/, EventHandle e)
    {
        wait(e);
    }

    // Appends the once-executed host callback at this lane position
    // — after earlier-enqueued work, ordering later-enqueued work. The
    // host-flag gates ride this mechanism.
    virtual void notify(NotifyHook fn, void *arg) = 0;

    // ---- the stamp mechanism: the per-op duration facts. A stamp IS
    //      a clock read at a lane position: leased from the lane's own
    //      provision, recorded AT its lane position, and read as a
    //      pair ONLY at the queue-close join, after the barriers that
    //      retired the position (the pair's completion IS the op's
    //      completion fact). Stamps are facts, never inputs: they
    //      never gate, skip, or reorder an op. EVERY lane realizes the
    //      read as the HOST clock read at the op's ISSUE position — the
    //      submission into the lane IS in the lane's order — and the
    //      op's measured interval is the TILE it owns of the lane's
    //      issue order, [its stamp, the next stamp on that lane] (the
    //      plan's tail stamp closes the last tile; the duration
    //      includes the lane's queue wait, the established precedent — the
    //      cost rationale for not inserting per-op CUDA work is in
    //      src/plan_trace.hh). The host lane's worker reads its own
    //      clock at the FIFO position.

    // Lease one stamp from the lane's provision. The provision grows
    // to the working set (the un-retired plans' stamps) and recycles
    // at the harvests; a lease that cannot grow is a loud
    // configuration fault, never serviced.
    virtual EventHandle stamp_acquire() = 0;

    // Return one stamp to the provision — the harvest's act, after
    // the pair was read. An out-of-provision or doubly released stamp
    // is a bookkeeping defect, loud, never serviced.
    virtual void stamp_release(EventHandle h) = 0;

    // Record the stamp AT this lane position: the clock read that
    // falls immediately before or after the op's device work.
    // Submission records and returns; recording never gates, never
    // observes, never blocks on earlier work.
    virtual void stamp(EventHandle h) = 0;

    // The pair's fact, read ONLY at the queue-close join (after the
    // barriers that retired both positions): start and end in the one
    // steady-clock domain. An incomplete pair HERE is the barrier's
    // own defect — loud, never serviced (the join is the detection
    // point; a stamp the barriers failed to retire is a barrier
    // defect).
    virtual StampFact stamp_read(EventHandle before, EventHandle after) = 0;

    // ---- the per-stream cost pump (profiling only). A CUDA lane
    //      records one completion event after each op; its own consumer
    //      thread blocks on that event and publishes the delta from the
    //      previous completion. A lane without a CUDA stream (the host
    //      lane) leaves these no-ops. Stamps remain the trace mechanism;
    //      these hooks are not part of plan semantics. ----

    //! Start/stop the stream's cost pump (idempotent).
    virtual void profile_stream_stop() {}
    //! Wait until every recorded sample has been published.
    virtual void profile_stream_flush() {}

    //! Record one completed task/transfer for this lane's cost pump.
    //! `key` points at stable key storage; `node` is 255 for a channel.
    virtual void profile_stream_task(std::string const * /*key*/,
        NodeId /*node*/) {}
    virtual void profile_stream_copy(std::string const * /*key*/,
        std::uint64_t /*bytes*/) {}
    //! A stream-position boundary with no cost to publish (a wait or a
    //! plan start): the next task's delta starts here.
    virtual void profile_stream_boundary() {}

    // ---- the arena of the node this lane executes: its chunks, their
    //      addresses and the growth ladder. The lane owns them (one
    //      arena per device node, beside the lane's own stream). Only an
    //      execution lane of a device node has an arena; the host node's
    //      pool is the engine's own, and the default refusals below
    //      state which lane was asked.

    //! One chunk's address — valid and stable from the chunk's
    //! allocation to the run's death, and directly sourceable and
    //! sinkable by the transfer channels. An out-of-arena chunk is a
    //! defect, loud.
    virtual void *addr(ChunkId /*chunk*/) const
    {
        throw std::runtime_error(
            "exec lane: a chunk arena is unsupported by this lane");
    }

    //! Chunks held so far.
    virtual std::size_t cardinality() const
    {
        throw std::runtime_error(
            "exec lane: a chunk arena is unsupported by this lane");
    }

    //! Allocations the arena is made of (one per growth).
    virtual std::size_t segment_count() const
    {
        throw std::runtime_error(
            "exec lane: a chunk arena is unsupported by this lane");
    }

    //! The planning-time growth: the demanding tile through the ladder
    //! (tile-sized first, single chunks on fallback), then, under a
    //! soft limit, the remaining budget as one more event. An unlimited
    //! arena serves the demand only. Idempotent at the walls. Returns
    //! how many chunks were added.
    virtual std::size_t grow_to_wall(std::size_t /*tile_chunks*/)
    {
        throw std::runtime_error(
            "exec lane: a chunk arena is unsupported by this lane");
    }

    //! True once an allocation failed at the hard limit: the arena
    //! never grows again.
    virtual bool hard_capped() const
    {
        throw std::runtime_error(
            "exec lane: a chunk arena is unsupported by this lane");
    }

    // Joins the lane's whole tail. The engine raises barriers only at
    // queue close and run end.
    virtual void barrier() = 0;
};

// One transfer channel per connected ORDERED node pair, with the same
// full serialization as an execution lane. The four ordering methods
// are ExecLane's surface VERBATIM — realized here by public
// inheritance, the literal form: a channel IS a lane for every
// ordering operation, and the engine's lane-walking code may hold both
// kinds as ExecLane. Exactly one ExecLane method does not belong to a
// channel — launch (a TILE_OP maps to an execution lane only) — and it
// is closed below with a single final refusal rather than left
// abstract for every realization to re-refuse.
class TransferChannel : public ExecLane
{
  public:
    virtual ~TransferChannel() = default;

    // Appends one copy request moving exactly `nbytes` — the OCCUPIED
    // SPAN of the source physical chunk (tile_chunk_span): the whole
    // chunk class for a full chunk, the tile payload's tail remainder
    // for a tail chunk — and nothing more, never the wasted bytes of
    // the block behind the tail. The count is the engine's submission
    // fact, computed from the linked logical chunk's registered tile
    // size; the channel moves exactly what it is handed. Both addresses
    // are backend-owned pool bytes, DMA-stable. A span of zero, or one
    // beyond the chunk class, is a construction/submission fault —
    // loud below, never silently clipped.
    virtual void copy(
        void const *src, void *dst, std::size_t nbytes) = 0;

    // The realization of one planned COPY's physical chunk span
    // (tile_chunk_span: 1..chunk_class_bytes). The executor issues one
    // run per COPY — profiling needs a completion boundary per
    // transfer, so separate plan ops are never merged — and the backend
    // moves exactly the submitted span. A span of zero is a submission
    // fault, loud. The DEFAULT realizes it as class-sized slices
    // through copy(); the CUDA channels override it with one driver
    // call.
    virtual void copy_run(
        void const *src, void *dst, std::size_t nbytes)
    {
        while (nbytes > 0)
        {
            std::size_t const n = nbytes < chunk_class_bytes()
                ? nbytes
                : chunk_class_bytes();
            copy(src, dst, n);
            src = static_cast<char const *>(src) + n;
            dst = static_cast<char *>(dst) + n;
            nbytes -= n;
        }
    }

    // A TILE_OP never lands on a transfer lane; a launch
    // here is an engine contract fault, refused loudly at submission
    // — never serviced.
    void launch(TaskId, NodeId, void *const *) override final
    {
        throw std::runtime_error(
            "transfer channel: launch of a TILE_OP refused — TILE_OP "
            "maps to an execution lane only");
    }

  protected:
    // The copy span's belt, shared by every realization: the occupied
    // span of a physical chunk is tile_chunk_span's range — 1 to
    // chunk_class_bytes() bytes (a tail chunk's remainder fills the
    // block's head, never its whole absence). A count outside that
    // range is an engine defect at submission: loud, never clipped to
    // fit, never serviced.
    static void require_copyable_span(std::size_t nbytes)
    {
        if (nbytes == 0 || nbytes > chunk_class_bytes())
        {
            throw std::runtime_error(
                "transfer channel: copy span of " +
                std::to_string(nbytes) + " bytes refused — a COPY moves "
                "the occupied span of one physical chunk, 1.." +
                std::to_string(chunk_class_bytes()) +
                " bytes ; a zero or over-class span "
                "is a construction/submission error, never clipped");
        }
    }
};

// The init-time event provision, recycled at barrier sweeps.
// Exhaustion is a CONFIGURATION fault, caught loudly with a census.
class EventPool
{
  public:
    virtual ~EventPool() = default;

    // Leases one handle; a pool that cannot is a configuration
    // fault — loud, with a census naming the provision (never
    // serviced, never retried).
    virtual EventHandle acquire() = 0;

    // Returns one handle to the provision (a barrier sweep); a
    // bookkeeping defect — an out-of-provision or a doubly released
    // handle — is loud, never serviced.
    virtual void release(EventHandle e) = 0;

    // Joins ONE handle's mint — blocks the calling (engine) thread
    // until the event recorded for this handle completed on its
    // lane's stream, throwing the lane's fault text when the work
    // under it failed. THE BATCH-GRANULAR BARRIER: the close joins the
    // PLAN's OWN terminal event, never the lane's whole stream — the
    // successor plan's already-fed prefix sits behind the event in
    // stream order and cannot delay the join. An async failure's text
    // names the device; the executor wraps it with the census.
    virtual void join(EventHandle e) = 0;

    // Raises the provision to `new_provision` handles, never lowers it
    // (a smaller ask is a no-op). The engine calls it whenever the slot
    // space grows, engine thread only; leases in flight survive.
    virtual void extend(std::size_t /*new_provision*/)
    {
        throw std::runtime_error(
            "event pool: extending the provision is unsupported by this "
            "pool");
    }
};

} // namespace nnhaul
