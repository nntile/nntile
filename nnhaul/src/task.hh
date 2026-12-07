/*! @copyright (c) 2026-present Skolkovo Institute of Science and
 *                              Technology (Skoltech), Russia. All rights reserved.
 *
 * NNHaul is a task-based dynamic execution engine over N memory nodes:
 * a virtual planner builds one plan per batch from a drained snapshot,
 * and a literal executor issues exactly the planned operations on the
 * lanes of the node inventory.
 *
 * @file src/task.hh
 * The task symbol and its registration facts: one Codelet IS one task
 * symbol whose two bodies are its two implementations; the
 * scalar-argument blob is copied at submit and is the task's
 * registration-time content; the resolved execution node is recorded
 * at submit. The pending chain — submission-order bookkeeping the
 * engine drains at close-and-plan — is unchanged.
 *
 * @version 2.0.0
 * */

// SPDX-License-Identifier: MIT

#pragma once

// Task + the executability plumbing + TaskArena + the pending chain
// under the chunk-graph engine: submission is BOOKKEEPING ONLY
// — insert() appends tasks in submit order, resolves
// the node once (recorded with the task), and nothing launches until
// the host asks the queue to move (wait(), a host acquire, or the
// signal_graph_end hint), which triggers close-and-plan: the whole
// pending chain becomes one batch, planned once from a drained
// snapshot, and executed as the plan's literal ops. What survives of
// the old queue is the submitter-side chain (append and take) and the
// arena's stable-address recycling.

#include "data.hh"
#include "nnhaul/nnhaul.hh"
#include "plan.hh"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <new>
#include <optional>
#include <vector>

namespace nnhaul
{

// ---- the task symbol's identity and its runnable nodes  ----

// The plan-time TaskId IS the codelet identity: the Codelet
// constructor assigns the dense id, and registration resolves identity
// -> executable per node — the body of the node's kind loaded or bound
// for that node, the CPU body the host node's executable. One task
// symbol, one body per kind it runs on.
inline TaskId task_id_of(Codelet const &codelet)
{
    return codelet.id();
}

// ---- the kinds a codelet runs on ----

// The body bound for a kind: the constructor's slot for "cpu" and
// "cuda", the set_body() body for a further kind; null when none is
// bound. Defined beside the codelets' kind table (src/api.cc).
Codelet::Kernel codelet_body(Codelet const &codelet,
    std::string const &kind);

// The kinds a codelet supports, in the order default_node_of() walks
// them: "cuda", then "cpu", then the further kinds in the order they
// were declared. A kind is in the list when has_body() or
// supports_kind() says so. Defined beside the kind table (src/api.cc).
std::vector<std::string> supported_kinds_of(Codelet const &codelet);

// The engine notes, at a task symbol's registration on a node, that the
// codelet is now registered on that kind (execute mode only): a lane
// keeps the body bound at that registration, so Codelet::set_body()
// refuses that kind from then on. Defined beside the kind table.
void note_codelet_registered(Codelet const &codelet,
    std::string const &kind);
// Forgets every note: a runtime has ended (or is starting).
void forget_codelet_registrations();

// What a plan's placement is checked against. A simulated runtime has
// no bodies to run: it checks the DECLARED kinds, so a build without a
// kind's bodies plans and times exactly as a build with them. An
// executing runtime needs the body: it checks the kinds that have one.
enum class Runnability
{
    Declared,
    Executable
};

// The runnable-node set of a codelet over the inventory under one
// rule — every device node whose kind the codelet is runnable on under
// the rule, and the host node when the codelet is runnable on "cpu".
// Ascending by NodeId, so the lowest runnable node is nodes.front().
// This is the fact the engine renders into the ExecutabilityTable at
// registration; a codelet that is runnable on no kind returns the
// empty set (every TILE_OP naming it is the check-time fault
// task-not-runnable).
inline std::vector<NodeId> runnable_nodes_of(Codelet const &codelet,
    NodeInventory const &inv, Runnability rule)
{
    bool (Codelet::*runnable_on)(const char *) const =
        rule == Runnability::Executable ? &Codelet::has_body
                                        : &Codelet::supports_kind;
    std::vector<NodeId> nodes;
    for (std::size_t d = 0; d < inv.device_count(); ++d)
    {
        if ((codelet.*runnable_on)(inv.kind_of(static_cast<NodeId>(d)).c_str()))
        {
            nodes.push_back(static_cast<NodeId>(d));
        }
    }
    if ((codelet.*runnable_on)(kind_cpu))
    {
        nodes.push_back(inv.host_id());
    }
    return nodes;
}

// The default node of each kind, as the engine's setter state fixes
// it: the CUDA kind's is set_default_cuda_worker's, the CPU kind's the
// host node, a further kind's whatever set_default_worker named for it
// (absent that, the kind's lowest node). The further kinds' table is
// the engine's own, borrowed with the mutex that guards it — an insert
// reads it without the runtime's lock, and only for a codelet that has
// neither a CUDA nor a CPU body.
struct KindDefaults
{
    NodeId cuda_node = 0;
    NodeId cpu_node = 0;
    std::map<std::string, NodeId> const *other = nullptr;
    std::mutex *other_mu = nullptr;
};

// The worker_unspecified default: the default node of the FIRST kind,
// in the walk order of supported_kinds_of(), that the codelet supports
// AND that has a node in the inventory. A pure function of (the
// codelet's kinds, the inventory, the setter state), evaluated ONCE at
// submit and recorded with the task. Nullopt when no kind the codelet
// supports has a node here: no runnable node exists to name, the
// caller defect insert reports loudly.
inline std::optional<NodeId> default_node_of(Codelet const &codelet,
    NodeInventory const &inv, KindDefaults const &defaults)
{
    // The walk's first two steps where the constructor's slots settle
    // them without the walk's table lookups. A bound CUDA body answers
    // at once. The CPU body answers at once only when the walk could
    // not reach a CUDA node first: with a CUDA node in the inventory
    // and no bound CUDA body, "cuda" may still be DECLARED — a build
    // without the bodies hands every NNTile codelet that shape — and
    // the walk's order puts it before "cpu".
    if (codelet.has_cuda() && inv.has_device_kind(kind_cuda))
    {
        return defaults.cuda_node;
    }
    if (codelet.has_cpu() && !inv.has_device_kind(kind_cuda))
    {
        return defaults.cpu_node;
    }
    for (std::string const &kind : supported_kinds_of(codelet))
    {
        if (kind == kind_cuda)
        {
            if (inv.has_device_kind(kind_cuda))
            {
                return defaults.cuda_node;
            }
            continue;
        }
        if (kind == kind_cpu)
        {
            return defaults.cpu_node; // the host node always exists
        }
        std::vector<NodeId> const nodes = inv.devices_of_kind(kind);
        if (nodes.empty())
        {
            continue;
        }
        std::lock_guard<std::mutex> const lock(*defaults.other_mu);
        auto const set = defaults.other->find(kind);
        return set != defaults.other->end() ? set->second : nodes.front();
    }
    return std::nullopt;
}

// ---- the submitted task and its registration facts ----

struct Task
{
    Task *prev = nullptr;
    Task *next = nullptr;

    Codelet *codelet = nullptr;

    // The resolved execution node, recorded at submit: evaluated once
    // at submit, recorded with the task, and carried into the plan like
    // any explicit assignment — an explicit WorkerId verbatim, or the
    // default. The lowering walk emits it as the TILE_OP's node field.
    NodeId node = 0;

    // nntile submits at most 12 buffers per task; a larger list falls
    // back to the heap (kept for API completeness, never exercised by
    // nntile).
    static constexpr std::size_t kInlineBufs = 12;
    struct Buf
    {
        Handle *handle = nullptr;
        Access access = Access::Read; // the declared access IS the plan's
                                      // access (no version counters
                                      // anywhere)
    };
    std::size_t nbufs = 0;
    Buf bufs_inline[kInlineBufs];
    std::vector<Buf> bufs_heap;

    Buf *bufs()
    {
        return nbufs <= kInlineBufs ? bufs_inline : bufs_heap.data();
    }
    Buf const *bufs() const
    {
        return nbufs <= kInlineBufs ? bufs_inline : bufs_heap.data();
    }

    // cl_args copy: 64 bytes inline, heap fallback. The submitter frees
    // its blob the moment insert() returns, so the copy is synchronous
    // — and the copy IS the task's registration-time fact: the
    // scalar arguments travel with the task symbol, so a workload
    // whose scalars vary per op must either multiply task symbols or
    // route the varying values through operand chunk bytes.
    static constexpr std::size_t kClSboBytes = 64;
    std::size_t cl_size = 0;
    bool cl_inline = true;
    alignas(std::max_align_t) unsigned char cl_sbo[kClSboBytes];
    std::vector<unsigned char> cl_heap;

    void store_cl(void const *args, std::size_t n)
    {
        cl_size = n;
        if (n == 0)
        {
            cl_inline = true;
            return;
        }
        if (n <= kClSboBytes)
        {
            cl_inline = true;
            std::memcpy(cl_sbo, args, n);
        }
        else
        {
            cl_inline = false;
            cl_heap.resize(n);
            std::memcpy(cl_heap.data(), args, n);
        }
    }

    void const *cl_data() const
    {
        if (cl_size == 0)
        {
            return nullptr;
        }
        return cl_inline ? static_cast<void const *>(cl_sbo)
                         : static_cast<void const *>(cl_heap.data());
    }

    void destroy_cl()
    {
        if (!cl_inline)
        {
            std::vector<unsigned char>().swap(cl_heap);
        }
        if (nbufs > kInlineBufs)
        {
            std::vector<Buf>().swap(bufs_heap);
        }
        cl_size = 0;
        cl_inline = true;
        nbufs = 0;
    }

    std::uint64_t submit_seq = 0;

    // Diagnostic history key (0-entropy when the codelet has no
    // footprint fn — footprint_of below fills it).
    std::uint64_t footprint = 0;

    // List membership, for O(1) invalidate-marker placement. linked:
    // the node is in the pending chain or the queue (cleared when the
    // node is unlinked/freed). pending: the node is still in the
    // submitter-side chain. Relaxed atomics: written under submit_mu
    // or rt_mu and read across the switch during marker placement.
    std::atomic<bool> linked{false};
    std::atomic<bool> pending{false};
};

// ---- the SeqTask conversion surface  ----

// One submitted task as the checker's task sequence sees it: the task
// symbol (the codelet identity) and its operand tiles with their
// accesses. The pending chain's submit order is the sequence's order.
inline SeqTask seq_task_of(Task const &task)
{
    SeqTask st;
    st.task = task_id_of(*task.codelet);
    st.operands.reserve(task.nbufs);
    for (std::size_t i = 0; i < task.nbufs; ++i)
    {
        Task::Buf const &buf = task.bufs()[i];
        st.operands.push_back(
            TileAccess{buf.handle->impl_->tile_id, buf.access});
    }
    return st;
}

// ---- the footprint key (folded here from the deleted
// ---- src/insert_common.hh; the cap message moves to api.cc) ----

// FNV-1a key over codelet id, kind label, and (footprint fn result or
// the per-buffer sizes) — the diagnostic history key shape the task
// views pin. One implementation so every path produces byte-identical
// keys for identical inputs.
inline void mix_bytes(std::uint64_t &hash, unsigned char byte)
{
    hash ^= byte;
    hash *= 1099511628211ull;
}

inline void mix_u32(std::uint64_t &hash, std::uint32_t value)
{
    for (int i = 0; i < 4; ++i)
    {
        mix_bytes(
            hash, static_cast<unsigned char>((value >> (8 * i)) & 0xffu));
    }
}

inline void mix_u64(std::uint64_t &hash, std::uint64_t value)
{
    for (int i = 0; i < 8; ++i)
    {
        mix_bytes(
            hash, static_cast<unsigned char>((value >> (8 * i)) & 0xffu));
    }
}

inline std::uint64_t footprint_of(Codelet &codelet, Task::Buf const *bufs,
    std::size_t nbufs, void const *cl_data, std::size_t cl_size)
{
    std::uint64_t hash = 14695981039346656037ull;
    mix_u32(hash, codelet.id());
    // The diagnostic kind label the key has always mixed (Cuda = 1);
    // value kept for key stability.
    // The kind the footprint mixes is the CONSTANT Kind::Cuda, never
    // the kind of a node: no profile key may depend on which kinds a
    // build or an inventory has.
    mix_u32(hash, static_cast<std::uint32_t>(Kind::Cuda));
    if (codelet.footprint_ != nullptr)
    {
        mix_u64(hash, codelet.footprint_(cl_data, cl_size));
    }
    else
    {
        for (std::size_t i = 0; i < nbufs; ++i)
        {
            mix_u64(hash, bufs[i].handle->impl_->nbytes);
        }
    }
    return hash;
}

// Chunked arena + free list. Allocation happens on the submitter
// thread under submit_mu; completed tasks return to the free list from
// the finish poll under rt_mu, so the free list has its own tiny
// mutex. A deque keeps every Task at a stable address.
class TaskArena
{
  public:
    Task *alloc()
    {
        {
            std::lock_guard<std::mutex> lock(free_mu_);
            if (free_head_ != nullptr)
            {
                Task *t = free_head_;
                free_head_ = t->next;
                t->~Task();
                new (t) Task();
                return t;
            }
        }
        chunk_.emplace_back();
        return &chunk_.back();
    }

    void free(Task *t)
    {
        t->destroy_cl();
        t->linked.store(false, std::memory_order_relaxed);
        t->pending.store(false, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lock(free_mu_);
        t->next = free_head_;
        free_head_ = t;
    }

  private:
    std::deque<Task> chunk_;
    Task *free_head_ = nullptr;
    std::mutex free_mu_;
};

// The submitter-side pending chain. insert() appends fully built
// tasks under submit_mu (the ONLY producer, the host thread);
// close-and-plan takes the whole chain (submit_mu) and the batch it
// becomes is planned and executed to completion before the chain can
// be read again — so the chain needs no second cursor set and no
// The submitter and the engine: one producer, one take.
struct TaskQueue
{
    std::atomic<Task *> pending_head_{nullptr}; // appended, not taken
    Task *pending_tail_ = nullptr;              // submit_mu only

    bool empty() const
    {
        return pending_head_.load(std::memory_order_relaxed) == nullptr;
    }

    bool has_pending() const
    {
        return pending_head_.load(std::memory_order_relaxed) != nullptr;
    }

    // Submitter side (submit_mu): splice a fully built task chain.
    void append_chain(Task *first, Task *last)
    {
        last->next = nullptr;
        first->prev = nullptr;
        for (Task *t = first; t != nullptr; t = t == last ? nullptr : t->next)
        {
            t->linked.store(true, std::memory_order_relaxed);
            t->pending.store(true, std::memory_order_relaxed);
        }
        if (pending_tail_ == nullptr)
        {
            pending_tail_ = last;
            pending_head_.store(first, std::memory_order_relaxed);
        }
        else
        {
            pending_tail_->next = first;
            first->prev = pending_tail_;
            pending_tail_ = last;
        }
    }

    // Engine side (submit_mu): take the whole submitted chain, in
    // submit order. The chain's internal prev/next links stay intact
    // for the walk; the queue is left empty.
    void take_pending(Task *&first, Task *&last)
    {
        first = pending_head_.load(std::memory_order_relaxed);
        last = pending_tail_;
        pending_head_.store(nullptr, std::memory_order_relaxed);
        pending_tail_ = nullptr;
    }
};

} // namespace nnhaul
