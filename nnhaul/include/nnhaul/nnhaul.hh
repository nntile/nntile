/*! @copyright (c) 2026-present Skolkovo Institute of Science and
 *                              Technology (Skoltech), Russia. All rights reserved.
 *
 * NNHaul is a task-based dynamic execution engine over N memory nodes:
 * a virtual planner builds one plan per batch from a drained snapshot,
 * and a literal executor issues exactly the planned operations on the
 * lanes of the node inventory.
 *
 * @file include/nnhaul/nnhaul.hh
 * Public API: handles, codelets, task insertion, host acquires, and
 * runtime init/shutdown. Vendor-free: the CUDA accessors of a running
 * codelet live in nnhaul/cuda.hh.
 *
 * @version 2.0.0
 * */

// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>

#include <nnhaul/defs.h>
#include <nnhaul/simulate.hh>
#include <nnhaul/profile.hh>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <vector>

//! @namespace nnhaul
/*! NNHaul: a multi-device rolling runtime for task-based execution.
 * */
namespace nnhaul
{

/*! Access mode a task declares for one of its buffers.
 * */
enum class Access
{
    Read,     //!< Task only reads the buffer's current version.
    Write,    //!< Task produces the next version (reads nothing).
    ReadWrite //!< Task reads the current version, then produces the
              //!< next one in the same buffer.
};

/*! Compute kind of a worker or task — a DIAGNOSTIC label only.
 *
 * CPU kernels are first-class TILE_OPs on the host node's execution
 * lane; a multi-implementation codelet's TILE_OP node selects the body
 * that runs (host node -> the CPU body, a device node -> the body bound
 * for that node's kind). The kind never gates execution; it labels task
 * views and worker diagnostics.
 * */
enum class Kind
{
    Cpu,   //!< The host node's body class.
    Cuda,  //!< A CUDA device node's body class.
    Other  //!< A further kind; TaskView::kind_name carries its name.
};

//! The two built-in kind names, as the codelet API and kind_of() spell
//! them. Any further kind is named by its WorkerSpec::kind.
inline constexpr char kind_cpu[] = "cpu";
inline constexpr char kind_cuda[] = "cuda";

/*! Memory-node identifier: devices 0..k-1, host k. The device nodes are
 * the WorkerSpecs' devices, the specs in the order given (see init):
 * kind_of() says which kind a node is, and the ordinal a node names
 * within its kind is the kind's to choose. Public because the planner
 * interface names nodes. */
using NodeId = std::uint8_t;

/*! Worker identifier. A WorkerId IS a NodeId by identity: valid ids at submit are 0..k — devices 0..k-1, host k. */
using WorkerId = int;
inline constexpr WorkerId worker_unspecified = -1; //!< "No worker".
inline constexpr WorkerId cuda_worker = 0; //!< Device node 0.

class Handle;
class Codelet;
class Acquired;
struct HandleImpl;

/*! One named buffer use inside an insert() call: the handle plus the
 * access mode the submitted task declares for it.
 * */
struct BufferUse
{
    Handle *handle; //!< The data handle.
    Access access;  //!< How the task uses it.
};

/*! Runtime error: bad API use, dead handles, cap violations, or a
 * failed runtime component (transfer, launch).
 * */
class Error : public std::runtime_error
{
  public:
    /*! Wraps a human-readable message. */
    explicit Error(std::string const &message)
        : std::runtime_error(message)
    {
    }
};

/*! A device buffer handed to a codelet kernel.
 *
 * Kernel bodies receive an array of Buffer pointers and cast each to
 * their element type via get_ptr<T>() or get_chunk_ptr<T>(i).
 * capacity() is what the pool carved; nbytes() is the payload the
 * handle owns.
 *
 * Every handle's tile decomposes, by the one chunk class, into
 * chunk_count() whole-class blocks: n = ceil(nbytes /
 * chunk_class_bytes()), every block exactly the class, the last block's
 * logical payload possibly shorter (the intra-chunk tail — wasted
 * bytes inside a full class block). get_ptr<T>() works
 * exactly when chunk_count() == 1 (a tile at or below the class) — it
 * throws on a multi-chunk buffer so a kernel can never silently read
 * the first chunk as if it were the whole tile; get_chunk_ptr<T>(i)
 * returns chunk i and chunk_bytes(i) its logical payload.
 * */
struct Buffer
{
    /*! Typed view of the buffer's device memory (single-chunk tiles
     * only: chunk_count() == 1). */
    template <class T> T *get_ptr() const
    {
        if (chunk_count_ > 1)
        {
            throw Error("get_ptr on a chunked buffer: use get_chunk_ptr");
        }
        return static_cast<T *>(ptr_);
    }

    /*! Typed view of chunk i's device memory (chunk 0 is the whole
     * tile for a single-chunk buffer). */
    template <class T> T *get_chunk_ptr(std::size_t i) const
    {
        if (i >= chunk_count_)
        {
            throw Error("chunk index out of range");
        }
        return static_cast<T *>(
            chunk_ptrs_ != nullptr ? chunk_ptrs_[i] : ptr_);
    }

    /*! True when the runtime holds a current host-node replica of
     * this buffer's tile chunk (the binding table's host segment;
     * single-chunk buffers, which is everything a codelet can address
     * with one pointer). Present means actual: a codelet may read it
     * on the host with no D2H and no stream synchronization. */
    bool has_host_copy() const { return host_ptr_ != nullptr; }
    /*! The host replica as a typed pointer (valid only with
     * has_host_copy()). */
    template <class T> T const *get_host_ptr() const
    {
        if (host_ptr_ == nullptr)
        {
            throw Error("get_host_ptr without a host copy");
        }
        return static_cast<T const *>(host_ptr_);
    }

    /*! Bytes the pool carved (sum over chunks). */
    std::size_t capacity() const { return capacity_; }
    /*! Bytes the handle owns (the logical payload size). */
    std::size_t nbytes() const { return nbytes_; }
    /*! Number of chunks: ceil(nbytes / chunk_class_bytes()), at least 1
     * for a nonzero tile. */
    std::size_t chunk_count() const { return chunk_count_; }
    /*! Logical payload bytes of chunk i: the full chunk class, except
     * the last chunk's payload, which may be shorter (the
     * intra-chunk tail). */
    std::size_t chunk_bytes(std::size_t i) const
    {
        if (i >= chunk_count_)
        {
            throw Error("chunk index out of range");
        }
        if (chunk_bytes_ == 0)
        {
            return nbytes_; // single-chunk: one exact-size chunk
        }
        std::size_t const off = i * chunk_bytes_;
        return nbytes_ - off < chunk_bytes_ ? nbytes_ - off : chunk_bytes_;
    }

    /*! The contiguous-chain fact (carried as engine surface): true when
     * the tile's whole chunk chain sits at consecutive class-stride
     * addresses — the chain IS one flat classic buffer (trivially
     * true at one chunk). Pointer adjacency is checked, never chunk-id
     * arithmetic, so the fact holds however the pool carved the
     * arena. O(chunks), one compare each; a kernel taking a plain
     * pointer over the whole tile may do so exactly when this holds
     * (the classic call on chunk 0's pointer is then bitwise the
     * chunked execution, no byte staged). */
    bool chain_contiguous() const
    {
        if (chunk_count_ <= 1)
        {
            return true;
        }
        void const *const *ptrs =
            chunk_ptrs_ != nullptr ? chunk_ptrs_ : nullptr;
        if (ptrs == nullptr)
        {
            return false; // no per-chunk table: never claim the fact
        }
        unsigned char const *base =
            static_cast<unsigned char const *>(ptrs[0]);
        std::size_t const cls = chunk_bytes(0);
        for (std::size_t i = 1; i < chunk_count_; ++i)
        {
            if (static_cast<unsigned char const *>(ptrs[i]) !=
                base + i * cls)
            {
                return false;
            }
        }
        return true;
    }

    // Internal: runtime implementation detail (opaque outside src/).
    void *ptr_ = nullptr;  // chunk 0's block (the whole tile when
                           // chunk_count() == 1)
    std::size_t capacity_ = 0; // sum of the chunk block capacities
    std::size_t nbytes_ = 0;
    // Internal: chunk table snapshot filled by the worker at launch
    // (null for single-chunk buffers — ptr_ is the one chunk).
    void *const *chunk_ptrs_ = nullptr;
    std::size_t chunk_count_ = 1;
    std::size_t chunk_bytes_ = 0; // 0 = single exact-size chunk
    // Internal: the current host-node replica (single-chunk buffers
    // only); null when there is none.
    void const *host_ptr_ = nullptr;
};

/*! A codelet: a named task type carrying its kernel bodies.
 *
 * A Codelet object outlives every task inserted with it (register it
 * once next to your other statics, like any codelet). The constructor's
 * two bodies are the host and the CUDA implementations of ONE task
 * symbol, and the TILE_OP's node selects the body that runs: the host
 * node dispatches cpu_, a device node the body bound for that node's
 * kind (cuda_ on a CUDA node).
 *
 * A codelet SUPPORTS a kind, and it may carry a BODY for it; the two
 * are not the same fact. Support is what plans are checked against in a
 * simulated runtime, so a codelet that declares "cuda" without a body
 * plans and simulates exactly as one that has it. A body is what
 * execution needs: in an executing runtime, a task on a node whose kind
 * the codelet supports but has no body for is the check-time fault
 * task-not-runnable, raised before anything is issued. The constructor
 * binds a body, and thereby declares the kind, for each non-null
 * kernel; declare_kind() declares a kind without a body, for a build
 * that plans for a kind whose bodies it does not contain. A codelet
 * that supports no kind the inventory has is runnable nowhere.
 *
 * The scalar-argument blob (cl_args) of a task is a REGISTRATION-TIME
 * fact: it is copied at submit and travels with the task symbol;
 * a workload whose scalars vary per op must either multiply task
 * symbols (one Codelet each) or route the varying values through
 * operand chunk bytes as planned data.
 * */
class Codelet
{
  public:
    /*! Kernel body: receives the buffer array and the cl_args copy.
     * Must not throw. Runs on the node's execution lane inside the
     * codelet window, with cuda_stream()/cublas_handle() (declared in
     * nnhaul/cuda.hh) and device_index() naming the RUNNING node. */
    using Kernel = void (*)(void **buffers, void *cl_args) noexcept;
    /*! Footprint key function: hashes cl_args into the diagnostic
     * history key. May be null. */
    using FootprintFn = std::uint64_t (*)(
        void const *cl_args, std::size_t cl_arg_size) noexcept;

    /*! Registers the codelet and assigns its identity id. */
    Codelet(std::string name, Kernel cpu, Kernel cuda,
        FootprintFn footprint);

    Codelet(Codelet const &) = delete;
    Codelet &operator=(Codelet const &) = delete;

    /*! Unique id assigned at construction (the task symbol's TaskId
     * and a footprint key input). */
    std::uint32_t id() const;
    /*! True when a CUDA kernel body is bound (executes on CUDA nodes;
     * the kind "cuda" is declared). */
    bool has_cuda() const;
    /*! True when a CPU kernel body is bound (executes on the host
     * node's lane; the kind "cpu" is declared). */
    bool has_cpu() const;
    /*! Declares support for a kind without binding a body: the codelet
     * is runnable in plans on the nodes of that kind. The kind is
     * spelled as kind_of() spells it ("cpu", "cuda", or a further
     * kind's name). Declaring twice changes nothing. Declare before
     * the first insert() of a task of this codelet: a task symbol takes
     * its runnable-node set when it is first seen, from the kinds it
     * supports in a simulated runtime and from the bodies bound in an
     * executing one, and every plan is checked against that set. */
    void declare_kind(const char *kind);
    /*! Binds the body that executes on the kind's nodes, and declares
     * the kind. For "cpu" and "cuda" this is the constructor's slot; a
     * null body unbinds, and the declaration stays. Bind before the
     * first insert() of a task of this codelet: a task symbol takes its
     * runnable-node set when it is first seen (see declare_kind). In an
     * executing runtime a task symbol's registration on a node is final,
     * with the body bound at it or with none, so from the codelet's
     * first registration on a node of a kind until nnhaul::shutdown(),
     * set_body() for that kind is a loud nnhaul::Error (other kinds stay
     * free). A simulated runtime keeps no body: there set_body() is
     * never refused. */
    void set_body(const char *kind, Kernel body);
    /*! True when the codelet is runnable in plans on the kind's nodes:
     * the kind is declared, or a body is bound for it. */
    bool supports_kind(const char *kind) const;
    /*! True when a body is bound for the kind, so a task of this
     * codelet can execute on the kind's nodes. */
    bool has_body(const char *kind) const;
    /*! The codelet's diagnostic name. */
    std::string const &name() const;

    // Internal: runtime implementation detail (opaque outside src/).
    std::string name_;
    Kernel cpu_ = nullptr;
    Kernel cuda_ = nullptr;
    FootprintFn footprint_ = nullptr;
    std::uint32_t id_ = 0;
};

/*! RAII pin of a handle's host-node bytes, returned by acquire().
 *
 * Valid only on the acquiring thread; the destructor unpins the bytes
 * and, for Write/ReadWrite acquires, publishes the new version (the
 * tile's host-node binding is the actual one; the next plan re-seeds
 * from it).
 * */
class Acquired
{
  public:
    /*! Takes ownership of an implementation pin (internal). */
    Acquired(Acquired &&other) noexcept;
    Acquired &operator=(Acquired &&) = delete;
    /*! Unpins the host bytes and retires the host write, if any. */
    ~Acquired();

    /*! Typed view of the pinned host bytes. */
    template <class T> T *get_ptr() const { return static_cast<T *>(ptr_); }

    /*! Raw host pointer to the acquired bytes. */
    void *get() const;

    // Internal: runtime implementation detail.
    Acquired(void *impl, void *ptr, std::uint64_t generation = 0);

    // HandleImpl (opaque here); the destructor unpins the host-node
    // bytes and wakes the engine.
    void *impl_ = nullptr;
    void *ptr_ = nullptr;
    std::uint64_t generation_ = 0;
};

/*! A data handle: one logical buffer (tile) of nbytes bytes.
 *
 * A tile's residency is the BINDING TABLE's business (one binding per
 * node the tile's chunks occupy); the handle carries only the
 * tile-side facts — nbytes, its chunk count, its diagnostic name.
 * The runtime moves a tile's chunks node to node as planned COPYs;
 * the user only sees versions (every Write bumps the version by one
 * at the dataflow level). Handles are not copyable and must outlive
 * wait() of the work that uses them.
 *
 * Requirement: an Acquired MUST be destroyed before the Handle it came
 * from. ~Handle requires the handle's pins to be zero; otherwise it
 * records the runtime error and aborts the run (an Acquired would
 * otherwise use freed handle state).
 *
 * ONE CHUNK CLASS: every tile decomposes into n =
 * ceil(nbytes / chunk_class_bytes()) whole-class chunks of exactly the
 * runtime class initialized from NNHAUL_CHUNK_SIZE_MB — no second class and no
 * tail chunk of any other size; the last chunk's remainder is the
 * intra-chunk tail, wasted bytes inside a full class block. There is no per-handle chunk geometry.
 * */
class Handle
{
  public:
    /*! Creates a handle of nbytes bytes (nonzero). Needs no runtime;
     * the handle registers itself if init() already ran. */
    explicit Handle(std::size_t nbytes);
    /*! Creates a handle of nbytes bytes. The declared chunk_bytes is
     * ACCEPTED FOR SOURCE COMPATIBILITY and IGNORED: the one chunk
     * class rule fixes every tile's decomposition at
     * ceil(nbytes / chunk_class_bytes()). Needs no runtime. */
    Handle(std::size_t nbytes, std::size_t chunk_bytes);
    Handle(Handle const &) = delete;
    Handle &operator=(Handle const &) = delete;
    /*! Marks the tile dead. If a pending or unjoined task still names
     * it, the destructor closes and joins that work before the handle
     * dies; otherwise the bindings retire at the next close. */
    ~Handle();

    /*! Sets the diagnostic name (logs, error messages). */
    void set_name(std::string name);
    /*! The diagnostic name. */
    std::string const &name() const;
    /*! The logical payload size in bytes. */
    std::size_t nbytes() const;

    /*! Host access to the current bytes: Read pins the tile's
     * host-node bytes (moving them there first if only a device
     * holds the actual version); Write/ReadWrite hand the host bytes
     * out for a host-side rewrite that becomes the tile's actual
     * version. Blocks until consistent. */
    Acquired acquire(Access access);

    /*! Mark dead and order the drop of the handle's bindings after
     * every task already submitted. The handle must stay alive until
     * wait() joins the marker. */
    void invalidate();

    // Internal: runtime implementation detail (opaque outside src/).
    HandleImpl *impl_ = nullptr;
};

/*! The ONE chunk class: a RUNTIME constant and a
 * power of two, initialized by nnhaul from the NNHAUL_CHUNK_SIZE_MB
 * environment variable (default from <nnhaul/defs.h>). Every tile decomposes as
 * ceil(nbytes / chunk_class_bytes()) whole-class chunks — every chunk
 * exactly the class, the last chunk's logical payload possibly
 * shorter (the intra-chunk tail, wasted bytes inside the block;
 * there is no tail chunk of any other size) — so there is no
 * chunk-size policy to query. The kernels' chunk-index divmod lowers
 * to shift/mask on exactly this constant. The retired chunk-policy
 * knobs (NNHAUL_CHUNK_SIZES / NNHAUL_CHUNK_POLICY /
 * NNHAUL_CHUNK_MIN_COUNT) warn once and are ignored. (NNHAUL_CHUNK_TILES
 * is NOT one of them: it was never an engine knob — it is NNTile's
 * chunked-TILE allocation gate and is honored there.)
 * */

/*! Submits one task: the codelet, its buffer uses, and the cl_args
 * blob (copied synchronously — the task's registration-time fact; the
 * caller may free it on return).
 *
 * Tasks must arrive in a topological order of the data flow — the
 * submitted order is carried verbatim into the plan's queue, the whole
 * dependency input; cross-node dataflow arrives as explicit planned
 * COPYs the fold verifies.
 *
 * The worker id IS a node id: an EXPLICIT id must
 * name a node of the inventory, 0..k (devices 0..k-1, host k), else
 * the caller-defect "unknown worker id" error. worker_unspecified
 * resolves as follows — the default node of the first kind, in the
 * order cuda, cpu, then the further kinds as declared, that the codelet
 * supports and that has a node in the inventory (a codelet with a CUDA
 * body or a declared cuda kind resolves to the set_default_cuda_worker
 * default, device node 0 absent the setter; a CPU-only codelet to the
 * host node) — evaluated once at submit and recorded with the task; a
 * codelet that supports no kind the inventory has has no runnable node
 * and is a loud caller defect here. Assigning a
 * codelet to a node where it cannot run is NOT rejected here — that
 * is the checker's task-not-runnable, with the census that fault
 * owns. Insert never censuses: submission is fast
 * bookkeeping onto the pending chain; nothing launches, nothing
 * decides.
 *
 * The sim flag is retired: the reactive replay queue it selected is
 * deleted machinery (the plan checker's own check is the authority),
 * and insert(sim=true) fails loudly.
 * */
void insert(Codelet &codelet,
    std::initializer_list<BufferUse> buffers,
    void const *cl_args,
    std::size_t cl_arg_size,
    WorkerId worker = worker_unspecified,
    bool sim = false);

/*! The RUNNING node's preallocated contiguous device WORKSPACE
 * (in-codelet only). One buffer of NNHAUL_WORKSPACE_MB (default
 * 1024) per device, allocated at init OUTSIDE the chunk pools and
 * owned by the engine. Codelets that need one contiguous
 * address range for a multi-chunk operand (notably GEMM) copy their
 * chunks in, work on the workspace, and copy back.
 * `workspace_bytes()` is the buffer's size; a body that needs more is
 * a caller defect (loud, no fallback). */
void *workspace_ptr();
std::size_t workspace_bytes();

/*! The engine's workspace REGION, readable outside a codelet as well.
 * Embedders that own the GEMM staging workspace (nntile under
 * NNHaul) borrow this one buffer instead of reserving a
 * second, so the engine and the kernels share ONE workspace. Returns
 * false when no runtime/workspace is initialized. */
bool workspace_region(void **base, std::size_t *bytes);

/*! The CUDA device ordinal of the RUNNING codelet's node
 * (in-codelet only). */
int device_index();

/*! The HOST node's worker id: k, the node count minus one (devices
 * 0..k-1, host k). Loud nnhaul::Error before init — k is runtime
 * inventory truth. */
WorkerId host_worker();

/*! Sets the default node for device-class resolution — the node a
 * worker_unspecified submit of a CUDA-body codelet resolves to
 * (the default device node). MUST name a CUDA device node, else a loud
 * nnhaul::Error. */
void set_default_cuda_worker(WorkerId id);
/*! Sets the default node for CPU-body resolution. MUST name the HOST
 * node (host_worker()) by default, else a loud nnhaul::Error. */
void set_default_cpu_worker(WorkerId id);

/*! Sets the default node of a kind: the node a worker_unspecified
 * submit of a codelet whose first supported kind with a node here is
 * this kind resolves to. `id` must name a node of the kind ("cuda" is
 * set_default_cuda_worker's node, "cpu" the host node, a further kind
 * one of its nodes; without a setter state the kind's lowest node is
 * the default). Loud nnhaul::Error before init, for an unknown kind
 * and for a node of another kind. */
void set_default_worker(const char *kind, WorkerId id);

/*! The kind of one node of the initialized runtime, spelled as the
 * codelet API spells it: "cuda" for a CUDA device node, "cpu" for the
 * host node, the kind's own name for a further kind. The pointer stays
 * valid until shutdown(). Loud nnhaul::Error before init and for an id
 * that names no node. */
const char *kind_of(WorkerId node);

/*! True for a device node — the nodes a compute worker owns, and the
 * only ones a worker hint in the NNTile layer may name. The host node
 * is not a compute node until the CPU worker exists, though CPU bodies
 * run on its lane. False before init and for an id that names no node:
 * a predicate, never a throw. */
bool is_compute_node(WorkerId node);

/*! The name of one node of the initialized runtime: a device node's
 * is the one the device kind's probe read from its driver (the GPU
 * model), else the name its WorkerSpec declared, else the kind's name;
 * the host node's is "host". Loud nnhaul::Error before init and for an
 * id that names no node. The pointer stays valid until shutdown(). */
const char *node_name(WorkerId id);

/*! The duration model's loading surface (the model is supplied by the user): sets D(T, N) — the
 * modeled duration in microseconds of the codelet's task symbol on the named
 * node. Writes the codelet wildcard entry `codelet=<name>@node=<n>` in
 * the process-global Profile; a measured exact `codelet=<name>;shapes=...`
 * entry still wins. Process-global (the Profile) and read-only once the
 * first plan closes
 * (loud after); loud on a foreign worker id. clear_profile() removes the
 * entry. An unmodeled entry has mean 0 and infinite rmse. */
void set_duration(Codelet const &codelet, WorkerId worker,
    double microsec);
/*! The duration model's channel half: R(A, B), the modeled transfer
 * rate in bytes per microsecond over the ordered pair's channel — one COPY's
 * modeled duration is occupied span / R(A, B) when a tile table is
 * supplied (the engine and PlanSimulator do), else the whole chunk class
 * divided by R(A, B). Process-global (the Profile) and
 * read-only once the first plan closes (loud after); loud on foreign
 * ids or an unordered inventory pair. */
void set_channel_rate(WorkerId a, WorkerId b, double bytes_per_us);

/*! The result of the end-of-sequence hint. `issued_seq` is the batch
 * just issued (0 when nothing was issued); `run_pending` is true
 * whenever a run was submitted. 0 alone is not a sentinel for
 * "nothing". */
struct GraphEnd
{
    /*! The batch just planned (issued in execute mode, simulated in
     * simulate-only mode); 0 when nothing was planned. */
    std::uint64_t issued_seq;
    /*! True only when a run was submitted for asynchronous execution;
     * always false in simulate-only mode (the plan completed at close). */
    bool run_pending;
};

/*! The END-OF-SEQUENCE HINT: the producer inserts it once, after the
 * last task of an iteration's graph (the trainer's run()), BEFORE the
 * next iteration is pushed. NNHaul then closes this batch — builds and
 * checks its plan and issues the literal execution — WITHOUT waiting,
 * so the next iteration's host work (graph compile) overlaps this
 * batch's device work. `wait()` remains the wholesale barrier; the
 * per-batch `join_predecessor()` joins the older of two in-flight
 * batches. Idempotent: with nothing pending it returns {0, false} when
 * no batch is in flight, and {0, true} when a previous batch is still
 * un-retired. */
GraphEnd signal_graph_end();
/*! Feature guard for embedders: defined when signal_graph_end() exists.
 * nntile calls it at the end of run() only under this macro, so the
 * same recorder compiles against older nnhaul revisions. */
#define NNHAUL_SIGNAL_GRAPH_END 1

/*! Joins the OLDEST un-retired batch (the predecessor of the newest),
 * making its device work complete and host-visible without joining the
 * newest batch. Returns its batch sequence number, or 0 when fewer
 * than two batches are un-retired (no-op). Completion is signaled by
 * the queue-close barriers over all lanes; no event is queried.
 * Throws the runtime error if the runtime failed meanwhile. */
std::uint64_t join_predecessor();

/*! Blocks until every submitted task and invalidate marker completed
 * (the queue closed, all lanes joined). Throws the runtime error if
 * the runtime failed meanwhile. */
void wait();

/*! Starts the runtime over the node inventory:
 * `ncuda` IS k — the number of device nodes — with `NNHAUL_DEVICES`
 * selecting WHICH k ordinals behind NodeIds 0..k-1 (a knob listing a
 * different count than k is a loud init error); `ncpu` is a
 * compatibility parameter (the host node exists exactly once) that
 * accepts exactly 0 or 1, else a loud init error. Under the memory
 * manager's policy every pool starts EMPTY at init and grows at
 * planning time only, through the two-phase ladder (tile-wise
 * allocation acts first, single chunks per event on fallback), until
 * its SOFT limit or the non-allocable flip (a failed single-chunk
 * allocation — allocations off permanently):
 * `cpu_cap_bytes` bounds the host pool under the precedence
 * NNHAUL_LIMIT_CPU_MEM > cpu_cap_bytes > 0 (unlimited), whole class
 * blocks only; `cuda_cap_bytes_each` bounds EVERY device pool under
 * the precedence NNHAUL_LIMIT_CUDA_MEM per device wins, else a
 * positive argument honored exactly, else 0 (unlimited), a sub-class
 * limit loud. The init order is select-and-probe, contexts,
 * peer-enable, pool limits (arenas and the host pool start empty —
 * NNHAUL_PREALLOC_*_MEM names an explicit head start), event
 * provisions, lanes, per-node workspaces and library handles, and the
 * binding table's N all-free segments; codelet registration happens
 * lazily at the first submit. The run phase never
 * allocates (growth is a compilation-phase act).
 *
 * `ncuda` must be at least 1: the engine always has a device lane
 * (host-only execution is not supported). `ncpu` is accepted as 0 or 1.
 *
 * The env knobs: NNHAUL_DEVICES (default ordinals
 * 0..ncuda-1 ascending), NNHAUL_LIMIT_CUDA_MEM (per-device arena SOFT
 * LIMIT MiB), NNHAUL_LIMIT_CPU_MEM (host pool SOFT LIMIT MiB),
 * NNHAUL_PREALLOC_CUDA_MEM / NNHAUL_PREALLOC_CPU_MEM (each side's
 * preallocation head start MiB, default none),
 * NNHAUL_WORKSPACE_MB (gather/scatter workspace, per device, default
 * 1024), NNHAUL_CUBLAS_WORKSPACE_MB (cuBLAS workspace, per device,
 * default 8), NNHAUL_EVENT_POOL (exact per-device event provision),
 * NNHAUL_CHUNK_SIZE_MB (the runtime chunk class, initialized on
 * first use). RETIRED — a set knob warns once and is ignored:
 * NNHAUL_PLAN_CHECK (one check, always full) and NNHAUL_BATCH_FENCE
 * (the fence is gone with the registry).
 *
 * This is the kept one-kind form of init(const Workers&): it starts
 * `Workers{{WorkerSpec{kind_cuda, ncuda, cuda_cap_bytes_each, ""}},
 * cpu_cap_bytes}`. */
void init(int ncpu,
    int ncuda,
    std::size_t cpu_cap_bytes,
    std::size_t cuda_cap_bytes_each);

/*! One kind's device nodes of a runtime: `count` device nodes of
 * `kind`, each with the arena soft ceiling `cap_bytes_each`. `kind` is
 * "cuda" or a kind registered with register_worker(), in-tree or loaded
 * through NNHAUL_WORKERS (nnhaul/worker.hh) — never "cpu", the host
 * node's own kind. A kind appears in one spec: its nodes are that
 * spec's count. */
struct WorkerSpec
{
    std::string kind;               //!< "cuda", or a registered kind; not "cpu".
    int count = 1;                  //!< The kind's device nodes: every one the kind has.
    std::size_t cap_bytes_each = 0; //!< 0 = unlimited; soft-limit precedence unchanged
    std::string name;               //!< A declared device name: what node_name() reports when the probe gave none
};

/*! The device nodes of a runtime: node 0..k-1 in the order of
 * `devices`, each spec's nodes consecutive; the host node is k. The
 * description covers ncpu = 0 of the kept init(): the host node exists
 * exactly once, and `host_cap_bytes` bounds its pool. */
struct Workers
{
    std::vector<WorkerSpec> devices;   //!< Device nodes 0..k-1 in this order; host is k
    std::size_t host_cap_bytes = 0;    //!< The host pool's soft ceiling; the new form describes ncpu = 0
};

/*! Starts the runtime over the inventory `workers` describes. Every
 * kind it names must be registered: the CUDA kind is, when the build
 * has it; a build without it refuses execute mode with "no device kind
 * is registered" and never falls back to simulation. The caps, the
 * knobs and the init order are the kept init()'s above, with
 * NNHAUL_LIMIT_CUDA_MEM bounding the pool of every kind.
 *
 * Loud, before any runtime exists, for a kind that is not registered;
 * for a malformed description — no device node, a count below 1, an
 * empty kind, a spec named "cpu", a kind named by two specs, or more
 * than 255 device nodes; for device nodes of two real
 * kinds (a kind flagged test_only may join the real one — at most one
 * real kind per runtime, until several real kinds share one); when a
 * real kind's spec does not come first (the host-mint family is the
 * kind of device node 0, and only that kind's lanes wait it natively);
 * and for NNHAUL_DEVICES over an inventory of several kinds (it selects
 * the devices of one kind). Two devices of different kinds get no
 * channel between them: their copies go through the host, until
 * several real kinds share a runtime. A lane waits the events of its
 * own kind. Whether a device of one kind takes a tile from a device of
 * another through the host is the receiving kind's to answer — a kind
 * that cannot refuses the wait loudly, never runs it out of order.
 * The CUDA kind cannot: besides such a transfer, it refuses any copy
 * of its own that would have to wait another kind's op, a host block
 * another kind's channel is still reading included. */
void init(const Workers &workers);

/*! Process-wide switch consulted by the NEXT init(): true makes init()
 * start the simulate-only runtime instead of probing CUDA. It is the
 * programmatic counterpart of NNHAUL_SIMULATE=1 and is what
 * torch_nntile.init_context(simulate=True) sets. Loud after a runtime
 * is initialized. */
void set_simulation_mode(bool enabled);

/*! Whether the next init() will start in simulate-only mode (the
 * setter above or NNHAUL_SIMULATE=1). */
bool simulation_requested();
/*! The programmatic request alone (no environment): the pre-pin value
 * a failed init restores. Not a user-facing mode query. */
bool simulation_mode_pinned();

/*! Starts a SIMULATE-ONLY runtime over a virtual node inventory of
 * `ncuda` device nodes plus the host: no CUDA probe, no contexts, no
 * peer enable, no arenas, no lanes, no event provisions, no
 * workspaces. `peer` is the k*k row-major directed device matrix (row
 * source, column destination; diagonal ignored); an EMPTY vector means
 * fully connected, the all-zero matrix means host-staged only.
 * Caps follow init()'s soft-limit precedence. Batch plans are built,
 * checked, derived and timed exactly as execute mode does; boundary
 * acquire/publish plans are derived and timed but not checked. Nothing
 * issues;
 * read the products with simulation_result(). acquire() returns a
 * zero-filled virtual host buffer (values are placeholders). An
 * unmodeled duration/rate has expected mean 0 and infinite rmse. */
void init_simulated(int ncuda,
    std::vector<std::uint8_t> const &peer = {},
    std::size_t cpu_cap_bytes = 0,
    std::size_t cuda_cap_bytes_each = 0);

/*! The same inventory for a simulate-only runtime: `Workers` names
 * the device nodes, their kinds, caps and names, and a kind it names
 * need not be registered — a simulated inventory needs names, not
 * backends. The description obeys init(const Workers&)'s rules for a
 * malformed one, refused the same way before any runtime exists.
 * Caps are the specs' (`host_cap_bytes` for the host). An
 * empty `peer` means fully connected WITHIN each kind and no channel
 * ACROSS kinds; a given one is the k*k matrix of all device nodes,
 * with its bits between devices of different kinds forced to 0. */
void init_simulated(const Workers &workers,
    std::vector<std::uint8_t> const &peer = {});

/*! True while a simulate-only runtime is initialized. */
bool is_simulated();

/*! The simulate-only run's products, returned by value. Empty in
 * execute mode (the execute diagnostic remains
 * ManagerStats::simulate_makespan). */
SimulationResult simulation_result();

/*! Barrier-then-join: the queue-close barriers on ALL lanes
 * (every device lane, the host worker's drain), then the host worker
 * stops, then resources release in reverse init order. A no-op when
 * the runtime is not running. */
void shutdown();

} // namespace nnhaul
