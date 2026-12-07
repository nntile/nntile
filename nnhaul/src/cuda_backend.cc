/*! @copyright (c) 2026-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *
 * NNHaul is a task-based dynamic execution engine. This file is the
 * CUDA device kind: the event provision's lease discipline, the
 * shared stream tail's ordering operations, the arena lane's addresses
 * and registration table, the two transfer channels' span-exact
 * copies, the pinned host memory, the per-node resources and the
 * launcher, and the init-time selection, probe, and enable — handed to
 * the engine through CudaWorkerBackend.
 *
 * @file src/cuda_backend.cc
 * The acts behind src/cuda_backend.hh: cudaEventRecord /
 * cudaStreamWaitEvent / cudaLaunchHostFunc / cudaStreamSynchronize
 * over one non-blocking stream per lane; the span-exact
 * cudaMemcpyAsync / cudaMemcpyPeerAsync (exactly the occupied span the
 * engine submitted); one cudaMalloc arena with stable chunk addresses;
 * per-(node, TaskId) registration; the vendor half of a running
 * codelet's thread-local state behind nnhaul::cuda_stream() and
 * nnhaul::cublas_handle(); and the init-time helpers — NNHAUL_DEVICES
 * selection with the device names, the cudaDeviceCanAccessPeer probe
 * (the run's only device introspection after the names), the contexts,
 * and the cudaDeviceEnablePeerAccess over them. Every failure is a
 * loud census, never serviced; no event or lane state is ever read.
 *
 * @version 2.0.0
 * */

// SPDX-License-Identifier: MIT

#include "clock.hh"
#include "cuda_backend.hh"
#include "engine.hh" // tls (the vendor-free half of the codelet state)

#include <nnhaul/cuda.hh>
#include <nnhaul/profile.hh>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace nnhaul
{

namespace
{

// Bind a device for the scope and restore the caller's device on every
// exit, including exceptions (RAII covers vector growth/OOM).
class CudaDeviceGuard
{
  public:
    explicit CudaDeviceGuard(int ordinal)
    {
        cudaError_t err = cudaGetDevice(&previous_);
        if (err == cudaSuccess)
        {
            err = cudaSetDevice(ordinal);
        }
        if (err != cudaSuccess)
        {
            throw std::runtime_error(
                "cuda backend: cannot bind device " +
                std::to_string(ordinal) + ": " +
                cudaGetErrorString(err));
        }
        active_ = true;
    }
    ~CudaDeviceGuard()
    {
        if (active_)
        {
            (void) cudaSetDevice(previous_);
        }
    }
    CudaDeviceGuard(CudaDeviceGuard const &) = delete;
    CudaDeviceGuard &operator=(CudaDeviceGuard const &) = delete;

  private:
    int previous_ = -1;
    bool active_ = false;
};

// A provision of zero is a configuration fault; validating before any
// resource exists keeps the failure clean (the host lane's same
// refusal). The rule itself is src/sizing.cc's.
std::size_t checked_provision(std::size_t n)
{
    if (n == 0)
    {
        throw std::runtime_error(
            "cuda event pool: a provision of zero is a configuration "
            "fault (sized as pow2ceil(2 * max_p m_p) "
            "floored at 1024, NNHAUL_EVENT_POOL overriding)");
    }
    return n;
}

// The vendor half of the RUNNING codelet's thread-local state; the
// engine's Tls is the vendor-free half. The launcher sets it around
// the body call; it is valid only inside the codelet window, and the
// public vendor accessors below read it.
struct CudaTls
{
    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;
};

thread_local CudaTls g_cuda_tls;

std::vector<int> ordinals_of(std::vector<DeviceSpec> const &devices)
{
    std::vector<int> ordinals;
    ordinals.reserve(devices.size());
    for (DeviceSpec const &device : devices)
    {
        ordinals.push_back(device.ordinal);
    }
    return ordinals;
}

} // namespace

// ---- the public vendor accessors (nnhaul/cuda.hh) ----

cudaStream_t cuda_stream()
{
    if (!tls.in_kernel || g_cuda_tls.stream == nullptr)
    {
        throw Error("nnhaul::cuda_stream is only valid inside a CUDA codelet");
    }
    return g_cuda_tls.stream;
}

cublasHandle_t cublas_handle()
{
    if (!tls.in_kernel || g_cuda_tls.cublas == nullptr)
    {
        throw Error(
            "nnhaul::cublas_handle is only valid inside a CUDA codelet");
    }
    return g_cuda_tls.cublas;
}

// ---- CudaEventPool  ----

CudaEventPool::CudaEventPool(int ordinal, std::size_t provision)
    : ordinal_(ordinal),
      provision_(checked_provision(provision)),
      events_(provision_, cudaEvent_t{}),
      used_((provision_ + 63u) / 64u, 0u)
{
    CudaDeviceGuard const guard(ordinal_);
    for (std::size_t i = 0; i < provision_; ++i)
    {
        // cudaEventDisableTiming — no timing is ever read; the
        // events exist to be recorded and waited, nothing else.
        cudaError_t err =
            cudaEventCreateWithFlags(&events_[i], cudaEventDisableTiming);
        if (err != cudaSuccess)
        {
            for (std::size_t j = 0; j < i; ++j)
            {
                (void) cudaEventDestroy(events_[j]);
                events_[j] = nullptr;
            }
            throw std::runtime_error(
                "cuda event pool: cudaEventCreateWithFlags(#" +
                std::to_string(i) + " of the provision " +
                std::to_string(provision_) + ") on device " +
                std::to_string(ordinal_) + " failed: " +
                cudaGetErrorString(err));
        }
    }
}

CudaEventPool::~CudaEventPool()
{
    // Destruction belongs after the barriers; failures are
    // diagnostics, a destructor never throws.
    (void)cudaSetDevice(ordinal_);
    for (std::size_t i = 0; i < provision_; ++i)
    {
        if (cudaEventDestroy(events_[i]) != cudaSuccess)
        {
            std::fprintf(stderr,
                "[nnhaul] cuda event pool: cudaEventDestroy(#%zu of "
                "device %d) failed at shutdown\n",
                i, ordinal_);
        }
    }
}

void CudaEventPool::extend(std::size_t new_provision)
{
    if (new_provision <= provision_)
    {
        return; // the provision is a monotone floor
    }
    // The new events are created into a TEMP first: a failure mid-way
    // destroys them and leaves the pool exactly as it was — provision_,
    // events_, and the leased bitmap all untouched — so a retry of the
    // same extend re-creates the full additional set (nothing
    // half-committed, no null event ever leasable).
    // Events belong to the pool's device context, not to whatever
    // device happened to be current when the plan grew the provision.
    CudaDeviceGuard const guard(ordinal_);
    std::vector<cudaEvent_t> fresh(new_provision - provision_);
    for (std::size_t i = 0; i < fresh.size(); ++i)
    {
        cudaError_t err =
            cudaEventCreateWithFlags(&fresh[i], cudaEventDisableTiming);
        if (err != cudaSuccess)
        {
            for (cudaEvent_t e : fresh)
            {
                if (e != nullptr)
                {
                    cudaEventDestroy(e);
                }
            }
            throw std::runtime_error(
                "cuda event pool: extend's cudaEventCreateWithFlags(#" +
                std::to_string(provision_ + i) + ") on device " +
                std::to_string(ordinal_) + " failed: " +
                cudaGetErrorString(err));
        }
    }
    std::lock_guard<std::mutex> lock(events_mu_);
    // The leased bitmap RESIZES, never resets: leases from plans still
    // in flight (the pipelined depth-2 shape — a plan's mints live in
    // the registry until ITS close sweeps them) must survive the
    // growth commit. The old words keep their bits (acquire never sets
    // a bit beyond the provision it knew); the new words start empty.
    events_.reserve(new_provision);
    provision_ = new_provision;
    for (cudaEvent_t e : fresh)
    {
        events_.push_back(e);
    }
    used_.resize((provision_ + 63u) / 64u, 0u);
}

EventHandle CudaEventPool::acquire()
{
    for (std::size_t w = 0; w < used_.size(); ++w)
    {
        std::size_t const wi = (hint_ + w) % used_.size();
        // The word's VALID bits: the provision's tail word carries
        // bits past the provision that no handle names.
        std::uint64_t const valid =
            (wi + 1u == used_.size() && provision_ % 64u != 0u)
                ? ((std::uint64_t{1} << (provision_ % 64u)) - 1u)
                : ~std::uint64_t{0};
        std::uint64_t const free_bits = ~used_[wi] & valid;
        if (free_bits == 0)
        {
            continue;
        }
        std::size_t b = 0;
        while ((free_bits & (std::uint64_t{1} << b)) == 0)
        {
            ++b;
        }
        used_[wi] |= std::uint64_t{1} << b;
        ++used_count_;
        hint_ = wi;
        return static_cast<EventHandle>(wi * 64u + b);
    }
    // Exhaustion is a configuration fault, loud with a census naming
    // the provision and how it is sized.
    throw std::runtime_error(
        "cuda event pool (device " + std::to_string(ordinal_) +
        ") exhausted: configuration fault — provision " +
        std::to_string(provision_) + " handles, " +
        std::to_string(used_count_) + " leased; the provision is sized "
        "as pow2ceil(2 * max_p m_p) floored at 1024, with "
        "NNHAUL_EVENT_POOL overriding — a deployment whose queues can "
        "reach the displacement ceiling (outstanding <= C_total * (1 + "
        "L)) must raise NNHAUL_EVENT_POOL to it at init");
}

void CudaEventPool::release(EventHandle e)
{
    std::size_t const at = static_cast<std::size_t>(e);
    if (at >= provision_)
    {
        throw std::runtime_error(
            "cuda event pool (device " + std::to_string(ordinal_) +
            "): release of event " + std::to_string(e) +
            " outside the provision " + std::to_string(provision_) +
            " — a bookkeeping defect");
    }
    std::uint64_t const bit = std::uint64_t{1} << (at % 64u);
    if ((used_[at / 64u] & bit) == 0)
    {
        throw std::runtime_error(
            "cuda event pool (device " + std::to_string(ordinal_) +
            "): release of the unleased event " + std::to_string(e) +
            " — a bookkeeping defect (a double release)");
    }
    used_[at / 64u] &= ~bit;
    --used_count_;
}

cudaEvent_t CudaEventPool::raw(EventHandle e) const
{
    // Under events_mu_: the host worker's record twin reads here
    // cross-thread, and extend() (the engine's growth commit) appends
    // to events_ under the same guard.
    std::lock_guard<std::mutex> lock(events_mu_);
    if (static_cast<std::size_t>(e) >= provision_)
    {
        // A submission error refused at enqueue, never a silent skip.
        throw std::runtime_error(
            "cuda event pool (device " + std::to_string(ordinal_) +
            "): event " + std::to_string(e) + " outside the provision " +
            std::to_string(provision_) + " — refused at submission");
    }
    return events_[e];
}

// ---- CudaLaneOps  ----

//! One lane's profiling consumer: a fixed ring of
//! cudaEventDisableTiming completion events, filled by the submission
//! thread and drained by a dedicated thread. The consumer blocks on each
//! event and reads the HOST steady clock when it observes completion;
//! the delta from the previous completion is the approximate duration.
//! No timing-enabled event or cudaEventElapsedTime is used.
class CudaProfilePump
{
  public:
    CudaProfilePump(int ordinal, cudaStream_t stream):
        ordinal_(ordinal), stream_(stream)
    {
        CudaDeviceGuard const guard(ordinal_);
        constexpr std::size_t kCap = 4096;
        slots_.resize(kCap);
        free_.reserve(kCap);
        for (std::size_t i = 0; i < kCap; ++i)
        {
            cudaError_t err = cudaEventCreateWithFlags(&slots_[i].event,
                cudaEventDisableTiming);
            if (err != cudaSuccess)
            {
                for (std::size_t j = 0; j < i; ++j)
                {
                    (void) cudaEventDestroy(slots_[j].event);
                }
                throw std::runtime_error(
                    "cuda profile pump (device " +
                    std::to_string(ordinal_) +
                    "): cudaEventCreateWithFlags failed: " +
                    cudaGetErrorString(err));
            }
            free_.push_back(i);
        }
        // Reverse so acquisition walks memory forward (diagnostics only).
        std::reverse(free_.begin(), free_.end());
        try
        {
            thread_ = std::thread([this] {
                try
                {
                    run_();
                }
                catch (...)
                {
                    std::lock_guard<std::mutex> lock(mu_);
                    stop_ = true;
                    cv_.notify_all();
                }
            });
        }
        catch (...)
        {
            for (Slot &s : slots_)
            {
                (void) cudaEventDestroy(s.event);
            }
            throw;
        }
    }

    ~CudaProfilePump()
    {
        {
            std::lock_guard<std::mutex> lock(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        if (thread_.joinable())
        {
            thread_.join();
        }
        (void) cudaSetDevice(ordinal_);
        for (Slot &s : slots_)
        {
            (void) cudaEventDestroy(s.event);
        }
    }

    void task(std::string const *key, NodeId node)
    {
        push_(key, node, 0, false);
    }

    void copy(std::string const *key, std::uint64_t bytes)
    {
        push_(key, 255, bytes, true);
    }

    void boundary()
    {
        push_(nullptr, 255, 0, false);
    }

    void drain()
    {
        std::unique_lock<std::mutex> lock(mu_);
        cv_.wait(lock, [this] { return pending_ == 0 || stop_; });
    }

  private:
    struct Slot
    {
        cudaEvent_t event = nullptr;
        std::string const *key = nullptr;
        std::uint64_t bytes = 0;
        std::uint8_t node = 255;
        bool channel = false;
    };

    void push_(std::string const *key, std::uint8_t node,
        std::uint64_t bytes, bool channel)
    {
        std::unique_lock<std::mutex> lock(mu_);
        if (stop_)
        {
            return;
        }
        if (free_.empty())
        {
            // Profiling must never stall the issuing thread. A full ring
            // means the consumer is behind; enqueue a loss marker in
            // completion order so the next real completion re-baselines
            // instead of charging the lost interval to an unrelated op.
            if (ready_.empty() || ready_.back() != kNoSlot)
            {
                ready_.push_back(kNoSlot);
            }
            cv_.notify_all();
            if (dropped_++ == 0)
            {
                std::fprintf(stderr,
                    "[nnhaul] cuda profile pump (device %d): event ring "
                    "full; dropping profile samples\n", ordinal_);
            }
            return;
        }
        std::size_t const idx = free_.back();
        free_.pop_back();
        Slot &s = slots_[idx];
        s.key = key;
        s.node = node;
        s.bytes = bytes;
        s.channel = channel;
        // The caller may be the engine thread or a bridge waiter; make
        // the lane's device current for the record.
        CudaDeviceGuard const guard(ordinal_);
        cudaError_t const err = cudaEventRecord(s.event, stream_);
        if (err != cudaSuccess)
        {
            free_.push_back(idx);
            // A failed record is a gap like a dropped sample: the next
            // completion must re-baseline rather than absorb its time.
            if (ready_.empty() || ready_.back() != kNoSlot)
            {
                ready_.push_back(kNoSlot);
            }
            cv_.notify_all();
            std::fprintf(stderr,
                "[nnhaul] cuda profile pump (device %d): "
                "cudaEventRecord failed: %s; sample dropped\n",
                ordinal_, cudaGetErrorString(err));
            return;
        }
        ready_.push_back(idx);
        ++pending_;
        cv_.notify_all();
    }

    void run_()
    {
        (void) cudaSetDevice(ordinal_);
        std::size_t last_slot = kNoSlot;
        double last_completion = 0.0;
        for (;;)
        {
            std::size_t idx = kNoSlot;
            Slot meta;
            {
                std::unique_lock<std::mutex> lock(mu_);
                cv_.wait(lock, [this] {
                    return stop_ || !ready_.empty();
                });
                if (ready_.empty())
                {
                    if (stop_)
                    {
                        break;
                    }
                    continue;
                }
                idx = ready_.front();
                ready_.pop_front();
                if (idx == kNoSlot)
                {
                    // A loss marker: re-baseline the host clock and
                    // publish nothing; the next real completion starts
                    // a fresh interval.
                    last_completion = steady_microsec();
                    if (last_slot != kNoSlot)
                    {
                        free_.push_back(last_slot);
                        last_slot = kNoSlot;
                    }
                    cv_.notify_all();
                    continue;
                }
                meta = slots_[idx];
            }
            cudaError_t const err = cudaEventSynchronize(meta.event);
            if (err != cudaSuccess)
            {
                std::fprintf(stderr,
                    "[nnhaul] cuda profile pump (device %d): "
                    "cudaEventSynchronize failed: %s; profiling stopped\n",
                    ordinal_, cudaGetErrorString(err));
                std::lock_guard<std::mutex> lock(mu_);
                stop_ = true;
                pending_ = 0;
                cv_.notify_all();
                break;
            }
            // The event carries only completion (DisableTiming). The
            // host clock at the moment the consumer observes it gives
            // the approximate completion time; the delta from the
            // previous completion is the op's duration.
            double const now = steady_microsec();
            double const microsec = last_completion != 0.0
                ? now - last_completion : 0.0;
            if (meta.key != nullptr && microsec != 0.0)
            {
                try
                {
                    if (meta.channel)
                    {
                        Profile::global().add_channel_sample(
                            *meta.key, meta.bytes, microsec);
                    }
                    else
                    {
                        Profile::global().add_task_sample(
                            *meta.key + "@node=" +
                                std::to_string(meta.node), microsec);
                    }
                }
                catch (...)
                {
                    // Diagnostic only.
                }
            }
            last_completion = now;
            {
                std::lock_guard<std::mutex> lock(mu_);
                if (last_slot != kNoSlot)
                {
                    free_.push_back(last_slot);
                }
                last_slot = idx;
                if (pending_ != 0)
                {
                    --pending_;
                }
            }
            cv_.notify_all();
        }
        if (last_slot != kNoSlot)
        {
            std::lock_guard<std::mutex> lock(mu_);
            free_.push_back(last_slot);
        }
    }

    static constexpr std::size_t kNoSlot =
        static_cast<std::size_t>(-1);

    int ordinal_;
    cudaStream_t stream_;
    std::vector<Slot> slots_;
    std::vector<std::size_t> free_;
    std::deque<std::size_t> ready_;
    std::mutex mu_;
    std::condition_variable cv_;
    bool stop_ = false;
    std::size_t pending_ = 0;
    std::size_t dropped_ = 0;
    std::thread thread_;
};


CudaLaneOps::CudaLaneOps(int ordinal, CudaEventPool &events)
    : ordinal_(ordinal), events_(&events)
{
    // The per-stream pump owns profiling; the trace keeps host-clock
    // stamps. Profiling is always on, so a pump setup failure is an
    // error, never a silent downgrade.
    // The engine's init made the contexts current;
    // this binding is idempotent and keeps the lane self-contained.
    cudaError_t err = cudaSetDevice(ordinal_);
    if (err != cudaSuccess)
    {
        throw std::runtime_error(std::string("cuda backend: ") +
            "cudaSetDevice(" + std::to_string(ordinal_) +
            "): " + cudaGetErrorString(err));
    }
    // One non-blocking stream per lane, created in
    // that device's context.
    err = cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking);
    if (err != cudaSuccess)
    {
        throw std::runtime_error(
            "cuda backend: cudaStreamCreateWithFlags("
            "cudaStreamNonBlocking) on device " +
            std::to_string(ordinal_) + " failed: " +
            cudaGetErrorString(err));
    }
}

void CudaLaneOps::ensure_profile_pump_()
{
    if (profile_pump_ != nullptr)
    {
        return;
    }
    try
    {
        profile_pump_ =
            std::make_unique<CudaProfilePump>(ordinal_, stream_);
    }
    catch (std::exception const &e)
    {
        throw std::runtime_error(
            "cuda backend: profiling pump on device " +
            std::to_string(ordinal_) + " failed: " + e.what());
    }
}

CudaLaneOps::~CudaLaneOps()
{
    // The engine's shutdown barriers precede destruction; a failure is a
    // diagnostic, a destructor never throws.
    (void)cudaSetDevice(ordinal_);
    profile_pump_.reset();
    if (stream_ != nullptr && cudaStreamDestroy(stream_) != cudaSuccess)
    {
        std::fprintf(stderr,
            "[nnhaul] cuda backend: cudaStreamDestroy on device %d "
            "failed at shutdown\n",
            ordinal_);
    }
}

void CudaLaneOps::mint(EventHandle e)
{
    cudaError_t err = cudaEventRecord(events_->raw(e), stream_);
    if (err != cudaSuccess)
    {
        throw std::runtime_error(
            "cuda backend: cudaEventRecord on device " +
            std::to_string(ordinal_) + " failed: " +
            cudaGetErrorString(err) + " — refused at submission");
    }
}

void CudaLaneOps::wait(EventHandle e)
{
    // CUDA's wait captures the event's state AT CALL TIME; the engine
    // guarantees the record call strictly precedes it.
    cudaError_t err = cudaStreamWaitEvent(stream_, events_->raw(e), 0);
    if (err != cudaSuccess)
    {
        throw std::runtime_error(
            "cuda backend: cudaStreamWaitEvent on device " +
            std::to_string(ordinal_) + " failed: " +
            cudaGetErrorString(err) + " — refused at submission");
    }
}

void CudaLaneOps::wait_from(EventPool &pool, EventHandle e)
{
    // Resolve the handle in its HOME pool, not this lane's. A peer COPY
    // waits the source device's mint; resolving pool-relative indices
    // against the consumer's pool would wait an unrelated event.
    auto *cuda_pool = dynamic_cast<CudaEventPool *>(&pool);
    if (cuda_pool == events_)
    {
        wait(e); // this lane's own pool
        return;
    }
    if (cuda_pool == nullptr)
    {
        // Another kind's pool: a handle of a provision this kind has no
        // event for. Waiting "the same index" here would be an unrelated
        // event of this lane — a silent wrong order — so the wait is
        // refused: the CUDA kind waits CUDA events only, and a transfer
        // from a device of another kind into a CUDA node is not
        // supported until several real kinds share a runtime.
        throw std::runtime_error(
            "cuda backend: a lane on device " + std::to_string(ordinal_)
            + " was asked to wait an event of another kind's pool — the "
            "CUDA kind waits CUDA events only; a copy from a device of "
            "another kind into a CUDA node is refused");
    }
    cudaError_t err = cudaStreamWaitEvent(stream_, cuda_pool->raw(e), 0);
    if (err != cudaSuccess)
    {
        throw std::runtime_error(
            "cuda backend: cross-pool cudaStreamWaitEvent on device " +
            std::to_string(ordinal_) + " failed: " +
            cudaGetErrorString(err) + " — refused at submission");
    }
}

void CudaLaneOps::notify(NotifyHook fn, void *arg)
{
    if (fn == nullptr)
    {
        throw std::runtime_error(
            "cuda backend: notify of a null hook on device " +
            std::to_string(ordinal_) + " refused at submission");
    }
    // The once-executed host callback at this lane position —
    // after earlier-enqueued work, ordering later-enqueued work. The
    // hook carries no CUDA API of its own and its bounded work is
    // the caller's discipline (the host-flag gates ride this
    // mechanism).
    cudaError_t err = cudaLaunchHostFunc(stream_, fn, arg);
    if (err != cudaSuccess)
    {
        throw std::runtime_error(
            "cuda backend: cudaLaunchHostFunc on device " +
            std::to_string(ordinal_) + " failed: " +
            cudaGetErrorString(err) + " — refused at submission");
    }
}

void CudaLaneOps::barrier()
{
    // The lane's whole tail joined — queue close and run end
    // only. A faulted op's async failure is delivered HERE, the
    // detection point; the ENGINE wraps the census with the op's own
    // (the interface seam — the lane cannot know the OpRef). The
    // per-lane deferral bridge joins
    // through the EXECUTOR's light close — per-lane drain +
    // terminal-event join — never through this whole-stream sync;
    // this path stands for teardown and forced joins.
    cudaError_t err = cudaStreamSynchronize(stream_);
    if (err == cudaSuccess)
    {
        // A context-level sticky fault (an op that faulted on ANOTHER
        // lane) leaves this stream's sync clean while later enqueues
        // on every lane silently refuse — the CI's container flake
        // read stale bytes through exactly this hole. The join is
        // the detection point for the whole context, not only this
        // stream: deliver the sticky fault here, never at teardown.
        err = cudaGetLastError(); // also clears it
    }
    if (err != cudaSuccess)
    {
        throw std::runtime_error(
            "cuda stream barrier on device " + std::to_string(ordinal_) +
            ": " + cudaGetErrorString(err) +
            " — a faulted op's failure is delivered at the join; "
            "the abort precedes further issue and a fault is never "
            "serviced");
    }
}

void CudaEventPool::join(EventHandle e)
{
    // EventPool::join's CUDA half (the batch-granular barrier): block
    // the engine thread until THIS event completed on its stream —
    // the successor's fed work sits behind it and never delays the
    // join. The sticky async error, if any, is delivered as the
    // throw's text.
    cudaError_t const err = cudaEventSynchronize(raw(e));
    if (err != cudaSuccess)
    {
        cudaGetLastError(); // clear the sticky diagnostic
        throw std::runtime_error(
            "cuda event barrier on device " +
            std::to_string(ordinal_) + ": " + cudaGetErrorString(err) +
            " — a faulted op's failure is delivered at the join; "
            "the abort precedes further issue and a fault is never "
            "serviced");
    }
}


// ---- the stamp mechanism, the device-lane realization ----

EventHandle CudaLaneOps::stamp_acquire()
{
    std::lock_guard<std::mutex> guard(stamp_mu_);
    if (stamp_free_.empty())
    {
        // The growth batch: the provision grows to the working set
        // (the un-retired plans' stamps — one clock-read slot per
        // instrumented op, plus the plan's tail stamp per touched
        // lane) and recycles at the harvests, so growth settles at
        // the largest working set and never grows again. A reserve
        // failure is the loud configuration fault, never serviced — and
        // the allocation is plain
        // host memory: no CUDA call, no device tax.
        constexpr std::size_t kBatch = 256;
        std::size_t const base = stamp_values_.size();
        try
        {
            stamp_values_.resize(base + kBatch, 0);
            stamp_leased_.resize(base + kBatch, false);
        }
        catch (std::bad_alloc const &)
        {
            throw std::runtime_error(
                "cuda backend (device " + std::to_string(ordinal_) +
                "): the stamp provision's growth to " +
                std::to_string(base + kBatch) +
                " slots failed — a configuration fault, never "
                "serviced");
        }
        for (std::size_t i = 0; i < kBatch; ++i)
        {
            stamp_free_.push_back(static_cast<EventHandle>(base + i));
        }
    }
    EventHandle const h = stamp_free_.back();
    stamp_free_.pop_back();
    stamp_leased_[static_cast<std::size_t>(h)] = true; // the recycle
                                                       // re-leases
    return h;
}

void CudaLaneOps::stamp_release(EventHandle h)
{
    std::lock_guard<std::mutex> guard(stamp_mu_);
    std::size_t const at = static_cast<std::size_t>(h);
    if (at >= stamp_values_.size())
    {
        throw std::runtime_error(
            "cuda backend (device " + std::to_string(ordinal_) +
            "): stamp_release of stamp " + std::to_string(h) +
            " outside the provision " +
            std::to_string(stamp_values_.size()) +
            " — a bookkeeping defect");
    }
    if (!stamp_leased_[at])
    {
        throw std::runtime_error(
            "cuda backend (device " + std::to_string(ordinal_) +
            "): stamp_release of the unleased stamp " +
            std::to_string(h) + " — a bookkeeping defect (a double "
            "release)");
    }
    stamp_leased_[at] = false;
    stamp_values_[at] = 0;
    stamp_free_.push_back(h);
}

void CudaLaneOps::stamp(EventHandle h)
{
    std::lock_guard<std::mutex> guard(stamp_mu_);
    std::size_t const at = static_cast<std::size_t>(h);
    // The clock read AT this lane position — the submission's
    // instant, on the submitting thread (the engine thread direct,
    // or the bridge's waiter in the same per-lane order). No CUDA
    // API: the read taxes nothing (the cost rationale in the header).
    if (at >= stamp_values_.size() || !stamp_leased_[at])
    {
        throw std::runtime_error(
            "cuda backend (device " + std::to_string(ordinal_) +
            "): stamp record of stamp " + std::to_string(h) +
            " outside the leased provision — refused at submission");
    }
    stamp_values_[at] = steady_microsec();
}

StampFact CudaLaneOps::stamp_read(EventHandle before, EventHandle after)
{
    std::lock_guard<std::mutex> guard(stamp_mu_);
    std::size_t const b = static_cast<std::size_t>(before);
    std::size_t const a = static_cast<std::size_t>(after);
    // The queue-close join's read: the barriers
    // retired every recorded position, so both slots carry their
    // positions' clock reads. A slot of zero is unwritten — the
    // barrier's own defect, loud (the join is the detection point),
    // never serviced.
    if (b >= stamp_values_.size() || a >= stamp_values_.size())
    {
        throw std::runtime_error(
            "cuda backend (device " + std::to_string(ordinal_) +
            "): stamp read of a handle outside the provision — a "
            "bookkeeping defect");
    }
    if (stamp_values_[b] == 0 || stamp_values_[a] == 0)
    {
        throw std::runtime_error(
            "cuda backend (device " + std::to_string(ordinal_) +
            "): a stamp slot of the pair is unwritten at the "
            "queue-close join — the barriers did not retire the "
            "position, a barrier defect");
    }
    StampFact fact;
    fact.start = stamp_values_[b];
    fact.end = stamp_values_[a];
    return fact;
}


void CudaLaneOps::profile_stream_stop()
{
    profile_pump_.reset();
}

void CudaLaneOps::profile_stream_flush()
{
    if (profile_pump_ != nullptr)
    {
        profile_pump_->drain();
    }
}

void CudaLaneOps::profile_stream_task(std::string const *key, NodeId node)
{
    ensure_profile_pump_();
    if (profile_pump_ != nullptr)
    {
        profile_pump_->task(key, node);
    }
}

void CudaLaneOps::profile_stream_copy(std::string const *key,
    std::uint64_t bytes)
{
    ensure_profile_pump_();
    if (profile_pump_ != nullptr)
    {
        profile_pump_->copy(key, bytes);
    }
}

void CudaLaneOps::profile_stream_boundary()
{
    ensure_profile_pump_();
    if (profile_pump_ != nullptr)
    {
        profile_pump_->boundary();
    }
}

// ---- CudaExecLane  ----

CudaExecLane::CudaExecLane(int ordinal, std::size_t limit_chunks,
    std::size_t initial, CudaEventPool &events)
    : ops_(ordinal, events), limit_(limit_chunks)
{
    // No preallocated memory by default;
    // the arena starts at the explicit preallocation ask, CHECKED
    // against the soft limit (a head start above the limit is a loud
    // configuration fault). An init-time ask the device cannot back
    // is loud the same way.
    cudaError_t err = cudaSetDevice(ops_.ordinal());
    if (err != cudaSuccess)
    {
        throw std::runtime_error(std::string("cuda backend: ") +
            "cudaSetDevice(" + std::to_string(ops_.ordinal()) +
            "): " + cudaGetErrorString(err));
    }
    if (limit_ != 0 && initial > limit_)
    {
        throw std::runtime_error(
            "cuda exec lane (device " + std::to_string(ordinal) +
            "): the explicit preallocation of " +
            std::to_string(initial) +
            " chunks exceeds the soft limit of " +
            std::to_string(limit_) +
            " chunks — raise the limit or lower the preallocation");
    }
    std::size_t const ask = initial;
    try
    {
        if (ask > 0 && grow(ask) < ask) // partial delivery is a fault
        {
            throw std::runtime_error(
                "cuda exec lane (device " + std::to_string(ordinal) +
                "): the explicit preallocation of " + std::to_string(ask) +
                " chunks failed (the device backed " +
                std::to_string(chunks_.size()) + ")");
        }
    }
    catch (...)
    {
        (void) cudaSetDevice(ops_.ordinal());
        for (Segment const &seg : segments_)
        {
            (void) cudaFree(seg.base);
        }
        segments_.clear();
        chunks_.clear();
        throw;
    }
}

CudaExecLane::~CudaExecLane()
{
    // The engine's shutdown barriers precede destruction;
    // failures are diagnostics, a destructor never throws.
    (void)cudaSetDevice(ops_.ordinal());
    // Segments free as segments (a chunk is interior).
    for (Segment &seg : segments_)
    {
        if (cudaFree(seg.base) != cudaSuccess)
        {
            std::fprintf(stderr,
                "[nnhaul] cuda exec lane: a %zu-chunk segment cudaFree "
                "on device %d failed at shutdown\n",
                seg.chunks, ops_.ordinal());
        }
    }
}

// The allocation ladder for ONE event of
// `chunks` chunks: TILE-WISE first; SINGLE chunks for this event only
// on error; a failed single-chunk allocation flips the pool
// NON-ALLOCABLE, permanently. The soft limit bounds every event.
std::size_t CudaExecLane::alloc_event(std::size_t chunks)
{
    if (chunks == 0 || hard_capped_)
    {
        return 0;
    }
    std::size_t remaining = limit_ != 0 ? limit_ - chunks_.size()
                                        : std::numeric_limits<
                                              std::size_t>::max();
    if (remaining == 0)
    {
        return 0; // the soft wall: the budget is fixed
    }
    std::size_t const want = std::min(chunks, remaining);
    if (allocate_segment(want))
    {
        return want; // tile-wise landed whole
    }
    if (want <= 1)
    {
        enter_non_allocable();
        return 0;
    }
    std::size_t added = 0;
    while (added < want)
    {
        remaining = limit_ != 0 ? limit_ - chunks_.size()
                                : std::numeric_limits<
                                      std::size_t>::max();
        if (remaining == 0)
        {
            break; // the soft wall mid-event
        }
        if (!allocate_segment(1))
        {
            enter_non_allocable(); // not even one chunk: allocations off
            break;
        }
        added += 1;
    }
    return added;
}

std::size_t CudaExecLane::grow_to_wall(std::size_t tile_chunks)
{
    // The planning-time growth: the tile
    // through the ladder; under a soft limit, the remaining budget as
    // one more event (grow is possible up to the limit); an unlimited
    // pool serves the demand only. Nothing freed until the lane's
    // death.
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

std::size_t CudaExecLane::grow(std::size_t n)
{
    // ENSURE-exactly-n for the init-time preallocation ask: the ladder.
    if (chunks_.size() >= n)
    {
        return 0;
    }
    return alloc_event(n - chunks_.size());
}

// One allocation attempt of exactly `seg_chunks` chunks; false
// WITHOUT the mode decision (the ladder owns it).
bool CudaExecLane::allocate_segment(std::size_t seg_chunks)
{
    if (seg_chunks == 0)
    {
        return false;
    }
    std::size_t const bytes = seg_chunks * chunk_class_bytes();
    CudaDeviceGuard const guard(ordinal());
    void *seg = nullptr;
    if (cudaMalloc(&seg, bytes) != cudaSuccess || seg == nullptr)
    {
        return false;
    }
    segments_.push_back(Segment{seg, seg_chunks});
    chunks_.reserve(chunks_.size() + seg_chunks);
    for (std::size_t c = 0; c < seg_chunks; ++c)
    {
        chunks_.push_back(static_cast<char *>(seg) + c * chunk_class_bytes());
    }
    return true;
}

void CudaExecLane::enter_non_allocable()
{
    if (!hard_capped_)
    {
        hard_capped_ = true;
        std::fprintf(stderr,
            "[nnhaul] cuda exec lane (device %d): the growth episode "
            "hit the hard limit; growth closed at %zu chunks — "
            "we stick to what we have\n",
            ops_.ordinal(), chunks_.size());
    }
}

void *CudaExecLane::addr(ChunkId chunk) const
{
    if (static_cast<std::size_t>(chunk) >= chunks_.size())
    {
        throw std::runtime_error(
            "cuda exec lane (device " + std::to_string(ops_.ordinal()) +
            "): chunk " + std::to_string(chunk) +
            " outside the pool cardinality " +
            std::to_string(chunks_.size()) + " — a defect");
    }
    // Stable for the run's life: a chunk never moves, splits, or
    // reallocates once allocated.
    return chunks_[static_cast<std::size_t>(chunk)];
}

namespace
{

// The null-body refusal, one wording for the two shapes of body.
std::string null_body_refusal(int ordinal, TaskId task)
{
    return "cuda exec lane (device " + std::to_string(ordinal) +
        "): registration of task " + std::to_string(task) +
        " with a null body refused — one symbol, one body";
}

} // namespace

void CudaExecLane::register_task(TaskId task, CudaLaunchFn fn)
{
    if (!fn)
    {
        throw std::runtime_error(null_body_refusal(ops_.ordinal(), task));
    }
    auto [it, inserted] = tasks_.emplace(task, std::move(fn));
    if (!inserted)
    {
        throw std::runtime_error(
            "cuda exec lane (device " + std::to_string(ops_.ordinal()) +
            "): task " + std::to_string(task) +
            " registered twice — one symbol, one body, resolved at "
            "INIT ");
    }
}

void CudaExecLane::register_task(TaskId task, LaunchFn fn)
{
    // The engine's body carries its node's state itself (the launcher
    // the kind made holds the stream and the handles), so the lane's
    // own stream is not handed to it. The null refusal is this
    // overload's own: once wrapped, an empty body is a non-empty
    // wrapper. The double registration is the raw registration's.
    if (!fn)
    {
        throw std::runtime_error(null_body_refusal(ops_.ordinal(), task));
    }
    register_task(task, CudaLaunchFn(
        [fn = std::move(fn)](cudaStream_t, void *const *addrs) {
            fn(addrs);
        }));
}

void CudaExecLane::launch(
    TaskId task, NodeId node, void *const *operand_addrs)
{
    (void)node; // this lane's own device — the engine's lane_of_exec
                // routed the TILE_OP here ; the node id
                // carries no further fact for the device lane.
    auto it = tasks_.find(task);
    if (it == tasks_.end())
    {
        // The enqueue detection point: a loud census-style refusal,
        // never a silent skip. The checker closes the class at check
        // time; this refusal is the residual backstop.
        throw std::runtime_error(
            "cuda exec lane (device " + std::to_string(ops_.ordinal()) +
            "): launch of task " + std::to_string(task) +
            " refused at submission — no body registered on this "
            "node (task identity resolves at INIT registration)");
    }
    // The registered body enqueues on the lane's stream and returns;
    // operand addresses are host-resolved before the call and
    // the array is the engine's to keep stable until served.
    it->second(ops_.stream(), operand_addrs);
}


// ---- CudaHostChannel  ----

CudaHostChannel::CudaHostChannel(
    int ordinal, HostChannelDirection dir, CudaEventPool &events)
    : ops_(ordinal, events), dir_(dir)
{
}

CudaHostChannel::~CudaHostChannel() = default;

void CudaHostChannel::copy(
    void const *src, void *dst, std::size_t nbytes)
{
    // EXACTLY `nbytes` — the occupied span the engine submitted
    // (the whole class for a full chunk, the tail
    // chunk's payload remainder and nothing more); the host endpoint
    // is the host pool's pinned memory (DMA-stable), never a backend
    // staging buffer. The span's range is
    // checked and loud, never clipped.
    require_copyable_span(nbytes);
    cudaError_t err = cudaMemcpyAsync(dst, src, nbytes,
        dir_ == HostChannelDirection::HostToDevice
            ? cudaMemcpyHostToDevice
            : cudaMemcpyDeviceToHost,
        ops_.stream());
    if (err != cudaSuccess)
    {
        throw std::runtime_error(
            "cuda host channel (device " +
            std::to_string(ops_.ordinal()) + ", " +
            (dir_ == HostChannelDirection::HostToDevice ? "host->device"
                                                        : "device->host") +
            "): cudaMemcpyAsync of " + std::to_string(nbytes) +
            " bytes failed: " + cudaGetErrorString(err) +
            " — refused at submission");
    }
}

void CudaHostChannel::copy_run(
    void const *src, void *dst, std::size_t nbytes)
{
    // One planned COPY's chunk span (1..chunk_class_bytes), contiguous
    // within the chunk's allocation. Zero bytes is a fault, loud.
    if (nbytes == 0)
    {
        throw std::runtime_error(
            "cuda host channel (device " +
            std::to_string(ops_.ordinal()) + ", " +
            (dir_ == HostChannelDirection::HostToDevice ? "host->device"
                                                        : "device->host") +
            "): copy_run of zero bytes refused — a COPY run moves "
            "at least one occupied span ");
    }
    cudaError_t err = cudaMemcpyAsync(dst, src, nbytes,
        dir_ == HostChannelDirection::HostToDevice
            ? cudaMemcpyHostToDevice
            : cudaMemcpyDeviceToHost,
        ops_.stream());
    if (err != cudaSuccess)
    {
        throw std::runtime_error(
            "cuda host channel (device " +
            std::to_string(ops_.ordinal()) + ", " +
            (dir_ == HostChannelDirection::HostToDevice ? "host->device"
                                                        : "device->host") +
            "): cudaMemcpyAsync of " + std::to_string(nbytes) +
            " bytes (a COPY run) failed: " +
            cudaGetErrorString(err) + " — refused at submission");
    }
}

// ---- CudaPeerChannel  ----

CudaPeerChannel::CudaPeerChannel(
    int src_ordinal, int dst_ordinal, CudaEventPool &events)
    : ops_(dst_ordinal, events), // the stream belongs to the pair's
                                 // DESTINATION device
      src_ordinal_(src_ordinal)
{
    if (src_ordinal == dst_ordinal)
    {
        throw std::runtime_error(
            "cuda peer channel: a self-pair (device " +
            std::to_string(src_ordinal) + " to itself) refused — a "
            "channel needs two distinct endpoints");
    }
}

CudaPeerChannel::~CudaPeerChannel() = default;

void CudaPeerChannel::copy(
    void const *src, void *dst, std::size_t nbytes)
{
    // EXACTLY `nbytes` — the occupied span the engine submitted,
    // over the probed, peer-enabled pair,
    // on the destination device's stream. The span's
    // range is checked and loud, never clipped.
    require_copyable_span(nbytes);
    cudaError_t err = cudaMemcpyPeerAsync(dst, ops_.ordinal(), src,
        src_ordinal_, nbytes, ops_.stream());
    if (err != cudaSuccess)
    {
        throw std::runtime_error(
            "cuda peer channel (device " +
            std::to_string(src_ordinal_) + " -> device " +
            std::to_string(ops_.ordinal()) +
            "): cudaMemcpyPeerAsync of " + std::to_string(nbytes) +
            " bytes failed: " + cudaGetErrorString(err) +
            " — refused at submission");
    }
}

void CudaPeerChannel::copy_run(
    void const *src, void *dst, std::size_t nbytes)
{
    // One planned COPY's chunk span (1..chunk_class_bytes) in ONE
    // cudaMemcpyPeerAsync on the destination device's stream. Zero
    // bytes is a fault, loud.
    if (nbytes == 0)
    {
        throw std::runtime_error(
            "cuda peer channel (device " +
            std::to_string(src_ordinal_) + " -> device " +
            std::to_string(ops_.ordinal()) +
            "): copy_run of zero bytes refused — a COPY run moves "
            "at least one occupied span ");
    }
    cudaError_t err = cudaMemcpyPeerAsync(dst, ops_.ordinal(), src,
        src_ordinal_, nbytes, ops_.stream());
    if (err != cudaSuccess)
    {
        throw std::runtime_error(
            "cuda peer channel (device " +
            std::to_string(src_ordinal_) + " -> device " +
            std::to_string(ops_.ordinal()) +
            "): cudaMemcpyPeerAsync of " + std::to_string(nbytes) +
            " bytes (a COPY run) failed: " +
            cudaGetErrorString(err) + " — refused at submission");
    }
}

// ---- the init-time helpers  ----

std::vector<int> select_devices(int ncuda)
{
    if (ncuda < 0)
    {
        throw std::runtime_error(
            "select_devices: ncuda of " + std::to_string(ncuda) +
            " is negative — a loud init error ");
    }
    std::vector<int> ordinals;
    char const *e = std::getenv("NNHAUL_DEVICES");
    if (e == nullptr)
    {
        // The default: ordinals 0..ncuda-1 ascending.
        ordinals.reserve(static_cast<std::size_t>(ncuda));
        for (int i = 0; i < ncuda; ++i)
        {
            ordinals.push_back(i);
        }
        return ordinals;
    }
    std::string const listing = e;
    if (listing.empty())
    {
        throw std::runtime_error(
            "NNHAUL_DEVICES is set but empty — expected comma-separated "
            "CUDA ordinals ");
    }
    std::size_t at = 0;
    while (at <= listing.size())
    {
        std::size_t const comma = listing.find(',', at);
        std::string const token =
            listing.substr(at, comma == std::string::npos
                                   ? std::string::npos
                                   : comma - at);
        if (token.empty() ||
            token.find_first_not_of("0123456789") != std::string::npos)
        {
            throw std::runtime_error(
                "NNHAUL_DEVICES token '" + token +
                "' is not a CUDA ordinal — expected comma-separated "
                "non-negative integers ");
        }
        errno = 0;
        char *end = nullptr;
        long const v = std::strtol(token.c_str(), &end, 10);
        if (errno == ERANGE ||
            v > static_cast<long>(std::numeric_limits<int>::max()))
        {
            throw std::runtime_error(
                "NNHAUL_DEVICES token '" + token +
                "' is an impossibly large ordinal ");
        }
        ordinals.push_back(static_cast<int>(v));
        at = (comma == std::string::npos) ? listing.size() + 1
                                          : comma + 1;
    }
    if (ordinals.size() != static_cast<std::size_t>(ncuda))
    {
        // The knob selects WHICH k devices, ncuda says HOW MANY; they
        // MUST agree.
        throw std::runtime_error(
            "NNHAUL_DEVICES lists " + std::to_string(ordinals.size()) +
            " ordinals (" + listing + ") but ncuda is " +
            std::to_string(ncuda) +
            " — the knob selects WHICH k devices, ncuda says HOW "
            "MANY; they MUST agree ");
    }
    // Device node i IS the i-th smallest selected
    // ordinal, whatever order the knob listed them in — enumerate
    // ascending, one NodeId per ordinal.
    std::sort(ordinals.begin(), ordinals.end());
    for (std::size_t i = 1; i < ordinals.size(); ++i)
    {
        if (ordinals[i - 1] == ordinals[i])
        {
            throw std::runtime_error(
                "NNHAUL_DEVICES lists ordinal " +
                std::to_string(ordinals[i]) +
                " twice — one NodeId per ordinal ");
        }
    }
    return ordinals;
}

std::vector<std::uint8_t> probe_peer_matrix(
    std::vector<int> const &ordinals)
{
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess)
    {
        throw std::runtime_error(
            std::string("cuda backend: cudaGetDeviceCount failed: ") +
            cudaGetErrorString(err));
    }
    for (int ordinal : ordinals)
    {
        if (ordinal < 0 || ordinal >= count)
        {
            throw std::runtime_error(
                "device ordinal " + std::to_string(ordinal) +
                " outside the driver's device count of " +
                std::to_string(count) +
                " — the selection cannot name it ");
        }
    }
    std::size_t const k = ordinals.size();
    std::vector<std::uint8_t> bits(k * k, 0u);
    // The run's only device introspection after the probe's names
    // (CudaWorkerBackend::probe) : one probe
    // per ordered pair, the answer recorded FAITHFULLY — a pair may
    // be unidirectional, never mirrored; the diagonal is no channel.
    for (std::size_t i = 0; i < k; ++i)
    {
        for (std::size_t j = 0; j < k; ++j)
        {
            if (i == j)
            {
                continue;
            }
            int can = 0;
            err = cudaDeviceCanAccessPeer(
                &can, ordinals[i], ordinals[j]);
            if (err != cudaSuccess)
            {
                throw std::runtime_error(
                    "cuda backend: cudaDeviceCanAccessPeer(source " +
                    std::to_string(ordinals[i]) + ", destination " +
                    std::to_string(ordinals[j]) +
                    ") failed: " + cudaGetErrorString(err));
            }
            bits[i * k + j] = (can != 0) ? 1u : 0u;
        }
    }
    return bits;
}

void enable_peer_access(std::vector<int> const &ordinals,
    std::vector<std::uint8_t> const &peer_bits)
{
    std::size_t const k = ordinals.size();
    if (peer_bits.size() != k * k)
    {
        throw std::runtime_error(
            "enable_peer_access: a peer matrix is k*k row-major bits "
            "(probe_peer_matrix's shape) — got " +
            std::to_string(peer_bits.size()) + " bits for k = " +
            std::to_string(k) + " — a caller defect");
    }
    // AFTER the contexts: the caller made each
    // device's primary context current, and
    // cudaDeviceEnablePeerAccess requires the ACCESSING (source)
    // device's primary context current — exactly why enable cannot
    // sit inside the probe (no context exists at probe time).
    for (std::size_t i = 0; i < k; ++i)
    {
        for (std::size_t j = 0; j < k; ++j)
        {
            if (i == j || peer_bits[i * k + j] == 0u)
            {
                continue;
            }
            cudaError_t err = cudaSetDevice(ordinals[i]);
            if (err != cudaSuccess)
            {
                throw std::runtime_error(std::string("cuda backend: ") +
                    "cudaSetDevice(" + std::to_string(ordinals[i]) +
                    "): " + cudaGetErrorString(err));
            }
            err = cudaDeviceEnablePeerAccess(ordinals[j], 0);
            if (err == cudaErrorPeerAccessAlreadyEnabled)
            {
                // Success-shaped: the pair is enabled already.
                cudaGetLastError();
                continue;
            }
            if (err != cudaSuccess)
            {
                throw std::runtime_error(
                    "cuda backend: cudaDeviceEnablePeerAccess(source " +
                    std::to_string(ordinals[i]) + " -> destination " +
                    std::to_string(ordinals[j]) +
                    ") failed: " + cudaGetErrorString(err));
            }
        }
    }
}

// ---- the host pool's pinned source  ----

void *CudaPinnedMemory::allocate(std::size_t bytes)
{
    void *seg = nullptr;
    if (cudaHostAlloc(&seg, bytes, cudaHostAllocDefault) != cudaSuccess
        || seg == nullptr)
    {
        return nullptr;
    }
    // The pinning VERIFICATION (DMA-stability), both ends.
    unsigned flags = 0;
    if (cudaHostGetFlags(&flags, seg) != cudaSuccess
        || (bytes > chunk_class_bytes()
            && cudaHostGetFlags(&flags,
                   static_cast<char *>(seg) + bytes - chunk_class_bytes())
                   != cudaSuccess))
    {
        cudaFreeHost(seg);
        return nullptr;
    }
    // Fault the fresh segment by its own allocation: allocated ==
    // resident == pinned.
    std::memset(seg, 0, bytes);
    return seg;
}

bool CudaPinnedMemory::deallocate(void *ptr, std::size_t bytes) noexcept
{
    if (cudaFreeHost(ptr) != cudaSuccess)
    {
        std::fprintf(stderr,
            "[nnhaul] host pool: cudaFreeHost of a %zu-block "
            "segment failed (diagnostic; teardown continues)\n",
            bytes / chunk_class_bytes());
    }
    return true; // reported here, once
}

HostMemory &cuda_pinned_memory()
{
    static CudaPinnedMemory the_pinned;
    return the_pinned;
}

// ---- a device node's resources  ----

CudaNodeResources::~CudaNodeResources()
{
    // The engine releases the node's resources after the pools, the
    // channels and the lanes are gone; this order is the one its
    // shutdown always kept: the handle first (unbound from the stream
    // it was bound to), then the fixed workspaces.
    (void) cudaSetDevice(facts.device);
    if (cublas != nullptr)
    {
        (void) cublasSetStream(cublas, nullptr);
        cublasDestroy(cublas);
        cublas = nullptr;
    }
    if (cublas_workspace != nullptr)
    {
        (void) cudaFree(cublas_workspace);
        cublas_workspace = nullptr;
    }
    if (facts.workspace != nullptr)
    {
        (void) cudaFree(facts.workspace);
        facts.workspace = nullptr;
    }
    if (facts.copy_desc != nullptr)
    {
        (void) cudaFree(facts.copy_desc);
        facts.copy_desc = nullptr;
    }
}

// ---- the CUDA device kind  ----

namespace
{

// The mint twin's record stream: one empty non-blocking stream on the
// device whose events are recorded on it. It lives as long as the
// recorders holding it — with the executor, which the engine destroys
// after the host worker stopped and before the event pools go.
class HostMintStream
{
  public:
    explicit HostMintStream(int ordinal)
        : ordinal_(ordinal)
    {
        // The engine's resources step leaves the LAST selected
        // ordinal current, so pin the ordinal for the stream creation
        // and restore the caller.
        int prev_device = -1;
        (void) cudaGetDevice(&prev_device);
        (void) cudaSetDevice(ordinal);
        cudaError_t const err = cudaStreamCreateWithFlags(
            &stream_, cudaStreamNonBlocking);
        (void) cudaSetDevice(prev_device);
        if (err != cudaSuccess)
        {
            throw Error(std::string("init: the host-mint twins' "
                                    "record stream: ") +
                        cudaGetErrorString(err));
        }
    }

    // A diagnostic only; a destructor never throws. The stream goes
    // in its own device's context: the caller's current device may be
    // another one's (the engine destroys the executor, and with it
    // the recorders, on its own thread).
    ~HostMintStream()
    {
        (void) cudaSetDevice(ordinal_);
        (void) cudaStreamDestroy(stream_);
    }

    HostMintStream(HostMintStream const &) = delete;
    HostMintStream &operator=(HostMintStream const &) = delete;

    cudaStream_t stream() const { return stream_; }

  private:
    int ordinal_ = 0;
    cudaStream_t stream_ = nullptr;
};

} // namespace

char const *CudaWorkerBackend::name() const
{
    return "cuda";
}

// 1 probe

std::vector<DeviceSpec> CudaWorkerBackend::probe(int count)
{
    // The selection is pure (no device is touched) and its errors come
    // first, as they always did; the names are then the first thing
    // read from the driver. A name the driver does not give is left
    // empty: a device the selection names but the driver lacks is
    // probe_peers' census, not this one's.
    std::vector<int> const ordinals = select_devices(count);
    std::vector<DeviceSpec> devices;
    devices.reserve(ordinals.size());
    for (int ordinal : ordinals)
    {
        DeviceSpec device;
        device.ordinal = ordinal;
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, ordinal) == cudaSuccess)
        {
            device.name = prop.name;
        }
        else
        {
            (void) cudaGetLastError();
        }
        devices.push_back(std::move(device));
    }
    return devices;
}

std::vector<std::uint8_t> CudaWorkerBackend::probe_peers(
    std::vector<DeviceSpec> const &devices)
{
    return probe_peer_matrix(ordinals_of(devices));
}

void CudaWorkerBackend::enable_peers(
    std::vector<DeviceSpec> const &devices,
    std::vector<std::uint8_t> const &peer_bits)
{
    std::vector<int> const ordinals = ordinals_of(devices);
    // Contexts: each selected device's primary context made current
    // (the lane constructors re-bind as they create streams; this step
    // owns the INITIALIZATION itself).
    for (int ordinal : ordinals)
    {
        cudaError_t err = cudaSetDevice(ordinal);
        if (err != cudaSuccess)
        {
            throw Error(std::string("nnhaul::init: cudaSetDevice(") +
                        std::to_string(ordinal) +
                        "): " + cudaGetErrorString(err));
        }
    }
    // Peer-enable: after the contexts, on the probed pairs.
    enable_peer_access(ordinals, peer_bits);
}

// 2 event pool          3 execution lane

std::unique_ptr<EventPool> CudaWorkerBackend::make_event_pool(
    DeviceSpec const &device, std::size_t provision)
{
    return std::make_unique<CudaEventPool>(device.ordinal, provision);
}

std::unique_ptr<ExecLane> CudaWorkerBackend::make_exec_lane(
    DeviceSpec const &device, LaneConfig const &config, EventPool &pool)
{
    // The pool is this kind's own, made for the same device.
    return std::make_unique<CudaExecLane>(device.ordinal,
        config.limit_chunks, config.initial_chunks,
        static_cast<CudaEventPool &>(pool));
}

// 4 channels

std::unique_ptr<TransferChannel> CudaWorkerBackend::make_channel(
    Endpoint const &src, Endpoint const &dst, EventPool &home)
{
    // `home` is the pool of the device among the endpoints, this
    // kind's own; a channel's stream lives on that device.
    CudaEventPool &events = static_cast<CudaEventPool &>(home);
    if (src.host)
    {
        // host -> device: the stream on the pair's single device.
        return std::make_unique<CudaHostChannel>(dst.device.ordinal,
            HostChannelDirection::HostToDevice, events);
    }
    if (dst.host)
    {
        return std::make_unique<CudaHostChannel>(src.device.ordinal,
            HostChannelDirection::DeviceToHost, events);
    }
    return std::make_unique<CudaPeerChannel>(src.device.ordinal,
        dst.device.ordinal, events);
}

// 5 resources           6 launcher

std::unique_ptr<NodeResources> CudaWorkerBackend::make_node_resources(
    DeviceSpec const &device, ExecLane const &lane,
    std::size_t workspace_bytes)
{
    // The gather/scatter workspace (NNHAUL_WORKSPACE_MB's size came
    // with the call), the cuBLAS workspace (this kind's own knob) and
    // the 1-MiB copy-descriptor scratch are per device, beside the
    // arena, never chunks. A failure past the first allocation unwinds
    // through the node's own destructor: what was not made yet is a
    // null pointer there.
    auto node = std::make_unique<CudaNodeResources>();
    CudaNodeResources &f = *node;
    f.facts.device = device.ordinal;
    f.stream = static_cast<CudaExecLane const &>(lane).stream();
    cudaError_t err = cudaSetDevice(f.facts.device);
    if (err != cudaSuccess)
    {
        throw Error(std::string("nnhaul::init: cudaSetDevice(") +
                    std::to_string(f.facts.device) +
                    "): " + cudaGetErrorString(err));
    }
    f.facts.workspace_bytes = workspace_bytes;
    err = cudaMalloc(&f.facts.workspace, f.facts.workspace_bytes);
    if (err != cudaSuccess)
    {
        throw Error("workspace cudaMalloc of " +
            std::to_string(f.facts.workspace_bytes) +
            " bytes on device " + std::to_string(f.facts.device) +
            " failed: " + cudaGetErrorString(err));
    }
    f.facts.alloc_count += 1;
    f.facts.copy_desc_bytes = std::size_t{1} << 20; // 1 MiB, as today
    err = cudaMalloc(&f.facts.copy_desc, f.facts.copy_desc_bytes);
    if (err != cudaSuccess)
    {
        throw Error("chunk-copy descriptor cudaMalloc on device " +
            std::to_string(f.facts.device) + " failed: " +
            cudaGetErrorString(err));
    }
    f.facts.alloc_count += 1;
    cublasStatus_t blas_err = cublasCreate(&f.cublas);
    if (blas_err != CUBLAS_STATUS_SUCCESS)
    {
        throw Error("cublasCreate failed on device " +
            std::to_string(f.facts.device));
    }
    // The handle is bound to that device's
    // execution lane's stream.
    if (cublasSetStream(f.cublas, f.stream) != CUBLAS_STATUS_SUCCESS)
    {
        throw Error("cublasSetStream failed on device " +
            std::to_string(f.facts.device));
    }
    std::size_t const cublas_ws_bytes = cublas_workspace_bytes();
    if (cublas_ws_bytes > 0)
    {
        f.cublas_workspace_bytes = cublas_ws_bytes;
        f.facts.reserved_bytes = cublas_ws_bytes;
        err = cudaMalloc(&f.cublas_workspace, cublas_ws_bytes);
        if (err != cudaSuccess)
        {
            throw Error("cublas workspace cudaMalloc on device " +
                        std::to_string(f.facts.device) + ": " +
                        cudaGetErrorString(err));
        }
        f.facts.alloc_count += 1;
        if (cublasSetWorkspace(f.cublas, f.cublas_workspace,
                cublas_ws_bytes) != CUBLAS_STATUS_SUCCESS)
        {
            throw Error("cublasSetWorkspace failed on device " +
                        std::to_string(f.facts.device));
        }
    }
    return node;
}

BodyLauncher CudaWorkerBackend::make_launcher(NodeResources const &node,
    Codelet::Kernel body)
{
    // `node` is this kind's own object. The body carries the node's
    // vendor state by value, so it depends on nothing that moves.
    CudaNodeResources const &f =
        static_cast<CudaNodeResources const &>(node);
    CudaTls const vendor{f.stream, f.cublas};
    return [vendor, body](void **buffers, void *cl_args) {
        // The vendor half of the RUNNING node's state, valid only
        // inside the codelet window the engine opened (its own half is
        // set already).
        CudaTls const save = g_cuda_tls;
        g_cuda_tls = vendor;
        body(buffers, cl_args);
        g_cuda_tls = save;
    };
}

// 7 host-mint twin     8 host memory

std::function<void(EventHandle)> CudaWorkerBackend::make_host_mint_recorder(
    DeviceSpec const &device, EventPool &pool)
{
    // The twins' seam: a dedicated EMPTY stream on the pool's device —
    // the host worker's record twin is a cudaEventRecord on it AT the
    // mint's FIFO position, so the event's completion IS that position
    // (nothing else precedes it on the stream) and device consumers
    // wait stream-side. The stream goes with the last recorder
    // holding it.
    std::shared_ptr<HostMintStream> const stream =
        std::make_shared<HostMintStream>(device.ordinal);
    CudaEventPool *const events = static_cast<CudaEventPool *>(&pool);
    int const ordinal = device.ordinal;
    return [stream, events, ordinal](EventHandle e) {
        // The record runs on the host worker thread, whose current
        // device is not necessarily the table's device 0 ordinal.
        (void) cudaSetDevice(ordinal);
        cudaError_t const err =
            cudaEventRecord(events->raw(e), stream->stream());
        if (err != cudaSuccess)
        {
            throw std::runtime_error(
                std::string("host-mint record twin: ") +
                cudaGetErrorString(err));
        }
    };
}

std::unique_ptr<HostMemory> CudaWorkerBackend::make_host_memory()
{
    // Pinned pages: the host-device channels copy the host pool's
    // blocks by DMA. The object is the engine's; it carries no state.
    return std::unique_ptr<HostMemory>(new CudaPinnedMemory());
}

std::unique_ptr<WorkerBackend> make_cuda_worker_backend()
{
    return std::make_unique<CudaWorkerBackend>();
}

} // namespace nnhaul
