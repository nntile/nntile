/*! @copyright (c) 2026-present Skolkovo Institute of Science and
 *                              Technology (Skoltech), Russia. All rights reserved.
 *
 * NNHaul is a task-based dynamic execution engine. This file implements
 * simulate-only mode and the reusable PlanSimulator.
 *
 * @file src/simulate.cc
 * @version 2.0.0
 * */

// SPDX-License-Identifier: MIT

#include "engine.hh"
#include "planner_api.hh"
#include <nnhaul/profile.hh>
#include <fstream>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <nnhaul/plan_simulator.hh>

namespace nnhaul
{

namespace
{

std::atomic<bool> g_simulate_requested{false};
std::atomic<double> g_sim_default{0.0};
std::atomic<bool> g_sim_default_set{false};

bool env_truthy(char const *name)
{
    char const *e = std::getenv(name);
    if (e == nullptr || *e == '\0')
    {
        return false;
    }
    return std::atoi(e) != 0;
}

//! The catchable NNHAUL_CHUNK_SIZE_MB validation init() runs (the
//! cached chunk_class() aborts instead).
void validate_chunk_env()
{
    char const *knob = std::getenv("NNHAUL_CHUNK_SIZE_MB");
    if (knob == nullptr || *knob == '\0')
    {
        return;
    }
    char *end = nullptr;
    errno = 0;
    long const parsed = std::strtol(knob, &end, 10);
    bool const bad = end == knob || *end != '\0' || errno == ERANGE ||
        parsed <= 0 ||
        static_cast<unsigned long>(parsed) >
            std::numeric_limits<std::size_t>::max() >> 20 ||
        (static_cast<std::size_t>(parsed) &
            (static_cast<std::size_t>(parsed) - 1)) != 0;
    if (bad)
    {
        throw Error(std::string("nnhaul: NNHAUL_CHUNK_SIZE_MB=") + knob +
                    " is not a positive power-of-two number of MiB");
    }
}

//! NNHAUL_SIM_DEFAULT: the explicit fallback for an unmodeled
//! (task, node) / channel, in MICROSECONDS. 0 means "no fallback" (the
//! loud census).
double sim_default()
{
    if (g_sim_default_set.load(std::memory_order_relaxed) &&
        g_sim_default.load(std::memory_order_relaxed) != 0.0)
    {
        // A nonzero explicit value wins; 0 clears the override so the
        // documented NNHAUL_SIM_DEFAULT environment value can apply.
        return g_sim_default.load(std::memory_order_relaxed);
    }
    char const *e = std::getenv("NNHAUL_SIM_DEFAULT");
    if (e == nullptr || *e == '\0')
    {
        return 0.0;
    }
    char *end = nullptr;
    errno = 0;
    double const v = std::strtod(e, &end);
    if (end == e || *end != '\0' || errno == ERANGE ||
        !std::isfinite(v) || v < 0.0)
    {
        throw Error("NNHAUL_SIM_DEFAULT must be a finite non-negative "
                    "number of microseconds");
    }
    constexpr double kMaxMicrosec = 1.0e12;
    if (v > kMaxMicrosec)
    {
        throw Error("NNHAUL_SIM_DEFAULT is above the supported ceiling "
                    "(1e12 microseconds)");
    }
    return v;
}

//! Parse NNHAUL_SIM_PEERS: absent or "all" = every directed device
//! pair; "none" = no device-device pair; otherwise "a>b,c>d".
std::vector<std::uint8_t> sim_peer_matrix(std::size_t devices)
{
    std::vector<std::uint8_t> peer(devices * devices, 0);
    char const *e = std::getenv("NNHAUL_SIM_PEERS");
    std::string spec = (e == nullptr || *e == '\0') ? "all" : e;
    if (spec == "all")
    {
        std::fill(peer.begin(), peer.end(), std::uint8_t{1});
        return peer;
    }
    if (spec == "none")
    {
        return peer;
    }
    std::size_t pos = 0;
    while (pos < spec.size())
    {
        std::size_t const comma = spec.find(',', pos);
        std::string const item = spec.substr(pos,
            comma == std::string::npos ? std::string::npos : comma - pos);
        std::size_t const arrow = item.find('>');
        if (arrow == std::string::npos)
        {
            throw Error("NNHAUL_SIM_PEERS: '" + item +
                        "' is not 'src>dst'");
        }
        std::string const as = item.substr(0, arrow);
        std::string const bs = item.substr(arrow + 1);
        char *ae = nullptr;
        char *be = nullptr;
        errno = 0;
        long const a = std::strtol(as.c_str(), &ae, 10);
        long const b = std::strtol(bs.c_str(), &be, 10);
        bool const bad = ae == as.c_str() || *ae != '\0' ||
            be == bs.c_str() || *be != '\0' || a < 0 || b < 0 ||
            static_cast<std::size_t>(a) >= devices ||
            static_cast<std::size_t>(b) >= devices || a == b;
        if (bad)
        {
            throw Error("NNHAUL_SIM_PEERS: '" + item +
                        "' is not 'src>dst' over nodes 0.." +
                        std::to_string(devices - 1) +
                        " with src != dst");
        }
        peer[static_cast<std::size_t>(a) * devices +
            static_cast<std::size_t>(b)] = 1;
        pos = comma == std::string::npos ? spec.size() : comma + 1;
    }
    return peer;
}


std::string render_op(PlanOp const &op)
{
    switch (op.kind)
    {
    case PlanOpKind::Link:
        return "LINK tile " + std::to_string(op.u.link.tile) + " chunk " +
            std::to_string(op.u.link.index) + " -> node " +
            std::to_string(op.u.link.node) + "." +
            std::to_string(op.u.link.chunk);
    case PlanOpKind::Unlink:
        return "UNLINK tile " + std::to_string(op.u.unlink.tile) + " chunk " +
            std::to_string(op.u.unlink.index) + " node " +
            std::to_string(op.u.unlink.node) + "." +
            std::to_string(op.u.unlink.chunk);
    case PlanOpKind::Copy:
        return "COPY tile " + std::to_string(op.u.copy.tile) + " chunk " +
            std::to_string(op.u.copy.index) + " " +
            std::to_string(op.u.copy.src.node) + "." +
            std::to_string(op.u.copy.src.chunk) + " -> " +
            std::to_string(op.u.copy.dst.node) + "." +
            std::to_string(op.u.copy.dst.chunk);
    case PlanOpKind::TileOp:
        return "TILE_OP task " + std::to_string(op.u.tile_op.task) +
            " on node " + std::to_string(op.u.tile_op.node);
    }
    return "?";
}

std::string census_full_text(Census const &c)
{
    std::string s = "simulate census: " + c.fault;
    if (!c.inputs.empty())
    {
        s += "\n" + c.inputs;
    }
    s += "\nentry bindings: " + std::to_string(c.entry.size());
    s += "\nops prefix: " + std::to_string(c.prefix.size());
    for (SegmentSnapshot const &seg : c.fold)
    {
        s += "\nfold node=" + std::to_string(seg.node) + " pool=" +
            std::to_string(seg.pool) + " bindings=" +
            std::to_string(seg.bindings.size()) + " free=" +
            std::to_string(seg.free_list.size());
    }
    return s;
}

} // namespace

std::vector<std::uint8_t> engine_sim_peer_matrix(int ncuda)
{
    if (ncuda < 1)
    {
        return {};
    }
    return sim_peer_matrix(static_cast<std::size_t>(ncuda));
}

double engine_sim_default_value()
{
    return sim_default();
}

bool simulation_mode_requested()
{
    return g_simulate_requested.load(std::memory_order_relaxed) ||
        env_truthy("NNHAUL_SIMULATE");
}

void engine_init_simulated(int ncuda,
    std::vector<std::uint8_t> const &peer,
    std::size_t cpu_cap_bytes,
    std::size_t cuda_cap_bytes_each)
{
    RuntimeState &R = *rt;
    (void)sim_default(); // loud on a malformed NNHAUL_SIM_DEFAULT
    warn_retired_knobs();
    R.generation = g_runtime_generation.fetch_add(
        1, std::memory_order_relaxed) + 1;
    if (ncuda < 1)
    {
        throw Error("nnhaul::init_simulated: ncuda must be at least 1 "
                    "(device nodes 0..k-1 plus the host)");
    }
    if (ncuda > 255)
    {
        throw Error("nnhaul::init_simulated: ncuda > 255 does not fit NodeId");
    }
    std::size_t const devices = static_cast<std::size_t>(ncuda);
    std::vector<std::uint8_t> matrix;
    if (peer.empty())
    {
        matrix.assign(devices * devices, std::uint8_t{1});
    }
    else
    {
        if (peer.size() != devices * devices)
        {
            throw Error("nnhaul::init_simulated: peer has " +
                        std::to_string(peer.size()) + " entries, expected " +
                        std::to_string(devices * devices));
        }
        matrix = peer;
    }

    {
        if (profile_enabled())
        {
            R.profile_path = profile_path();
            if (!R.profile_path.empty())
            {
                reload_profile_from_env();
            }
        }
    }
    R.profile_generation = Profile::global().generation();
    R.simulated_mode = true;
    R.next_plan_seq = 0;
    R.batch_counter = 0;
    R.model_read_only = false;
    R.simulation_faulted = false;
    R.sim_last_batch = 0;
    R.sim_last_plan_seq = 0;
    R.simulated_ops = 0;
    R.sim_plans.clear();
    R.sim_pass.reset();
    R.sim_derivation.reset();

    std::size_t const host_limit = HostPool::resolve_limit_blocks(cpu_cap_bytes);
    std::vector<std::size_t> limits;
    limits.reserve(devices + 1);
    for (std::size_t d = 0; d < devices; ++d)
    {
        std::size_t bytes = 0;
        try
        {
            bytes = CudaExecLane::suggest_limit_bytes(
                static_cast<int>(d), cuda_cap_bytes_each, 0);
        }
        catch (std::exception const &e)
        {
            throw Error(e.what());
        }
        limits.push_back(bytes == 0 ? 0 : bytes / chunk_class_bytes());
    }
    limits.push_back(host_limit);

    auto prealloc_blocks = [](char const *knob) -> std::size_t {
        std::size_t const mib = prealloc_mib(knob);
        return mib == 0 ? 0
                        : std::max<std::size_t>(
                              1, (mib << 20) / chunk_class_bytes());
    };
    std::size_t const prealloc_cuda = prealloc_blocks(
        "NNHAUL_PREALLOC_CUDA_MEM");
    std::size_t const prealloc_cpu = prealloc_blocks(
        "NNHAUL_PREALLOC_CPU_MEM");
    std::vector<std::size_t> cardinalities(devices, prealloc_cuda);
    cardinalities.push_back(prealloc_cpu);
    for (std::size_t n = 0; n < cardinalities.size(); ++n)
    {
        if (limits[n] != 0 && cardinalities[n] > limits[n])
        {
            throw Error("nnhaul::init_simulated: preallocation of node " +
                        std::to_string(n) + " exceeds its soft limit (" +
                        std::to_string(cardinalities[n]) + " > " +
                        std::to_string(limits[n]) + " chunks)");
        }
    }

    R.inv = std::make_unique<NodeInventory>(
        devices, cardinalities, matrix, limits);
    // The same planner selection as execute mode: NNHAUL_PLANNER must be
    // honored or the simulated plan is a different program.
    R.planner_plugin = planner::load_from_env();
    R.default_cuda_node = 0;
    R.default_cpu_node = R.inv->host_id();
    R.seed.clear();
    R.sim_derivation = std::make_unique<Derivation>(*R.inv);

    for (HandleImpl *impl : handle_registry_snapshot())
    {
        R.tiles.add(impl->tile_id, impl->nbytes);
        R.live_tiles.emplace(impl->tile_id, impl);
    }

    std::size_t const lanes = R.inv->lane_count();
    std::fprintf(stderr,
        "[nnhaul] init (simulate): %d device(s), %zu lanes, %zu peer "
        "bit(s)\n",
        ncuda, lanes, static_cast<std::size_t>(
            std::count(matrix.begin(), matrix.end(), std::uint8_t{1})));
}

void engine_validate_sim_model(RuntimeState &R, Plan const &plan,
    CheckInput const &checked)
{
    for (std::size_t p = 0; p < plan.queue.size(); ++p)
    {
        PlanOp const &op = plan.queue[p];
        std::string missing;
        if (op.kind == PlanOpKind::TileOp)
        {
            if (R.task_codelet.find(op.u.tile_op.task) ==
                R.task_codelet.end())
            {
                throw Error("simulate: TILE_OP at position " +
                            std::to_string(p) +
                            " names an unregistered task symbol");
            }
            double microsec = 0.0;
            if (!engine_sim_task_cost(R, op.u.tile_op.task,
                    op.u.tile_op.node, microsec))
            {
                missing = "TILE_OP task " +
                    std::to_string(op.u.tile_op.task) + " on node " +
                    std::to_string(op.u.tile_op.node);
            }
        }
        else if (op.kind == PlanOpKind::Copy)
        {
            LaneId const lane = R.inv->lane_of_chan(
                op.u.copy.src.node, op.u.copy.dst.node);
            double rate = 0.0;
            if (!engine_sim_channel_rate(R, lane, rate))
            {
                missing = "COPY channel " +
                    std::to_string(op.u.copy.src.node) + "->" +
                    std::to_string(op.u.copy.dst.node);
            }
        }
        if (missing.empty())
        {
            continue;
        }

        Census c;
        c.fault = "duration-model-miss at position " + std::to_string(p) +
            ": " + render_op(op);
        c.op = op;
        c.entry = plan.entry;
        c.prefix.assign(plan.queue.begin(),
            plan.queue.begin() + static_cast<std::ptrdiff_t>(p));
        CheckInput ci = checked;
        ci.plan = &plan;
        ci.fold_limit = p;
        CheckResult const pref = check(ci);
        if (pref.pass)
        {
            c.fold = pref.fold;
        }
        else if (pref.census.has_value())
        {
            c.fold = pref.census->fold;
        }
        c.inputs = "plan_seq=" + std::to_string(plan.plan_seq) +
            "\nmissing: " + missing + "\n";
        std::string const msg = census_full_text(c);
        std::fprintf(stderr, "nnhaul: %s\n", msg.c_str());
        R.set_error(msg);
        throw Error(msg);
    }
}

SimulationResult engine_simulation_result(RuntimeState &R)
{
    SimulationResult out;
    if (!R.simulated_mode || !R.sim_pass)
    {
        return out;
    }
    out.has_plans = !R.sim_plans.empty();
    out.run_makespan = R.sim_pass->run_makespan();
    out.run_makespan_rmse = R.sim_pass->run_makespan_rmse();
    out.last_batch = R.sim_last_batch;
    out.last_plan_seq = R.sim_last_plan_seq;
    out.plans = R.sim_plans;

    // The pass's trace is plans concatenated in issue order; walk the
    // per-plan record counts to stamp plan_seq.
    std::vector<SimTraceRecord> const &trace = R.sim_pass->trace();
    out.trace.reserve(trace.size());
    std::size_t at = 0;
    for (PlanSim const &ps : R.sim_plans)
    {
        std::size_t const end = std::min(trace.size(), at + ps.record_count);
        for (; at < end; ++at)
        {
            SimTraceRecord const &r = trace[at];
            SimOp op;
            op.plan_seq = ps.plan_seq;
            op.position = r.op_position;
            op.kind = r.kind == PlanOpKind::Copy ? SimOpKind::Copy
                                                 : SimOpKind::TileOp;
            op.lane = static_cast<int>(r.lane);
            op.start = r.start;
            op.end = r.end;
            op.rmse = r.rmse;
            out.trace.push_back(std::move(op));
        }
    }

    // Build the frames from the attributed trace so every record keeps
    // its plan_seq.
    SimSwimlanes const full_frame = R.sim_pass->swimlanes(LaneFrame::Full);
    SimSwimlanes const touched_frame =
        R.sim_pass->swimlanes(LaneFrame::TouchedSoFar);
    auto build = [&](SimSwimlanes const &frame) {
        std::vector<SimLane> rows;
        rows.reserve(frame.lanes.size());
        for (SimLaneSegments const &row : frame.lanes)
        {
            SimLane lane;
            lane.lane = static_cast<int>(row.lane);
            lane.name = R.inv->lane_name(row.lane);
            for (SimOp const &op : out.trace)
            {
                if (op.lane == lane.lane)
                {
                    lane.segments.push_back(op);
                }
            }
            rows.push_back(std::move(lane));
        }
        return rows;
    };
    out.lanes_full = build(full_frame);
    out.lanes_touched = build(touched_frame);
    out.swimlanes_full = R.sim_pass->render_swimlanes(LaneFrame::Full);
    out.swimlanes_touched =
        R.sim_pass->render_swimlanes(LaneFrame::TouchedSoFar);
    return out;
}

// ---------------------------------------------------------------------------
// The public single-plan simulator.
// ---------------------------------------------------------------------------

namespace simulate
{

struct PlanSimulator::Impl
{
    Inventory inventory;
    std::unordered_map<TileId, std::size_t> tile_bytes;
    std::vector<PlanOp> ops;
    std::vector<std::size_t> growth;
    std::vector<EntryBinding> entry;
    std::vector<EntryBinding> exit;
    std::vector<EntryBinding> checked_exit;
    std::unordered_map<TaskId, std::string> task_keys;
    PlanStats stats;

};

PlanSimulator::PlanSimulator(Inventory inventory) :
    impl_(std::make_unique<Impl>())
{
    impl_->inventory = std::move(inventory);
    // Load NNHAUL_PROFILE_PATH before the compiler enumerates keys; the
    // call is idempotent with run().
    load_profile_from_env_once();
}

PlanSimulator::~PlanSimulator() = default;

PlanSimulator::PlanSimulator(PlanSimulator &&) noexcept = default;
PlanSimulator &PlanSimulator::operator=(PlanSimulator &&) noexcept = default;

void PlanSimulator::set_task_key(TaskId task, std::string base)
{
    // A key enumerated from profile_task_keys() carries one node. Strip
    // that suffix so the same TaskId is priced at its own node on every
    // occurrence; run() appends the suffix.
    std::size_t const at = base.rfind("@node=");
    if (at != std::string::npos && at + 6 < base.size())
    {
        bool digits = true;
        for (std::size_t i = at + 6; i < base.size(); ++i)
        {
            if (base[i] < '0' || base[i] > '9')
            {
                digits = false;
                break;
            }
        }
        if (digits)
        {
            base.erase(at);
        }
    }
    impl_->task_keys[task] = std::move(base);
}

void PlanSimulator::add_tile(TileId tile, std::size_t nbytes)
{
    auto const it = impl_->tile_bytes.find(tile);
    if (it != impl_->tile_bytes.end() && it->second != nbytes)
    {
        throw Error("PlanSimulator::add_tile: tile " +
                    std::to_string(tile) + " re-registered with different "
                    "bytes");
    }
    impl_->tile_bytes[tile] = nbytes;
}

void PlanSimulator::link(TileId tile, ChunkIndex index, NodeId node,
    ChunkId chunk)
{
    impl_->ops.push_back(make_link(tile, index, node, chunk));
}

void PlanSimulator::unlink(TileId tile, ChunkIndex index, NodeId node,
    ChunkId chunk)
{
    impl_->ops.push_back(make_unlink(tile, index, node, chunk));
}

void PlanSimulator::copy(TileId tile, ChunkIndex index, ChunkLoc src,
    ChunkLoc dst)
{
    impl_->ops.push_back(make_copy(tile, index, src, dst));
}

void PlanSimulator::tile_op(TaskId task, NodeId node,
    std::vector<Operand> const &operands)
{
    impl_->ops.push_back(make_tile_op(task, node, operands));
}

void PlanSimulator::grow(NodeId node, std::size_t cardinality)
{
    std::size_t const n = static_cast<std::size_t>(node);
    if (n >= impl_->inventory.device_count + 1)
    {
        throw Error("PlanSimulator::grow: node " + std::to_string(node) +
                    " is outside the inventory");
    }
    if (impl_->growth.size() <= n)
    {
        impl_->growth.resize(n + 1, 0);
    }
    impl_->growth[n] = std::max(impl_->growth[n], cardinality);
}

void PlanSimulator::set_entry(std::vector<EntryBinding> const &entry)
{
    impl_->entry = entry;
    std::sort(impl_->entry.begin(), impl_->entry.end(),
        [](EntryBinding const &a, EntryBinding const &b) {
            return a.node != b.node ? a.node < b.node : a.chunk < b.chunk;
        });
}

std::vector<EntryBinding> PlanSimulator::predicted_exit() const
{
    return impl_->exit;
}

std::vector<EntryBinding> PlanSimulator::checked_exit() const
{
    return impl_->checked_exit;
}

void PlanSimulator::set_exit(std::vector<EntryBinding> const &exit)
{
    impl_->exit = exit;
}

void PlanSimulator::set_stats(PlanStats const &stats)
{
    impl_->stats = stats;
}

void PlanSimulator::reset()
{
    impl_->ops.clear();
    impl_->growth.clear();
    impl_->entry.clear();
    impl_->exit.clear();
    impl_->checked_exit.clear();
    impl_->stats = PlanStats{};
}

SimulationResult PlanSimulator::run(std::uint64_t plan_seq) const
try
{
    impl_->checked_exit.clear();
    // A compiler-only process has no engine init to load the knob.
    load_profile_from_env_once();
    Inventory const &cfg = impl_->inventory;
    std::size_t const devices = cfg.device_count;
    if (devices < 1)
    {
        throw Error("PlanSimulator: device_count must be at least 1");
    }
    std::size_t const nodes = devices + 1;
    std::vector<std::uint8_t> peer;
    if (cfg.peer.empty())
    {
        peer.assign(devices * devices, std::uint8_t{1});
    }
    else
    {
        if (cfg.peer.size() != devices * devices)
        {
            throw Error("PlanSimulator: peer matrix size mismatch");
        }
        peer = cfg.peer;
    }
    std::vector<std::size_t> limits(nodes, 0);
    for (std::size_t n = 0;
         n < cfg.pool_limits.size() && n < nodes; ++n)
    {
        limits[n] = cfg.pool_limits[n];
    }
    std::vector<std::size_t> cardinalities(nodes, 0);
    for (std::size_t n = 0;
         n < cfg.pool_chunks.size() && n < nodes; ++n)
    {
        cardinalities[n] = cfg.pool_chunks[n];
    }
    for (std::size_t n = 0; n < impl_->growth.size() && n < nodes; ++n)
    {
        if (impl_->growth[n] <= cardinalities[n])
        {
            continue; // the engine also only grows on want > card
        }
        if (limits[n] != 0 && impl_->growth[n] > limits[n])
        {
            throw Error("PlanSimulator: node " + std::to_string(n) +
                        " asks " + std::to_string(impl_->growth[n]) +
                        " chunks, above its soft limit of " +
                        std::to_string(limits[n]));
        }
        // Execute's growth event tops a soft-limited pool up to its
        // limit; an unlimited pool takes the plan's ask. Mirror both.
        cardinalities[n] = limits[n] != 0 ? limits[n]
                                          : impl_->growth[n];
    }
    for (std::size_t n = 0; n < nodes; ++n)
    {
        if (limits[n] != 0 && cardinalities[n] > limits[n])
        {
            throw Error("PlanSimulator: node " + std::to_string(n) +
                        " has " + std::to_string(cardinalities[n]) +
                        " chunks, above its soft limit of " +
                        std::to_string(limits[n]));
        }
    }

    NodeInventory inv(devices, cardinalities, peer, limits);
    TileTable tiles;
    for (auto const &kv : impl_->tile_bytes)
    {
        tiles.add(kv.first, kv.second);
    }

    Plan plan;
    plan.plan_seq = plan_seq;
    plan.entry = impl_->entry;
    plan.queue = impl_->ops;
    plan.growth = impl_->growth;

    // The same checker the engine runs before any plan executes: entry
    // bindings, chunk ranges, unknown tiles, copy legality, and the
    // TILE_OP correspondence. An invalid candidate is rejected here.
    std::vector<SeqTask> seq;
    ExecutabilityTable runnable;
    {
        std::map<TaskId, std::set<NodeId>> task_nodes;
        for (PlanOp const &op : plan.queue)
        {
            if (op.kind != PlanOpKind::TileOp)
            {
                continue;
            }
            SeqTask st;
            st.task = op.u.tile_op.task;
            std::set<TileId> seen;
            for (Operand const &o : op.operands)
            {
                if (seen.insert(o.tile).second)
                {
                    st.operands.push_back(TileAccess{o.tile, o.access});
                }
            }
            seq.push_back(std::move(st));
            task_nodes[op.u.tile_op.task].insert(op.u.tile_op.node);
        }
        for (auto const &kv : task_nodes)
        {
            runnable.add(kv.first,
                std::vector<NodeId>(kv.second.begin(), kv.second.end()));
        }
    }
    CheckInput in;
    in.plan = &plan;
    in.inventory = &inv;
    in.tiles = &tiles;
    in.runnable = &runnable;
    in.task_sequence = &seq;
    in.chain = impl_->entry;
    CheckResult const verdict = check(in);
    if (!verdict.pass)
    {
        std::string msg = "PlanSimulator: check-time census: ";
        msg += verdict.census.has_value() ? verdict.census->fault
                                          : verdict.fault;
        if (verdict.census.has_value() && !verdict.census->inputs.empty())
        {
            msg += "\n" + verdict.census->inputs;
        }
        throw Error(msg);
    }
    impl_->checked_exit = verdict.exit;

    Derivation deriv(inv);
    PlanDerivation const d = deriv.run(plan);

    ::nnhaul::DurationModel internal;
    internal.channel_bytes_per_us.assign(inv.lane_count(), 0);
    internal.channel_rate_rmse.assign(inv.lane_count(), 0.0);
    double const fallback = sim_default();
    for (PlanOp const &op : plan.queue)
    {
        if (op.kind == PlanOpKind::TileOp)
        {
            auto key = impl_->task_keys.find(op.u.tile_op.task);
            std::string base = key != impl_->task_keys.end()
                ? key->second
                : "task=" + std::to_string(op.u.tile_op.task);
            // A key enumerated from profile_task_keys() already carries
            // the node; accept it verbatim instead of appending a second
            // suffix and silently missing.
            std::string const full = base.find("@node=") != std::string::npos
                ? base
                : base + "@node=" + std::to_string(op.u.tile_op.node);
            auto cost = Profile::global().task(full);
            if (!cost && base.rfind("codelet=", 0) == 0)
            {
                // Same wildcard the engine uses: a codelet-name entry
                // without its shape set covers every shape on that node.
                std::size_t const end = base.find_first_of(";@", 8);
                std::string const cname = base.substr(8, end ==
                    std::string::npos ? std::string::npos : end - 8);
                cost = Profile::global().task(
                    "codelet=" + cname + "@node=" +
                    std::to_string(op.u.tile_op.node));
            }
            if (cost)
            {
                std::uint64_t const k =
                    (static_cast<std::uint64_t>(op.u.tile_op.task) << 8) |
                    op.u.tile_op.node;
                double const dm = cost->mean();
                if (!std::isfinite(dm) || dm < 0.0)
                {
                    throw Error("PlanSimulator: profile mean is not a "
                                "representable duration");
                }
                internal.task_node[k] = dm;
                internal.task_node_rmse[k] = cost->rmse();
            }
            else if (fallback != 0.0)
            {
                std::uint64_t const k =
                    (static_cast<std::uint64_t>(op.u.tile_op.task) << 8) |
                    op.u.tile_op.node;
                internal.task_node[k] = fallback;
                internal.task_node_rmse[k] = 0.0;
            }
        }
    }
    for (LaneId lane = 0; lane < inv.lane_count(); ++lane)
    {
        if (auto c = Profile::global().channel(inv.lane_name(lane));
            c && std::isfinite(c->mean_rate()) &&
            c->mean_rate() > 0.0)
        {
            internal.channel_bytes_per_us[lane] = c->mean_rate();
            internal.channel_rate_rmse[lane] = c->rmse_rate();
        }
    }

    internal.copy_fallback = fallback;

    TimingPass pass(inv, internal, &tiles);
    PlanTiming timings;
    try
    {
        timings = pass.run_plan(plan, d.owed_set);
    }
    catch (std::exception const &e)
    {
        throw Error(e.what());
    }

    SimulationResult out;
    out.has_plans = true;
    out.last_batch = 0; // a compiler candidate is not a user batch
    out.last_plan_seq = plan_seq;
    out.run_makespan = pass.run_makespan();
    out.run_makespan_rmse = pass.run_makespan_rmse();
    out.plans.push_back(PlanSim{plan_seq, timings.local_makespan,
        timings.local_makespan_rmse, timings.records.size()});

    std::vector<SimTraceRecord> const &trace = pass.trace();
    for (std::size_t i = 0; i < trace.size(); ++i)
    {
        SimTraceRecord const &r = trace[i];
        SimOp op;
        op.plan_seq = plan_seq;
        op.position = r.op_position;
        op.kind = r.kind == PlanOpKind::Copy ? SimOpKind::Copy
                                             : SimOpKind::TileOp;
        op.lane = static_cast<int>(r.lane);
        op.start = r.start;
        op.end = r.end;
        op.rmse = r.rmse;
        out.trace.push_back(std::move(op));
    }

    auto build = [&](LaneFrame frame) {
        std::vector<SimLane> rows;
        SimSwimlanes const frame_rows = pass.swimlanes(frame);
        rows.reserve(frame_rows.lanes.size());
        for (SimLaneSegments const &row : frame_rows.lanes)
        {
            SimLane lane;
            lane.lane = static_cast<int>(row.lane);
            lane.name = inv.lane_name(row.lane);
            for (SimOp const &op : out.trace)
            {
                if (op.lane == lane.lane)
                {
                    lane.segments.push_back(op);
                }
            }
            rows.push_back(std::move(lane));
        }
        return rows;
    };
    out.lanes_full = build(LaneFrame::Full);
    out.lanes_touched = build(LaneFrame::TouchedSoFar);
    out.swimlanes_full = pass.render_swimlanes(LaneFrame::Full);
    out.swimlanes_touched = pass.render_swimlanes(LaneFrame::TouchedSoFar);
    return out;
}
catch (Error const &)
{
    throw;
}
catch (std::exception const &e)
{
    throw Error(e.what());
}

std::string PlanSimulator::lane_name(int lane) const
{
    std::size_t const devices = impl_->inventory.device_count;
    if (devices < 1)
    {
        return "?";
    }
    std::vector<std::uint8_t> peer;
    if (impl_->inventory.peer.empty())
    {
        peer.assign(devices * devices, std::uint8_t{1});
    }
    else
    {
        peer = impl_->inventory.peer;
    }
    std::vector<std::size_t> card(devices + 1, 0);
    NodeInventory inv(devices, card, peer);
    if (lane < 0 || static_cast<std::size_t>(lane) >= inv.lane_count())
    {
        return "?";
    }
    return inv.lane_name(static_cast<LaneId>(lane));
}

} // namespace simulate

void set_simulation_mode(bool enabled)
{
    std::lock_guard<std::mutex> lock(api_mu);
    if (rt != nullptr)
    {
        throw Error("nnhaul::set_simulation_mode: a runtime is already "
                    "initialized");
    }
    g_simulate_requested.store(enabled, std::memory_order_relaxed);
}

void clear_simulation_request()
{
    // shutdown() already holds api_mu; do not re-enter the public setter.
    g_simulate_requested.store(false, std::memory_order_relaxed);
}

bool simulation_requested()
{
    return simulation_mode_requested();
}

bool simulation_mode_pinned()
{
    return g_simulate_requested.load(std::memory_order_relaxed);
}

void set_simulation_default(double microsec)
{
    if (!std::isfinite(microsec) || microsec < 0.0)
    {
        throw Error("set_simulation_default must be a finite non-negative "
                    "number of microseconds");
    }
    if (microsec > 1.0e12)
    {
        throw Error("set_simulation_default is above the supported "
                    "ceiling (1e12 microseconds)");
    }
    g_sim_default.store(microsec, std::memory_order_relaxed);
    g_sim_default_set.store(true, std::memory_order_relaxed);
}

bool is_simulated()
{
    RuntimeState *R = rt.get();
    if (R == nullptr)
    {
        return false;
    }
    std::lock_guard<std::mutex> lock(R->mu);
    return R->simulated_mode;
}

SimulationResult simulation_result()
{
    RuntimeState *R = rt.get();
    if (R == nullptr)
    {
        return SimulationResult{};
    }
    std::lock_guard<std::mutex> lock(R->mu);
    return engine_simulation_result(*R);
}

void init_simulated(int ncuda, std::vector<std::uint8_t> const &peer,
    std::size_t cpu_cap_bytes, std::size_t cuda_cap_bytes_each)
{
    std::lock_guard<std::mutex> lock(api_mu);
    if (rt != nullptr)
    {
        throw Error("nnhaul::init was already called");
    }
    if (ncuda < 1)
    {
        throw Error("nnhaul::init_simulated needs ncuda >= 1");
    }
    validate_chunk_env();
    (void)chunk_class();
    (void)sim_default(); // loud on a malformed NNHAUL_SIM_DEFAULT
    rt = std::make_unique<RuntimeState>();
    try
    {
        engine_init_simulated(ncuda, peer, cpu_cap_bytes,
            cuda_cap_bytes_each);
    }
    catch (...)
    {
        rt.reset();
        throw;
    }
}

} // namespace nnhaul
