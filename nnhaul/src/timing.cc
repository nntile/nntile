/*! @copyright (c) 2026-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *
 * NNHaul is a task-based dynamic execution engine. This file is the
 * timing pass's arithmetic: the lane clocks, the start and end rules,
 * the owed-end registry and its displacement retirement, the census-
 * style duration-model-miss, and the swimlane frames.
 *
 * @file src/timing.cc
 * The acts behind src/timing.hh: TimingPass's construction at cold
 * start (every lane clock zero), run_plan's per-op walk — lane_of_op,
 * the modeled duration (carries() first, the model's throwing lookup
 * the belt), the start rule's maximum over the lane clock and every
 * folded owed end, the end rule, the trace append, the local makespan —
 * retire()'s displacement drop, the run makespan over ALL lane clocks,
 * and the swimlane record and text render over the Full and TouchedSoFar
 * frames. Pure arithmetic: no device, no event, no runtime fact, no
 * scheduling, nothing written into a Plan.
 *
 * @version 2.0.0
 * */

// SPDX-License-Identifier: MIT

#include "timing.hh"

#include <stdexcept>
#include <cmath>
#include <limits>
#include <string>
#include <unordered_set>
#include <utility>

namespace nnhaul
{

namespace
{

char const *kind_name(PlanOpKind k)
{
    switch (k)
    {
    case PlanOpKind::Link:
        return "link";
    case PlanOpKind::Unlink:
        return "unlink";
    case PlanOpKind::Copy:
        return "copy";
    case PlanOpKind::TileOp:
        return "tile_op";
    }
    return "?";
}

std::string where(std::uint64_t plan_seq, std::size_t position)
{
    return "plan " + std::to_string(plan_seq) + " position " +
        std::to_string(position);
}

std::string ref_decode(OpRef r)
{
    return "(plan " + std::to_string(r >> 32) + ", position " +
        std::to_string(r & 0xffffffffu) + ")";
}

// The modeled duration of one lane-carrying op: D(task, node) for a
// TILE_OP, ceil(occupied span / R) for a COPY over its channel lane
// (chunk_class_bytes() / R when no tile table is supplied).
// Completeness is checked up front: carries() first, then a
// duration-model-miss — the model's own throwing lookup is the belt
// (plan.cc), never the serviced path.
std::uint64_t modeled_duration(PlanOp const &op, LaneId lane,
    NodeInventory const &inv, DurationModel const &model,
    std::uint64_t plan_seq, std::size_t position,
    TileTable const *tiles)
{
    if (op.kind == PlanOpKind::TileOp)
    {
        TaskId const t = op.u.tile_op.task;
        NodeId const n = op.u.tile_op.node;
        if (!model.carries(t, n))
        {
            throw std::runtime_error(
                "duration-model-miss: D(task " + std::to_string(t) +
                ", node " + std::to_string(n) + ") at " +
                where(plan_seq, position) + " - the duration model "
                "carries no (task, node) entry");
        }
        return model.d_ns(t, n);
    }
    // PlanOpKind::Copy: the only other lane-carrying kind.
    std::uint64_t const span = tiles != nullptr &&
            tiles->carries(op.u.copy.tile)
        ? tile_chunk_span(tiles->nbytes(op.u.copy.tile), op.u.copy.index)
        : chunk_class_bytes();
    if (!model.carries_channel(lane))
    {
        if (model.copy_fallback_ns != 0)
        {
            if (span != 0 &&
                model.copy_fallback_ns >
                    std::numeric_limits<std::uint64_t>::max() / span)
            {
                throw std::runtime_error(
                    "simulate fallback duration overflows the clock");
            }
            std::uint64_t const scaled = span * model.copy_fallback_ns;
            std::uint64_t const cls = chunk_class_bytes();
            return scaled / cls + (scaled % cls != 0 ? 1 : 0);
        }
        throw std::runtime_error("duration-model-miss: rate of " +
            inv.lane_name(lane) + " at " + where(plan_seq, position) +
            " - the duration model carries no channel rate");
    }
    double const rate = model.channel_bytes_per_ns[lane];
    if (span == 0)
    {
        return 0;
    }
    if (!(rate > 0.0) || !std::isfinite(rate))
    {
        throw std::runtime_error("duration-model-invalid: rate of " +
            inv.lane_name(lane) + " at " + where(plan_seq, position));
    }
    if (tiles != nullptr && tiles->carries(op.u.copy.tile))
    {
        double const duration =
            std::ceil(static_cast<double>(span) / rate);
        if (!std::isfinite(duration) ||
            duration >= static_cast<double>(
                std::numeric_limits<std::uint64_t>::max()))
        {
            throw std::runtime_error(
                "simulate duration overflows the clock at " +
                where(plan_seq, position));
        }
        return static_cast<std::uint64_t>(duration);
    }
    return model.copy_ns(lane);
}

double modeled_duration_rmse(PlanOp const &op, LaneId lane,
    DurationModel const &model, std::uint64_t mean_ns)
{
    if (op.kind == PlanOpKind::TileOp)
    {
        auto const it = model.task_node_rmse_ns.find(
            (static_cast<std::uint64_t>(op.u.tile_op.task) << 8) |
            op.u.tile_op.node);
        return it == model.task_node_rmse_ns.end() ? 0.0 : it->second;
    }
    if (lane >= model.channel_rate_rmse.size())
    {
        return 0.0;
    }
    double const rate = lane < model.channel_bytes_per_ns.size()
        ? model.channel_bytes_per_ns[lane] : 0.0;
    if (!(rate > 0.0))
    {
        return 0.0;
    }
    return static_cast<double>(mean_ns) *
        (model.channel_rate_rmse[lane] / rate);
}

} // namespace

// ---- the timing pass  ----

TimingPass::TimingPass(NodeInventory const &inv, DurationModel const &model,
    TileTable const *tiles)
    : inv_(&inv), model_(&model), tiles_(tiles)
{
    // Cold start: every lane clock zero, run-absolute; the touched
    // union empty. The lane set is inventory truth, static for the run.
    lane_clock_.assign(inv.lane_count(), 0);
    lane_clock_rmse_.assign(inv.lane_count(), 0.0);
    touched_.assign(inv.lane_count(), false);
}

PlanTiming TimingPass::run_plan(Plan const &plan,
    std::vector<std::vector<OpRef>> const &owed_sets)
{
    // Issue order: plan_seq packs into every OpRef, so a repeated or
    // regressed seq would collide entries of the owed-end registry -
    // loud, never a silent overwrite.
    if (have_plan_ && plan.plan_seq <= last_plan_seq_)
    {
        throw std::runtime_error("timing pass: plan_seq " +
            std::to_string(plan.plan_seq) + " does not follow plan_seq " +
            std::to_string(last_plan_seq_) +
            " - plans step in run-queue order");
    }
    if (owed_sets.size() > plan.queue.size())
    {
        throw std::runtime_error("timing pass: " +
            std::to_string(owed_sets.size()) + " owed sets for a queue of " +
            std::to_string(plan.queue.size()) +
            " ops - at most one folded owed set per queue position");
    }

    PlanTiming out;
    bool have_local_max = false;
    LaneId local_max_lane = kNoLane;
    for (std::size_t p = 0; p < plan.queue.size(); ++p)
    {
        PlanOp const &op = plan.queue[p];
        LaneId const l = lane_of_op(op, *inv_);
        if (l == kNoLane)
        {
            if (op.kind == PlanOpKind::Copy)
            {
                // The checker's row, caught at check time in the
                // engine (simulate IS check plus this pass); skipping a
                // COPY here would hide it - loud, the belt behind the
                // check.
                throw std::runtime_error("copy-no-channel: COPY at " +
                    where(plan.plan_seq, p) + " over (node " +
                    std::to_string(op.u.copy.src.node) + ", chunk " +
                    std::to_string(op.u.copy.src.chunk) + ") -> (node " +
                    std::to_string(op.u.copy.dst.node) + ", chunk " +
                    std::to_string(op.u.copy.dst.chunk) +
                    ") - the inventory carries no such channel");
            }
            // LINK/UNLINK: no lane, no server, no times, never owed,
            // never minted - not in the trace.
            continue;
        }

        std::uint64_t const d =
            modeled_duration(op, l, *inv_, *model_, plan.plan_seq, p,
                tiles_);
        double const d_rmse =
            modeled_duration_rmse(op, l, *model_, d);

        // The start rule: the maximum of the own lane clock and every
        // folded owed op's simulated end; a missing term is skipped -
        // the maximum runs over existing terms only. An owed ref with
        // no registered end is a caller defect (a correct derivation
        // names only timed ops of the live dependency state), the
        // registry-miss analog - loud.
        std::uint64_t start = lane_clock_[l];
        double start_rmse = lane_clock_rmse_[l];
        if (p < owed_sets.size())
        {
            for (OpRef a : owed_sets[p])
            {
                auto it = owed_end_.find(a);
                if (it == owed_end_.end())
                {
                    throw std::runtime_error("owed-end-miss: the op at " +
                        where(plan.plan_seq, p) + " owes ref " +
                        ref_decode(a) +
                        " - no simulated end is registered (retired by "
                        "displacement, or never timed; the registry-miss "
                        "analog)");
                }
                auto const lit = owed_end_lane_.find(a);
                if (lit != owed_end_lane_.end() && lit->second == l)
                {
                    // Same-lane dependency: the lane clock already
                    // contains its end and uncertainty.
                    continue;
                }
                if (it->second > start)
                {
                    start = it->second;
                    auto const rit = owed_end_rmse_.find(a);
                    start_rmse = rit == owed_end_rmse_.end()
                        ? 0.0 : rit->second;
                }
                else if (it->second == start)
                {
                    auto const rit = owed_end_rmse_.find(a);
                    if (rit != owed_end_rmse_.end())
                    {
                        // A distinct lane's tie: independent by
                        // assumption (conservative).
                        start_rmse = std::hypot(start_rmse, rit->second);
                    }
                }
            }
        }

        // The end rule, then the registry acts: the lane clock advances
        // and the op's end registers — every timed op registers;
        // minting is not the simulator's business (the executor prices
        // the event, the pass prices the arithmetic).
        if (d > std::numeric_limits<std::uint64_t>::max() - start)
        {
            throw std::runtime_error(
                "timing pass: simulated clock overflow at " +
                where(plan.plan_seq, p));
        }
        std::uint64_t const end = start + d;
        double const end_rmse = std::hypot(start_rmse, d_rmse);
        lane_clock_[l] = end;
        lane_clock_rmse_[l] = end_rmse;
        owed_end_[make_op_ref(plan.plan_seq, p)] = end;
        owed_end_rmse_[make_op_ref(plan.plan_seq, p)] = end_rmse;
        owed_end_lane_[make_op_ref(plan.plan_seq, p)] = l;
        touched_[l] = true;

        SimTraceRecord const rec{p, op.kind, l, start, end, d_rmse};
        trace_.push_back(rec);
        out.records.push_back(rec);
        if (!have_local_max || end > out.local_makespan_ns)
        {
            out.local_makespan_ns = end; // the LOCAL makespan: the max
                                         // over this plan's OWN ops
            out.local_makespan_rmse_ns = end_rmse;
            local_max_lane = l;
            have_local_max = true;
        }
        else if (end == out.local_makespan_ns)
        {
            if (l == local_max_lane)
            {
                // The same lane's later op already carries the earlier
                // end's uncertainty; combining would count it twice.
                out.local_makespan_rmse_ns = std::max(
                    out.local_makespan_rmse_ns, end_rmse);
            }
            else
            {
                // Distinct lanes are treated as independent (the
                // available conservative choice; shared upstream
                // uncertainty is not tracked).
                out.local_makespan_rmse_ns = std::hypot(
                    out.local_makespan_rmse_ns, end_rmse);
            }
        }
    }

    last_plan_seq_ = plan.plan_seq;
    have_plan_ = true;
    // The owed-end retirement after the plan is the CALLER's act (the
    // seam, src/timing.hh): retire(live_refs) with the live set the
    // dependency state names.
    return out;
}

void TimingPass::retire(std::vector<OpRef> const &live_refs)
{
    // Displacement only: an entry survives while a fact of the current
    // dependency state names its op; nothing else retires anything, and
    // an entry whose facts stand forever stays until the run ends.
    // live_refs comes from the dependency state (src/dependency.hh, the
    // sibling piece); a live ref with no registry entry is vacuous, not
    // a fault.
    if (live_refs.empty())
    {
        owed_end_.clear();
        owed_end_rmse_.clear();
        owed_end_lane_.clear();
        return;
    }
    std::unordered_set<OpRef> live(live_refs.begin(), live_refs.end());
    for (auto it = owed_end_.begin(); it != owed_end_.end();)
    {
        if (live.find(it->first) == live.end())
        {
            owed_end_rmse_.erase(it->first);
            owed_end_lane_.erase(it->first);
            it = owed_end_.erase(it);
        }
        else
        {
            ++it;
        }
    }
}

std::uint64_t TimingPass::run_makespan() const
{
    // The RUN makespan: the maximum over ALL lane clocks, untouched
    // lanes included - an unowed tail on one lane outliving the
    // successor plan is exactly what a per-plan number would hide.
    std::uint64_t m = 0;
    for (std::size_t l = 0; l < lane_clock_.size(); ++l)
    {
        if (lane_clock_[l] > m)
        {
            m = lane_clock_[l];
        }
    }
    return m;
}

double TimingPass::run_makespan_rmse() const
{
    std::uint64_t best = 0;
    double rmse = 0.0;
    bool have = false;
    for (std::size_t l = 0; l < lane_clock_.size(); ++l)
    {
        double const lr = l < lane_clock_rmse_.size()
            ? lane_clock_rmse_[l] : 0.0;
        if (!have || lane_clock_[l] > best)
        {
            best = lane_clock_[l];
            rmse = lr;
            have = true;
        }
        else if (lane_clock_[l] == best)
        {
            // Distinct lanes: treated as independent, the conservative
            // choice when shared upstream uncertainty is unknown.
            rmse = std::hypot(rmse, lr);
        }
    }
    return rmse;
}

std::vector<SimTraceRecord> const &TimingPass::trace() const
{
    return trace_;
}

// ---- the swimlane frames  ----

SimSwimlanes TimingPass::swimlanes(LaneFrame frame) const
{
    SimSwimlanes out;
    out.frame = frame;
    for (std::size_t l = 0; l < lane_clock_.size(); ++l)
    {
        if (frame == LaneFrame::TouchedSoFar && !touched_[l])
        {
            // The concession: the monotone touched-so-far
            // union since cold start - never a per-plan subset, so a
            // lane keeps its row once touched, whatever later plans do.
            continue;
        }
        SimLaneSegments row;
        row.lane = static_cast<LaneId>(l);
        for (SimTraceRecord const &rec : trace_)
        {
            if (rec.lane == row.lane)
            {
                // Queue order is lane order for an in-order lane,
                // so the filter preserves order.
                row.segments.push_back(rec);
            }
        }
        out.lanes.push_back(std::move(row));
    }
    return out;
}

std::string TimingPass::render_swimlanes(LaneFrame frame) const
{
    return nnhaul::render_swimlanes(swimlanes(frame), *inv_);
}

std::string render_swimlanes(
    SimSwimlanes const &lanes, NodeInventory const &inv)
{
    // Lanes, never vendors or runtimes : every name comes
    // from lane_name; an empty lane renders "(idle)" - the finding the
    // full frame exists to show.
    std::string out;
    for (SimLaneSegments const &row : lanes.lanes)
    {
        out += inv.lane_name(row.lane);
        if (row.segments.empty())
        {
            out += "  (idle)";
        }
        else
        {
            for (SimTraceRecord const &seg : row.segments)
            {
                out += "  [p" + std::to_string(seg.op_position) + " " +
                    kind_name(seg.kind) + " " +
                    std::to_string(seg.start_ns) + ".." +
                    std::to_string(seg.end_ns) + "]";
            }
        }
        out += "\n";
    }
    return out;
}

// ---- the one-shot entry  ----

RunTiming simulate_run(std::vector<Plan> const &plans,
    NodeInventory const &inv, DurationModel const &model,
    std::vector<std::vector<std::vector<OpRef>>> const &owed_sets,
    std::function<std::vector<OpRef>(std::size_t)> live_refs)
{
    if (owed_sets.size() > plans.size())
    {
        throw std::runtime_error("timing pass: " +
            std::to_string(owed_sets.size()) + " per-plan owed-set views "
            "for " + std::to_string(plans.size()) +
            " plans - at most one per plan");
    }

    TimingPass pass(inv, model);
    RunTiming out;
    for (std::size_t i = 0; i < plans.size(); ++i)
    {
        std::vector<std::vector<OpRef>> const empty;
        std::vector<std::vector<OpRef>> const &view =
            i < owed_sets.size() ? owed_sets[i] : empty;
        out.plans.push_back(pass.run_plan(plans[i], view));
        if (live_refs)
        {
            // The retirement seam as the callback form: the caller's
            // live set per plan, the same act as the step-wise retire()
            // after each plan.
            pass.retire(live_refs(i));
        }
    }
    out.trace = pass.trace();
    out.run_makespan_ns = pass.run_makespan();
    out.run_makespan_rmse_ns = pass.run_makespan_rmse();
    return out;
}

} // namespace nnhaul
