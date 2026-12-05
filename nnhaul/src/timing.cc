/*! @copyright (c) 2026-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *
 * NNHaul is a task-based dynamic execution engine. This file is the
 * timing pass's arithmetic: the lane clocks, the start and end rules,
 * the owed-end registry and its displacement retirement, the unmodeled-
 * row mean-0/infinite-rmse rule, and the swimlane frames.
 *
 * @file src/timing.cc
 * The acts behind src/timing.hh: TimingPass's construction at cold
 * start (every lane clock zero), run_plan's per-op walk — lane_of_op,
 * the modeled duration (carries() first; a miss is mean 0 with
 * infinite rmse), the start rule's maximum over the lane clock and every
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

#include <algorithm>
#include <stdexcept>
#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <unordered_set>
#include <utility>

namespace nnhaul
{

namespace
{

bool almost_equal(double a, double b)
{
    double const scale = std::max({1.0, std::abs(a), std::abs(b)});
    return std::abs(a - b) <= 1e-12 * scale;
}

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

// The modeled duration of one lane-carrying op, in microseconds:
// D(task, node) for a TILE_OP, occupied span / R for a COPY over its
// channel lane (chunk_class / R when no tile table is supplied). An
// unmodeled task or channel has expected mean 0 and infinite rmse; it
// is not an error.
double modeled_duration(PlanOp const &op, LaneId lane,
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
            return 0.0;
        }
        return model.d(t, n);
    }
    // PlanOpKind::Copy: the only other lane-carrying kind.
    double const span = tiles != nullptr &&
            tiles->carries(op.u.copy.tile)
        ? static_cast<double>(
            tile_chunk_span(tiles->nbytes(op.u.copy.tile),
                op.u.copy.index))
        : static_cast<double>(chunk_class_bytes());
    if (!model.carries_channel(lane))
    {
        return 0.0;
    }
    double const rate = model.channel_bytes_per_us[lane];
    if (span == 0.0)
    {
        return 0.0;
    }
    if (!(rate > 0.0) || !std::isfinite(rate))
    {
        throw std::runtime_error("duration-model-invalid: rate of " +
            inv.lane_name(lane) + " at " + where(plan_seq, position));
    }
    double const duration = span / rate;
    if (!std::isfinite(duration))
    {
        throw std::runtime_error(
            "simulate duration is not finite at " +
            where(plan_seq, position));
    }
    return duration;
}

double modeled_duration_rmse(PlanOp const &op, LaneId lane,
    DurationModel const &model, double mean)
{
    if (op.kind == PlanOpKind::TileOp)
    {
        auto const it = model.task_node_rmse.find(
            (static_cast<std::uint64_t>(op.u.tile_op.task) << 8) |
            op.u.tile_op.node);
        return it == model.task_node_rmse.end()
            ? std::numeric_limits<double>::infinity() : it->second;
    }
    if (lane >= model.channel_rate_rmse.size())
    {
        return std::numeric_limits<double>::infinity();
    }
    double const rate = lane < model.channel_bytes_per_us.size()
        ? model.channel_bytes_per_us[lane] : 0.0;
    if (!(rate > 0.0))
    {
        return std::numeric_limits<double>::infinity();
    }
    return static_cast<double>(mean) *
        (model.channel_rate_rmse[lane] / rate);
}

RmseParts add_part(RmseParts const &base, std::uint64_t source,
    double rmse)
{
    if (rmse == 0.0)
    {
        return base;
    }
    auto node = std::make_shared<RmsePart>();
    node->source = source;
    node->rmse = rmse;
    node->next = base.head;
    return RmseParts{node, std::hypot(base.rmse, rmse)};
}

RmseParts union_parts(std::vector<RmseParts const *> const &in)
{
    if (in.empty())
    {
        return RmseParts{};
    }
    bool same = true;
    for (std::size_t i = 1; i < in.size(); ++i)
    {
        if (in[i]->head != in[0]->head)
        {
            same = false;
            break;
        }
    }
    if (same)
    {
        return *in[0];
    }
    std::unordered_map<std::uint64_t, double> merged;
    for (RmseParts const *p : in)
    {
        for (auto n = p->head; n != nullptr; n = n->next)
        {
            merged[n->source] = n->rmse;
        }
    }
    RmseParts out;
    for (auto const &kv : merged)
    {
        out = add_part(out, kv.first, kv.second);
    }
    return out;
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
    lane_parts_.resize(inv.lane_count());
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
    bool plan_infinite_rmse = false;
    bool have_local_max = false;
    RmseParts local_max_parts;
    for (std::size_t p = 0; p < plan.queue.size(); ++p)
    {
        PlanOp const &op = plan.queue[p];
        LaneId const l = lane_of_op(op, *inv_);
        if (l == kNoLane)
        {
            if (op.kind == PlanOpKind::Copy)
            {
                throw std::runtime_error("copy-no-channel: COPY at " +
                    where(plan.plan_seq, p) + " over (node " +
                    std::to_string(op.u.copy.src.node) + ", chunk " +
                    std::to_string(op.u.copy.src.chunk) + ") -> (node " +
                    std::to_string(op.u.copy.dst.node) + ", chunk " +
                    std::to_string(op.u.copy.dst.chunk) +
                    ") - the inventory carries no such channel");
            }
            continue;
        }

        double const d =
            modeled_duration(op, l, *inv_, *model_, plan.plan_seq, p,
                tiles_);
        double const d_rmse =
            modeled_duration_rmse(op, l, *model_, d);

        // The start value is the maximum of the own lane clock and the
        // folded owed ends (same-lane facts are already in the clock).
        double start = lane_clock_[l];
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
                    continue;
                }
                if (it->second > start &&
                    !almost_equal(it->second, start))
                {
                    start = it->second;
                }
            }
        }

        // Union every independent contribution represented at that
        // start: the own lane's when it ties the maximum, and each owed
        // end's when it ties.
        std::vector<RmseParts const *> terms;
        if (almost_equal(lane_clock_[l], start))
        {
            terms.push_back(&lane_parts_[l]);
        }
        if (p < owed_sets.size())
        {
            for (OpRef a : owed_sets[p])
            {
                auto const lit = owed_end_lane_.find(a);
                if (lit != owed_end_lane_.end() && lit->second == l)
                {
                    continue;
                }
                if (almost_equal(owed_end_.at(a), start))
                {
                    terms.push_back(&owed_parts_.at(a));
                }
            }
        }
        RmseParts parts = union_parts(terms);
        OpRef const ref = make_op_ref(plan.plan_seq, p);
        parts = add_part(parts, ref, d_rmse);
        if (!std::isfinite(parts.rmse))
        {
            plan_infinite_rmse = true;
        }

        double const end = start + d;
        if (!std::isfinite(end))
        {
            throw std::runtime_error(
                "timing pass: simulated clock is not finite at " +
                where(plan.plan_seq, p));
        }
        lane_clock_[l] = end;
        lane_parts_[l] = parts;
        owed_end_[ref] = end;
        owed_end_lane_[ref] = l;
        owed_parts_[ref] = parts;
        touched_[l] = true;

        SimTraceRecord const rec{p, op.kind, l, start, end, d_rmse};
        trace_.push_back(rec);
        out.records.push_back(rec);
        if (!have_local_max ||
            (end > out.local_makespan &&
             !almost_equal(end, out.local_makespan)))
        {
            out.local_makespan = end;
            local_max_parts = parts;
            out.local_makespan_rmse = parts.rmse;
            have_local_max = true;
        }
        else if (almost_equal(end, out.local_makespan))
        {
            std::vector<RmseParts const *> tied = {&local_max_parts,
                &parts};
            local_max_parts = union_parts(tied);
            out.local_makespan_rmse = local_max_parts.rmse;
        }
    }

    if (plan_infinite_rmse)
    {
        // Infinite variance anywhere in the plan makes its makespan
        // variance infinite, even if that op is not at the mean maximum.
        out.local_makespan_rmse =
            std::numeric_limits<double>::infinity();
        infinite_rmse_ = true;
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
        owed_end_lane_.clear();
        owed_parts_.clear();
        return;
    }
    std::unordered_set<OpRef> live(live_refs.begin(), live_refs.end());
    for (auto it = owed_end_.begin(); it != owed_end_.end();)
    {
        if (live.find(it->first) == live.end())
        {
            owed_end_lane_.erase(it->first);
            owed_parts_.erase(it->first);
            it = owed_end_.erase(it);
        }
        else
        {
            ++it;
        }
    }
}

double TimingPass::run_makespan() const
{
    // The RUN makespan: the maximum over ALL lane clocks, untouched
    // lanes included - an unowed tail on one lane outliving the
    // successor plan is exactly what a per-plan number would hide.
    double m = 0.0;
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
    if (infinite_rmse_)
    {
        return std::numeric_limits<double>::infinity();
    }
    double best = 0.0;
    bool have = false;
    std::vector<std::size_t> at_max;
    for (std::size_t l = 0; l < lane_clock_.size(); ++l)
    {
        if (!have ||
            (lane_clock_[l] > best &&
             !almost_equal(lane_clock_[l], best)))
        {
            best = lane_clock_[l];
            at_max.assign(1, l);
            have = true;
        }
        else if (almost_equal(lane_clock_[l], best))
        {
            at_max.push_back(l);
        }
    }
    std::vector<RmseParts const *> terms;
    for (std::size_t const l : at_max)
    {
        terms.push_back(&lane_parts_[l]);
    }
    return union_parts(terms).rmse;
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

std::string format_microsec(double v)
{
    char buf[64];
    if (v == std::floor(v))
    {
        std::snprintf(buf, sizeof buf, "%.0f", v);
    }
    else
    {
        std::snprintf(buf, sizeof buf, "%.3f", v);
    }
    return buf;
}

// Ties on a double clock are classified with a small relative tolerance:
// equal means reached by different arithmetic may differ in the last
// ulp, and dropping such a lane's rmse would under-report uncertainty.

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
                    format_microsec(seg.start) + ".." +
                    format_microsec(seg.end) + "]";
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
    std::function<std::vector<OpRef>(std::size_t)> live_refs,
    TileTable const *tiles)
{
    if (owed_sets.size() > plans.size())
    {
        throw std::runtime_error("timing pass: " +
            std::to_string(owed_sets.size()) + " per-plan owed-set views "
            "for " + std::to_string(plans.size()) +
            " plans - at most one per plan");
    }

    TimingPass pass(inv, model, tiles);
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
    out.run_makespan = pass.run_makespan();
    out.run_makespan_rmse = pass.run_makespan_rmse();
    return out;
}

} // namespace nnhaul
