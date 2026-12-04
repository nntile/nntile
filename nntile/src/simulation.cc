/*! @copyright (c) 2022-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *                 2023-2026    Artificial Intelligence Research Institute
 *                              (AIRI), Russia. All rights reserved.
 *
 * @file nntile/src/simulation.cc
 * Public nntile facade over NNHaul simulate-only mode.
 *
 * @version 2.0.0
 * */

// SPDX-License-Identifier: MIT

#include <nntile/simulation.hh>

#include <nnhaul/nnhaul.hh>
#include <nnhaul/profile.hh>

namespace nntile
{

void set_simulation_mode(bool enabled)
{
    ::nnhaul::set_simulation_mode(enabled);
}

void set_simulation_default_ns(std::uint64_t ns)
{
    ::nnhaul::set_simulation_default_ns(ns);
}

bool simulation_requested()
{
    return ::nnhaul::simulation_requested();
}

bool is_simulated()
{
    return ::nnhaul::is_simulated();
}

SimulationResult simulation_result()
{
    ::nnhaul::SimulationResult const r = ::nnhaul::simulation_result();
    SimulationResult out;
    out.has_plans = r.has_plans;
    out.run_makespan_ns = r.run_makespan_ns;
    out.run_makespan_rmse_ns = r.run_makespan_rmse_ns;
    out.last_batch = r.last_batch;
    out.last_plan_seq = r.last_plan_seq;
    out.swimlanes_full = r.swimlanes_full;
    out.swimlanes_touched = r.swimlanes_touched;

    out.plans.reserve(r.plans.size());
    for (auto const &p : r.plans)
    {
        out.plans.push_back(PlanSim{p.plan_seq, p.local_makespan_ns,
            p.local_makespan_rmse_ns, p.record_count});
    }

    auto op_of = [](::nnhaul::SimOp const &o) {
        SimOp s;
        s.plan_seq = o.plan_seq;
        s.position = o.position;
        s.kind = o.kind == ::nnhaul::SimOpKind::Copy ? SimOpKind::Copy
                                                     : SimOpKind::TileOp;
        s.lane = o.lane;
        s.start_ns = o.start_ns;
        s.end_ns = o.end_ns;
        s.rmse_ns = o.rmse_ns;
        return s;
    };
    auto lane_of = [&op_of](::nnhaul::SimLane const &l) {
        SimLane s;
        s.lane = l.lane;
        s.name = l.name;
        s.segments.reserve(l.segments.size());
        for (auto const &op : l.segments)
        {
            s.segments.push_back(op_of(op));
        }
        return s;
    };

    out.trace.reserve(r.trace.size());
    for (auto const &op : r.trace)
    {
        out.trace.push_back(op_of(op));
    }
    out.lanes_full.reserve(r.lanes_full.size());
    for (auto const &lane : r.lanes_full)
    {
        out.lanes_full.push_back(lane_of(lane));
    }
    out.lanes_touched.reserve(r.lanes_touched.size());
    for (auto const &lane : r.lanes_touched)
    {
        out.lanes_touched.push_back(lane_of(lane));
    }
    return out;
}

void clear_profile()
{
    ::nnhaul::clear_profile();
}

void save_profile(std::string const &path)
{
    ::nnhaul::save_profile(path);
}

void load_profile(std::string const &path)
{
    ::nnhaul::load_profile(path);
}

std::string profile_text()
{
    return ::nnhaul::profile_text();
}

} // namespace nntile
