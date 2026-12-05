/*! @copyright (c) 2026-present Skolkovo Institute of Science and
 *                              Technology (Skoltech), Russia. All rights reserved.
 *
 * NNHaul is a task-based dynamic execution engine. This header holds the
 * public products of plan simulation: the per-op simulated trace, the
 * per-plan local makespans, the run makespan, and the swimlane frames.
 *
 * @file include/nnhaul/simulate.hh
 * The product types returned by nnhaul::simulation_result() (the whole-run
 * simulate mode) and by nnhaul::simulate::PlanSimulator::run() (a single
 * candidate plan built by a Tensor/TileGraph compiler). Products travel
 * BESIDE the plan, never in it.
 *
 * @version 2.0.0
 * */

// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace nnhaul
{

/*! One simulated op's kind: the two kinds that own a lane and a time.
 * LINK/UNLINK are lane-less and zero-duration, so they never appear in
 * a trace record. */
enum class SimOpKind : std::uint8_t
{
    Copy,  //!< A COPY on a channel lane.
    TileOp //!< A TILE_OP on an execution lane.
};

/*! One simulated op: the plan, its queue position, the lane, and the
 * simulated interval. Clocks are run-absolute (zero at cold start). */
struct SimOp
{
    std::uint64_t plan_seq = 0; //!< The plan this record belongs to.
    std::size_t position = 0;   //!< Queue index within that plan.
    SimOpKind kind = SimOpKind::Copy; //!< The timed op kind.
    int lane = -1;              //!< The run's LaneId.
    double start = 0.0; //!< Simulated start.
    double end = 0.0;   //!< Simulated end.
    double rmse = 0.0;       //!< Variation of the modeled duration.
};

/*! One swimlane row: a lane, its inventory name, and its segments in
 * queue order. `name` is "exec(2)" / "chan(0,3)" style: worker and bus
 * direction, never a vendor name. */
struct SimLane
{
    int lane = -1;               //!< The run's LaneId.
    std::string name;            //!< Worker/bus-direction lane name.
    std::vector<SimOp> segments; //!< This lane's records, in order.
};

/*! One plan's local product: its own LOCAL makespan and the number of
 * timed records it contributed to the run trace. */
struct PlanSim
{
    std::uint64_t plan_seq = 0;          //!< The plan's run-scoped seq.
    double local_makespan = 0.0; //!< Its own maximum end.
    double local_makespan_rmse = 0.0; //!< Quadrature sum of this plan's
                                      //!< modeled per-op duration rmse.
    std::size_t record_count = 0;        //!< Timed records it added.
};

/*! The simulation products, returned by value. In execute mode the
 * whole-run accessor is always default-constructed (`has_plans ==
 * false`); the execute diagnostic remains
 * ManagerStats::simulate_makespan. Empty-but-valid before the first
 * simulated plan and after shutdown. */
struct SimulationResult
{
    bool has_plans = false;            //!< True once any plan was simulated.
    double run_makespan = 0.0; //!< Max over ALL lane clocks.
    double run_makespan_rmse = 0.0; //!< Quadrature sum of the modeled
                                     //!< per-op rmse over the run.
    /*! The last USER batch simulated; 0 when only boundary/retirement
     * plans ran (has_plans can still be true then). */
    std::uint64_t last_batch = 0;
    std::uint64_t last_plan_seq = 0;   //!< Last plan simulated.
    std::vector<PlanSim> plans;        //!< Every plan, issue order.
    std::vector<SimOp> trace;          //!< The run trace, issue order.
    std::vector<SimLane> lanes_full;   //!< Every lane of the inventory.
    std::vector<SimLane> lanes_touched; //!< Touched-so-far union.
    std::string swimlanes_full;         //!< Text render, full frame.
    std::string swimlanes_touched;      //!< Text render, touched frame.
};

} // namespace nnhaul
