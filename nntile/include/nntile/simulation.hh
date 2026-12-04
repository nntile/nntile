/*! @copyright (c) 2022-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *                 2023-2026    Artificial Intelligence Research Institute
 *                              (AIRI), Russia. All rights reserved.
 *
 * @file include/nntile/simulation.hh
 * Public nntile facade over NNHaul's simulate-only mode and products.
 *
 * @version 2.0.0
 * */

// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace nntile
{

enum class SimOpKind : std::uint8_t
{
    Copy,
    TileOp
};

struct SimOp
{
    std::uint64_t plan_seq = 0;
    std::size_t position = 0;
    SimOpKind kind = SimOpKind::Copy;
    int lane = -1;
    std::uint64_t start_ns = 0;
    std::uint64_t end_ns = 0;
    double rmse_ns = 0.0;
};

struct SimLane
{
    int lane = -1;
    std::string name;
    std::vector<SimOp> segments;
};

struct PlanSim
{
    std::uint64_t plan_seq = 0;
    std::uint64_t local_makespan_ns = 0;
    double local_makespan_rmse_ns = 0.0;
    std::size_t record_count = 0;
};

struct SimulationResult
{
    bool has_plans = false;
    std::uint64_t run_makespan_ns = 0;
    double run_makespan_rmse_ns = 0.0;
    std::uint64_t last_batch = 0;
    std::uint64_t last_plan_seq = 0;
    std::vector<PlanSim> plans;
    std::vector<SimOp> trace;
    std::vector<SimLane> lanes_full;
    std::vector<SimLane> lanes_touched;
    std::string swimlanes_full;
    std::string swimlanes_touched;
};

//! Select simulate-only mode for the NEXT context init (or via
//! NNHAUL_SIMULATE=1). Must be called before the context is created.
void set_simulation_mode(bool enabled);

//! Fallback duration (ns) for unmodeled ops/channels in simulation.
//! 0 clears the programmatic override; NNHAUL_SIM_DEFAULT_NS still
//! applies if set.
void set_simulation_default_ns(std::uint64_t ns);

//! Whether the next context init will simulate.
bool simulation_requested();

//! True while the current runtime is simulate-only.
bool is_simulated();

//! The simulate-only run's products (an empty result in execute mode).
SimulationResult simulation_result();

//! Cost profile: the only source of simulator durations/rates. Save,
//! load (a plain editable text file), or read the current text.
void clear_profile();
void save_profile(std::string const &path);
void load_profile(std::string const &path);
std::string profile_text();

} // namespace nntile
