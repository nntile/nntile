/*! @copyright (c) 2026-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *
 * @file src/planner_api.hh
 * Private glue between the engine and the public planner interface
 * <nnhaul/planner.hh>: the topology/sink adapters, the in-tree LRU path,
 * the NNHAUL_PLANNER dynamic loader, and the choice every init makes among
 * the three.
 *
 * @version 2.0.0
 * */

// SPDX-License-Identifier: MIT

#pragma once

#include "lru_planner.hh"

#include <nnhaul/planner.hh>

namespace nnhaul::planner
{

//! The plugin NNHAUL_PLANNER names, nullptr when it names none (then the
//! in-tree LRU planner plans): the environment's half of select(), which
//! asks here only while nothing was set in process.
Planner *load_from_env();

//! The planner a new runtime takes: the one set_planner named, else the
//! one NNHAUL_PLANNER names.
Planner *select();

//! Plan one batch through the chosen planner. Both paths emit the same
//! public vocabulary; the engine validates the result with the same
//! checker either way.
PlannedBatch run(Planner *plugin, PlanRequest const &request,
    NodeInventory const &inventory, TileTable const &tiles,
    std::vector<double> const &channel_rates);

} // namespace nnhaul::planner
