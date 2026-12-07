/*! @copyright (c) 2026-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *
 * @file tests/empty_planner.cc
 * A planner plugin the engine can load: the API version it expects, and a
 * planner that sets nothing of a plan, under a name of its own. The engine
 * refuses the plan and names the plugin, which is how test_simulate tells
 * the plugin's work from the work of a planner set in process.
 *
 * @version 2.0.0
 * */

// SPDX-License-Identifier: MIT

#include <nnhaul/planner.hh>

namespace
{
class Empty final: public nnhaul::planner::Planner
{
  public:
    char const *name() const override { return "test.plugin-empty"; }
    void plan(nnhaul::PlanRequest const &, nnhaul::planner::Topology const &,
        nnhaul::planner::Sink &) override
    {
    }
};
Empty g_empty;
} // namespace

extern "C" std::uint32_t nnhaul_planner_api_version()
{
    return nnhaul::planner::kApiVersion;
}

extern "C" nnhaul::planner::Planner *nnhaul_create_planner()
{
    return &g_empty;
}
