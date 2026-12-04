/*! @copyright (c) 2026-present Skolkovo Institute of Science and
 *                              Technology (Skoltech), Russia. All rights reserved.
 *
 * NNHaul is a task-based dynamic execution engine. This header exposes a
 * reusable single-plan simulator for compilers: build a candidate plan
 * through the same vocabulary a planner emits, then ask for its estimated
 * time and swimlanes without touching a device.
 *
 * @file include/nnhaul/plan_simulator.hh
 * @version 2.0.0
 * */

// SPDX-License-Identifier: MIT

#pragma once

#include <nnhaul/planner.hh>
#include <nnhaul/simulate.hh>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace nnhaul::simulate
{

/*! The virtual inventory a candidate plan is simulated over. */
struct Inventory
{
    std::size_t device_count = 1; //!< k >= 1 (host node is always k).
    /*! k*k row-major directed device matrix; empty = fully connected,
     * all-zero = no device-device channel. Device<->host channels always
     * exist. */
    std::vector<std::uint8_t> peer;
    /*! Per-node soft limits in chunks (devices 0..k-1, then host).
     * Empty = all unlimited. */
    std::vector<std::size_t> pool_limits;
    /*! Per-node INITIAL chunk counts (devices then host). Empty = all
     * zero; the plan's grow() calls add capacity. */
    std::vector<std::size_t> pool_chunks;
};

/*! Builds one candidate plan and simulates it.
 *
 * The mutators mirror planner::Sink: a Tensor/TileGraph compiler that
 * already emits through a Sink can feed the same operations here. Tile
 * payload sizes are registered with add_tile() (the COPY byte law needs
 * them). run() builds a private NodeInventory/Derivation/TimingPass, so
 * it makes no device call and does not touch any global runtime.
 *
 * The object is reusable: reset() clears the plan but not the tiles or
 * inventory configuration. A compiler trying N candidates keeps one
 * PlanSimulator per candidate (or resets between candidates).
 *
 * run() enforces the plan-structure checker rows (entry bindings, chunk
 * ranges, unknown tiles, LINK/COPY/TILE_OP legality, and TILE_OP
 * correspondence). This surface has no submitted task sequence, so the
 * task-sequence rows (task-invented/missing/order, per-launch
 * completeness) are vacuous: run() synthesizes the sequence from the
 * candidate's own TILE_OPs. Task executability is likewise assumed for
 * every node a candidate names. Capacity is max(pool_chunks, grow()); a soft limit
 * tops a grown pool up to the limit, as the engine's growth event does.
 */
class PlanSimulator : public planner::Sink
{
  public:
    explicit PlanSimulator(Inventory inventory = {});
    ~PlanSimulator();

    PlanSimulator(PlanSimulator const &) = delete;
    PlanSimulator &operator=(PlanSimulator const &) = delete;
    PlanSimulator(PlanSimulator &&) noexcept;
    PlanSimulator &operator=(PlanSimulator &&) noexcept;

    //! Map a candidate TaskId to a global profile key. Default:
    //! "task=<id>". A node suffix (`@node=<n>`) supplied here is
    //! stripped: run() appends each operation's own node, so a key
    //! enumerated from profile_task_keys() can be passed verbatim and
    //! still prices multi-node occurrences correctly.
    void set_task_key(TaskId task, std::string key);

    //! Register a tile's payload bytes (idempotent for one id).
    void add_tile(TileId tile, std::size_t nbytes);

    // ---- the planner::Sink vocabulary ----

    void link(TileId tile, ChunkIndex index, NodeId node, ChunkId chunk)
        override;
    void unlink(TileId tile, ChunkIndex index, NodeId node, ChunkId chunk)
        override;
    void copy(TileId tile, ChunkIndex index, ChunkLoc src, ChunkLoc dst)
        override;
    void tile_op(TaskId task, NodeId node,
        std::vector<Operand> const &operands) override;
    void grow(NodeId node, std::size_t cardinality) override;
    //! The plan's entry residency (the predecessor's exit). The plan is
    //! checked against it; `set_exit` is the planner's PREDICTION, kept
    //! as an output fact and never fed back as the entry.
    void set_entry(std::vector<EntryBinding> const &entry);
    void set_exit(std::vector<EntryBinding> const &exit) override;
    //! The planner's predicted exit residency (set_exit), readable after
    //! run() so a compiler can chain candidates.
    std::vector<EntryBinding> predicted_exit() const;
    //! The CHECKER's exit fold from the last run(): the authoritative
    //! predecessor state for chaining the next candidate.
    std::vector<EntryBinding> checked_exit() const;
    void set_stats(PlanStats const &stats) override;

    //! Clear the plan (ops, growth, entry, exit, stats); keep tiles and
    //! inventory configuration.
    void reset();

    //! Simulate the accumulated plan. Costs come ONLY from the global
    //! Profile; a missing entry uses the global simulation-default
    //! constant when one is set, else it is a loud census. Runs the same
    //! checker as the engine. One plan per call.
    SimulationResult run(std::uint64_t plan_seq = 0) const;

    //! The lane name for a simulated record's lane ("exec(k)",
    //! "chan(a,b)"). Useful to decode SimulationResult::SimLane.
    std::string lane_name(int lane) const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace nnhaul::simulate
