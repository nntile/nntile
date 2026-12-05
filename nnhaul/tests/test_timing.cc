/*! @copyright (c) 2026-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *
 * NNHaul is a task-based dynamic execution engine. This file tests the
 * timing pass: the three reference fragments reproduced number for
 * number, the concurrency case, and the unmodeled rows.
 *
 * @file tests/test_timing.cc
 * The simulator's suite: the model over the node set with the full peer
 * matrix (nine lanes), each fragment a cold-start plan whose every
 * record is asserted against hand-derived arithmetic - peer COPY
 * makespan 240, host-staged chain 2088, host-node TILE_OP 1084; the
 * concurrency case (disjoint TILE_OPs overlap at their own lane
 * clocks); unmodeled task/node and channel holes priced at mean 0 with
 * infinite rmse; beside those, the pass's own rules - lane clocks continuous
 * across plan boundaries with cross-plan owed ends, the retire()
 * displacement seam (hygiene, never arithmetic) and its owed-end-miss
 * belt, the run makespan over ALL lanes against a hiding local one,
 * the one-shot simulate_run entry, and the swimlane frames (Full, nine
 * rows with the empties; TouchedSoFar, the monotone union).
 *
 * The fixtures' denomination, stated once: every time is a MICROSECOND
 * double (D(kernel, g) = 40 us, one host COPY 1024 us, one peer COPY
 * 160 us). The rates are bytes per microsecond, relative to the
 * compile-time class: R(host pair) = class / 1024 and
 * R(g0,g1) = class / 160. Exactness: chunk_class_bytes() = 2^20 * m (m a
 * power of two), so R(host) divides exactly and one COPY is exactly
 * 1024; class / R(peer) is exactly 160 in double for the classes used
 * here. The copy-pricing checks below pin the fixture's own arithmetic before
 * any fragment runs.
 *
 * @version 2.0.0
 * */

// SPDX-License-Identifier: MIT

#include "../src/timing.hh"

// check.hh's shared macro pulls the OLD public header (nnhaul/nnhaul.hh)
// beside the new contract types, and the two disagree on nnhaul::Access
// today - this suite needs no runtime guards, so the CHECK macro stands
// here alone, same shape as check.hh's (and test_binding_table.cc's).
#include "nnhaul/defs.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{

using namespace nnhaul;

int g_checks_failed = 0;

void check_impl(bool ok, char const *expr, char const *file, int line)
{
    if (!ok)
    {
        std::cerr << "CHECK failed: " << expr << " (" << file << ":" << line
                  << ")\n";
        g_checks_failed += 1;
    }
}

#define CHECK(cond)                                                           \
    check_impl(static_cast<bool>(cond), #cond, __FILE__, __LINE__)

// A loud-throw probe: runs f, true iff it threw std::runtime_error, and
// when needle is given also demands the census-style message carry it.
template <typename F>
bool throws_loud(F &&f, char const *needle = nullptr)
{
    try
    {
        f();
    }
    catch (std::runtime_error const &e)
    {
        if (needle != nullptr &&
            std::string(e.what()).find(needle) == std::string::npos)
        {
            std::cerr << "CHECK failed: the throw message lacks '"
                      << needle << "': " << e.what() << "\n";
            g_checks_failed += 1;
        }
        return true;
    }
    catch (...)
    {
        std::cerr << "CHECK failed: a non-runtime_error exception\n";
        g_checks_failed += 1;
        return true;
    }
    return false;
}

// ---- the shared fixtures (node set, model, the three fragments) ----

// The node set: g0 = 0, g1 = 1, host = 2, the peer matrix fully
// probed - NINE lanes: three execution plus six channel.
NodeInventory make_ii7_inventory()
{
    return NodeInventory(2, {4, 4, 4}, {1, 1, 1, 1});
}

// The task symbols.
TaskId const kKernel = 7;  // D(kernel, g) = 40 (us)
TaskId const kHostOp = 9;  // D(host op) = 20
TaskId const kGhost = 11;  // names no model entry - the miss fixture

// The DurationModel key packing (plan.cc's own): (TaskId << 8)
// | NodeId.
std::uint64_t key(TaskId t, NodeId n)
{
    return (static_cast<std::uint64_t>(t) << 8) |
        static_cast<std::uint64_t>(n);
}

// The model, the rates relative to the compile-time class (see the file
// header): every channel of the nine-lane inventory carries a rate -
// the completeness obligation.
DurationModel make_ii7_model()
{
    std::uint64_t const r_host = chunk_class_bytes() / 1024u;
    // Exact rate: class / R is exactly 160 in double for the
    // power-of-two classes used here.
    double const r_peer =
        static_cast<double>(chunk_class_bytes()) / 160.0;

    DurationModel m;
    m.task_node[key(kKernel, 0)] = 40;
    m.task_node[key(kKernel, 1)] = 40;
    m.task_node[key(kHostOp, 2)] = 20;
    m.task_node_rmse[key(kKernel, 0)] = 0.0;
    m.task_node_rmse[key(kKernel, 1)] = 0.0;
    m.task_node_rmse[key(kHostOp, 2)] = 0.0;
    m.channel_rate_rmse.assign(9, 0.0);
    m.channel_bytes_per_us.assign(9, 0); // exec lanes 0..2: not channels
    m.channel_bytes_per_us[3] = r_peer;  // chan(0,1)
    m.channel_bytes_per_us[4] = r_host;  // chan(0,2)
    m.channel_bytes_per_us[5] = r_peer;  // chan(1,0)
    m.channel_bytes_per_us[6] = r_host;  // chan(1,2)
    m.channel_bytes_per_us[7] = r_host;  // chan(2,0)
    m.channel_bytes_per_us[8] = r_host;  // chan(2,1)
    return m;
}

Operand operand(TileId tile, ChunkIndex index, Access access, NodeId node,
    ChunkId chunk)
{
    Operand o;
    o.tile = tile;
    o.index = index;
    o.access = access;
    o.node = node;
    o.chunk = chunk;
    return o;
}

ChunkLoc loc(NodeId node, ChunkId chunk)
{
    return ChunkLoc{node, chunk};
}

// Fragment 1 : peer COPY, one hop. The producer TILE_OP
// on exec(g0) is the fragment's own position 0 (ending t = 40, lane
// clocks at zero, a cold start) - then the COPY over
// chan(g0,g1) owing it, then the reading TILE_OP on exec(g1) owing the
// COPY.
Plan fragment_peer(std::uint64_t seq)
{
    Plan p;
    p.plan_seq = seq;
    p.queue.push_back(make_tile_op(
        kKernel, 0, {operand(1, 0, Access::Write, 0, 0)}));
    p.queue.push_back(make_copy(1, 0, loc(0, 0), loc(1, 0)));
    p.queue.push_back(make_tile_op(
        kKernel, 1, {operand(1, 0, Access::Read, 1, 0)}));
    return p;
}

std::vector<std::vector<OpRef>> owed_peer(std::uint64_t seq)
{
    return {{}, {make_op_ref(seq, 0)}, {make_op_ref(seq, 1)}};
}

// Fragment 2 : the host-staged chain - producer, staging
// LINK, COPY g0->host, COPY host->g1 owing the first COPY's producer of
// h0, residue UNLINK. LINK/UNLINK are never owed (empty entries).
Plan fragment_staged(std::uint64_t seq)
{
    Plan p;
    p.plan_seq = seq;
    p.queue.push_back(make_tile_op(
        kKernel, 0, {operand(2, 0, Access::Write, 0, 0)}));
    p.queue.push_back(make_link(2, 0, 2, 0));
    p.queue.push_back(make_copy(2, 0, loc(0, 0), loc(2, 0)));
    p.queue.push_back(make_copy(2, 0, loc(2, 0), loc(1, 0)));
    p.queue.push_back(make_unlink(2, 0, 2, 0));
    return p;
}

std::vector<std::vector<OpRef>> owed_staged(std::uint64_t seq)
{
    return {{},
        {},
        {make_op_ref(seq, 0)},
        {make_op_ref(seq, 2)},
        {}};
}

// Fragment 3 : host-node TILE_OP reading a g0 chunk -
// producer, staging LINK, COPY g0->host, then the host TILE_OP owing
// the COPY's producer, D 20.
Plan fragment_host_tile(std::uint64_t seq)
{
    Plan p;
    p.plan_seq = seq;
    p.queue.push_back(make_tile_op(
        kKernel, 0, {operand(3, 0, Access::Write, 0, 0)}));
    p.queue.push_back(make_link(3, 0, 2, 1));
    p.queue.push_back(make_copy(3, 0, loc(0, 0), loc(2, 1)));
    p.queue.push_back(make_tile_op(
        kHostOp, 2, {operand(3, 0, Access::Read, 2, 1)}));
    return p;
}

std::vector<std::vector<OpRef>> owed_host_tile(std::uint64_t seq)
{
    return {{}, {}, {make_op_ref(seq, 0)}, {make_op_ref(seq, 2)}};
}

void check_record(SimTraceRecord const &r, std::size_t pos, PlanOpKind kind,
    LaneId lane, double start, double end)
{
    CHECK(r.op_position == pos);
    CHECK(r.kind == kind);
    CHECK(r.lane == lane);
    CHECK(r.start == start);
    CHECK(r.end == end);
}

// ---- the three fragments ----

void test_ii7_fragments()
{
    NodeInventory const inv = make_ii7_inventory();
    DurationModel const model = make_ii7_model();

    // The lane numbering the trace asserts ride on (exec lanes by
    // NodeId, then channel lanes in ascending (a, b) order), and the
    // fixture rates' own arithmetic - 160 and 1024 at ANY compile-time
    // class.
    CHECK(inv.lane_count() == 9);
    CHECK(inv.lane_of_exec(0) == 0);
    CHECK(inv.lane_of_exec(1) == 1);
    CHECK(inv.lane_of_exec(2) == 2);
    CHECK(inv.lane_of_chan(0, 1) == 3);
    CHECK(inv.lane_of_chan(0, 2) == 4);
    CHECK(inv.lane_of_chan(1, 0) == 5);
    CHECK(inv.lane_of_chan(1, 2) == 6);
    CHECK(inv.lane_of_chan(2, 0) == 7);
    CHECK(inv.lane_of_chan(2, 1) == 8);

    // Fragment 1 - peer COPY, makespan 240 : start
    // max(0, 40) = 40, end 200; the reader 200 -> 240.
    {
        TimingPass pass(inv, model);
        PlanTiming const t =
            pass.run_plan(fragment_peer(0), owed_peer(0));
        CHECK(t.local_makespan == 240u);
        CHECK(t.records.size() == 3u);
        check_record(t.records[0], 0, PlanOpKind::TileOp, 0, 0, 40);
        check_record(t.records[1], 1, PlanOpKind::Copy, 3, 40, 200);
        check_record(t.records[2], 2, PlanOpKind::TileOp, 1, 200, 240);
        CHECK(pass.run_makespan() == 240u);
        CHECK(pass.trace().size() == 3u);
    }

    // Fragment 2 - host-staged chain, makespan 2088 :
    // 40 -> 1064 -> 2088 on the two channel lanes, the LINK/UNLINK
    // absent from the trace (no lane, no times).
    {
        TimingPass pass(inv, model);
        PlanTiming const t =
            pass.run_plan(fragment_staged(0), owed_staged(0));
        CHECK(t.local_makespan == 2088u);
        CHECK(t.records.size() == 3u);
        check_record(t.records[0], 0, PlanOpKind::TileOp, 0, 0, 40);
        check_record(t.records[1], 2, PlanOpKind::Copy, 4, 40, 1064);
        check_record(t.records[2], 3, PlanOpKind::Copy, 8, 1064, 2088);
        CHECK(pass.run_makespan() == 2088u);
    }

    // Fragment 3 - host-node TILE_OP, makespan 1084 : the
    // COPY 40 -> 1064, the host op 1064 -> 1084 on exec(host).
    {
        TimingPass pass(inv, model);
        PlanTiming const t =
            pass.run_plan(fragment_host_tile(0), owed_host_tile(0));
        CHECK(t.local_makespan == 1084u);
        CHECK(t.records.size() == 3u);
        check_record(t.records[0], 0, PlanOpKind::TileOp, 0, 0, 40);
        check_record(t.records[1], 2, PlanOpKind::Copy, 4, 40, 1064);
        check_record(t.records[2], 3, PlanOpKind::TileOp, 2, 1064, 1084);
        CHECK(pass.run_makespan() == 1084u);
    }
}

// ---- the concurrency case ----

void test_concurrency()
{
    NodeInventory const inv = make_ii7_inventory();
    DurationModel const model = make_ii7_model();

    // Two disjoint TILE_OPs - no chunk in common, no owed edges - both
    // start at their OWN lane clocks (zero at cold start) and overlap
    // whole against whole despite the queue order; the third op, back
    // on exec(g0), serializes against its lane clock at 40.
    Plan p;
    p.plan_seq = 0;
    p.queue.push_back(make_tile_op(
        kKernel, 0, {operand(4, 0, Access::Write, 0, 0)}));
    p.queue.push_back(make_tile_op(
        kKernel, 1, {operand(5, 0, Access::Write, 1, 0)}));
    p.queue.push_back(make_tile_op(
        kKernel, 0, {operand(4, 0, Access::Read, 0, 0)}));

    TimingPass pass(inv, model);
    PlanTiming const t = pass.run_plan(p, {});
    CHECK(t.records.size() == 3u);
    check_record(t.records[0], 0, PlanOpKind::TileOp, 0, 0, 40);
    check_record(t.records[1], 1, PlanOpKind::TileOp, 1, 0, 40);
    check_record(t.records[2], 2, PlanOpKind::TileOp, 0, 40, 80);
    CHECK(t.local_makespan == 80u);
    CHECK(pass.run_makespan() == 80u);
}

// ---- an unmodeled pair is zero mean with infinite rmse ----

void test_duration_model_miss()
{
    NodeInventory const inv = make_ii7_inventory();
    DurationModel const model = make_ii7_model();

    // A task/node pair the model lacks: mean 0, infinite variance.
    {
        Plan p;
        p.plan_seq = 0;
        p.queue.push_back(make_tile_op(kGhost, 0, {}));
        TimingPass pass(inv, model);
        PlanTiming const t = pass.run_plan(p, {});
        CHECK(t.records.size() == 1);
        CHECK(t.records[0].end == 0.0);
        CHECK(std::isinf(t.records[0].rmse));
        CHECK(std::isinf(t.local_makespan_rmse));
    }

    // A channel the model lacks: the same zero mean / infinite rmse.
    {
        DurationModel holed = make_ii7_model();
        holed.channel_bytes_per_us[inv.lane_of_chan(0, 1)] = 0;
        Plan p;
        p.plan_seq = 0;
        p.queue.push_back(make_copy(1, 0, loc(0, 0), loc(1, 0)));
        TimingPass pass(inv, holed);
        PlanTiming const t = pass.run_plan(p, {});
        CHECK(t.records.size() == 1);
        CHECK(t.records[0].end == 0.0);
        CHECK(std::isinf(t.records[0].rmse));
        CHECK(std::isinf(t.local_makespan_rmse));
    }

    // The belt behind the check: a COPY over a channel the INVENTORY
    // lacks has no lane at all - never silently skipped as a
    // LINK/UNLINK would be; the checker's own row name, loud here too.
    {
        NodeInventory const no_peer(2, {4, 4, 4}, {0, 0, 0, 0});
        CHECK(no_peer.lane_count() == 7);
        Plan p;
        p.plan_seq = 0;
        p.queue.push_back(make_copy(1, 0, loc(0, 0), loc(1, 0)));
        TimingPass pass(no_peer, make_ii7_model());
        CHECK(throws_loud(
            [&] { pass.run_plan(p, {}); }, "copy-no-channel"));
    }
}

// ---- the pass's own rules: continuity, the seam, the run makespan ----

void test_continuity_and_seam()
{
    NodeInventory const inv = make_ii7_inventory();
    DurationModel const model = make_ii7_model();

    TimingPass pass(inv, model);

    // Plan 0: the peer fragment - the run's clocks end at exec(g0) 40,
    // exec(g1) 240, chan(0,1) 200.
    PlanTiming const t0 = pass.run_plan(fragment_peer(0), owed_peer(0));
    CHECK(t0.local_makespan == 240u);
    CHECK(pass.run_makespan() == 240u);

    // Retirement by displacement, the seam: every fact still names its
    // op, so the full live set drops nothing; a live ref that was
    // never timed is vacuous, not a fault.
    pass.retire({make_op_ref(0, 0), make_op_ref(0, 1), make_op_ref(0, 2),
        make_op_ref(99, 0)});

    // Plan 1: a TILE_OP on exec(g1) owing plan 0's COPY - a cross-plan
    // owed end (200) under a lane clock that has moved on to 240: the
    // clock wins, 240 -> 280. Lane clocks are CONTINUOUS across plan
    // boundaries , the owed ends come from the run-scoped
    // registry.
    Plan p1;
    p1.plan_seq = 1;
    p1.queue.push_back(
        make_tile_op(kKernel, 1, {operand(1, 0, Access::Read, 1, 0)}));
    PlanTiming const t1 = pass.run_plan(p1, {{make_op_ref(0, 1)}});
    CHECK(t1.records.size() == 1u);
    check_record(t1.records[0], 0, PlanOpKind::TileOp, 1, 240, 280);
    CHECK(t1.local_makespan == 280u);
    CHECK(pass.run_makespan() == 280u);

    // Displacement now drops the producer and the reader of plan 0 -
    // no fact names them any more; the arithmetic is unchanged either
    // way (a displaced fact is never named again).
    pass.retire({make_op_ref(0, 1), make_op_ref(1, 0)});

    // Plan 2: an op on exec(g0), whose clock has stood at 40 since
    // plan 0 - local makespan 80 while the RUN makespan stays 280: the
    // unowed tail on exec(g1) outlives the successor plan, exactly
    // what a per-plan number would hide .
    Plan p2;
    p2.plan_seq = 2;
    p2.queue.push_back(
        make_tile_op(kKernel, 0, {operand(1, 0, Access::Read, 0, 0)}));
    PlanTiming const t2 = pass.run_plan(p2, {});
    check_record(t2.records[0], 0, PlanOpKind::TileOp, 0, 40, 80);
    CHECK(t2.local_makespan == 80u);
    CHECK(pass.run_makespan() == 280u);
    CHECK(pass.trace().size() == 5u); // 3 + 1 + 1, run-wide

    // The belt: a caller defect handing an owed ref that displacement
    // retired - the registry-miss analog, loud, never serviced.
    Plan p3;
    p3.plan_seq = 3;
    p3.queue.push_back(
        make_tile_op(kKernel, 1, {operand(1, 0, Access::Read, 1, 0)}));
    CHECK(throws_loud([&] { pass.run_plan(p3, {{make_op_ref(0, 2)}}); },
        "owed-end-miss"));

    // And the issue-order discipline: a plan_seq that does not follow.
    CHECK(throws_loud([&] { pass.run_plan(fragment_peer(2), owed_peer(2)); },
        "run-queue order"));
}

// ---- the one-shot entry and the swimlane frames ----

void test_simulate_run_and_swimlanes()
{
    NodeInventory const inv = make_ii7_inventory();
    DurationModel const model = make_ii7_model();

    // The one-shot entry: fragment 3 then one plan touching only
    // exec(g1) - the second plan's local makespan is 40 while the RUN
    // makespan stays 1084 (the exec(host) tail; untouched-lane
    // arithmetic by inclusion). The retirement callback runs after
    // each plan; retiring everything changes not one number.
    Plan tail;
    tail.plan_seq = 1;
    tail.queue.push_back(
        make_tile_op(kKernel, 1, {operand(3, 0, Access::Read, 1, 0)}));

    std::size_t retire_calls = 0;
    RunTiming const run = simulate_run(
        {fragment_host_tile(0), tail}, inv, model,
        {owed_host_tile(0)}, // plan 1's view missing: the all-empty view
        [&](std::size_t) {
            retire_calls += 1;
            return std::vector<OpRef>{};
        });
    CHECK(run.plans.size() == 2u);
    CHECK(run.plans[0].local_makespan == 1084u);
    CHECK(run.plans[1].local_makespan == 40u);
    CHECK(run.plans[1].records.size() == 1u);
    check_record(run.plans[1].records[0], 0, PlanOpKind::TileOp, 1, 0, 40);
    CHECK(run.run_makespan == 1084u);
    CHECK(run.trace.size() == 4u);
    CHECK(retire_calls == 2u);

    // The swimlanes over fragment 3 alone: the FULL frame is the
    // default - nine rows, one per lane of the inventory, an empty
    // lane itself the finding, rendered "(idle)"; lanes named
    // exec(N)/chan(A,B), never vendors.
    TimingPass pass(inv, model);
    pass.run_plan(fragment_host_tile(0), owed_host_tile(0));

    SimSwimlanes const full = pass.swimlanes(LaneFrame::Full);
    CHECK(full.frame == LaneFrame::Full);
    CHECK(full.lanes.size() == 9u);
    CHECK(full.lanes[2].lane == 2);
    CHECK(full.lanes[2].segments.size() == 1u);
    CHECK(full.lanes[2].segments[0].op_position == 3u);
    CHECK(full.lanes[1].segments.empty());

    std::string const full_text = pass.render_swimlanes(); // Full: default
    CHECK(full_text ==
        "exec(0)  [p0 tile_op 0..40]\n"
        "exec(1)  (idle)\n"
        "exec(2)  [p3 tile_op 1064..1084]\n"
        "chan(0,1)  (idle)\n"
        "chan(0,2)  [p2 copy 40..1064]\n"
        "chan(1,0)  (idle)\n"
        "chan(1,2)  (idle)\n"
        "chan(2,0)  (idle)\n"
        "chan(2,1)  (idle)\n");
    CHECK(full_text.find("cuda") == std::string::npos);
    CHECK(full_text.find("stream") == std::string::npos);

    // TouchedSoFar: the concession - the monotone union since cold
    // start, never a per-plan subset: three lanes here, and four after
    // a plan that touches only exec(g1).
    std::string const touched_text =
        pass.render_swimlanes(LaneFrame::TouchedSoFar);
    CHECK(touched_text ==
        "exec(0)  [p0 tile_op 0..40]\n"
        "exec(2)  [p3 tile_op 1064..1084]\n"
        "chan(0,2)  [p2 copy 40..1064]\n");

    pass.run_plan(tail, {});
    SimSwimlanes const grown = pass.swimlanes(LaneFrame::TouchedSoFar);
    CHECK(grown.lanes.size() == 4u); // the union grew; plan 1 touched one
    CHECK(grown.lanes[1].lane == 1);
    CHECK(grown.lanes[1].segments.size() == 1u);
    CHECK(pass.swimlanes(LaneFrame::Full).lanes.size() == 9u);

    // The free render agrees with the member render over the record.
    SimSwimlanes const rec = pass.swimlanes(LaneFrame::TouchedSoFar);
    CHECK(render_swimlanes(rec, inv) == pass.render_swimlanes(
        LaneFrame::TouchedSoFar));
}

// A lane is TOUCHED by a zero-duration op though its clock never
// moved - the frame is the union of ops, not of clock motion.
void test_zero_duration_touch()
{
    NodeInventory const inv = make_ii7_inventory();
    DurationModel model = make_ii7_model();
    model.task_node[key(12, 0)] = 0;

    Plan p;
    p.plan_seq = 0;
    p.queue.push_back(make_tile_op(12, 0, {}));

    TimingPass pass(inv, model);
    PlanTiming const t = pass.run_plan(p, {});
    check_record(t.records[0], 0, PlanOpKind::TileOp, 0, 0, 0);
    CHECK(pass.run_makespan() == 0u);
    SimSwimlanes const touched = pass.swimlanes(LaneFrame::TouchedSoFar);
    CHECK(touched.lanes.size() == 1u);
    CHECK(touched.lanes[0].lane == 0);
}

// An empty queue is legal arithmetic: local makespan zero, no records,
// no clock moved.
void test_empty_plan()
{
    NodeInventory const inv = make_ii7_inventory();
    DurationModel const model = make_ii7_model();

    TimingPass pass(inv, model);
    Plan empty;
    empty.plan_seq = 5;
    PlanTiming const t = pass.run_plan(empty, {});
    CHECK(t.local_makespan == 0u);
    CHECK(t.records.empty());
    CHECK(pass.run_makespan() == 0u);
    CHECK(pass.trace().empty());

    Plan next;
    next.plan_seq = 6;
    next.queue.push_back(
        make_tile_op(kKernel, 0, {operand(1, 0, Access::Read, 0, 0)}));
    PlanTiming const t2 = pass.run_plan(next, {});
    check_record(t2.records[0], 0, PlanOpKind::TileOp, 0, 0, 40);
}

void test_rmse_propagation()
{
    NodeInventory const inv = make_ii7_inventory();
    DurationModel model = make_ii7_model();
    double const r_peer = model.channel_bytes_per_us[3];
    model.task_node_rmse[key(kKernel, 0)] = 3.0;
    model.task_node_rmse[key(kKernel, 1)] = 5.0;
    model.task_node_rmse[key(kHostOp, 2)] = 7.0;
    model.channel_rate_rmse.assign(9, 0.0);
    model.channel_rate_rmse[3] = static_cast<double>(r_peer) / 10.0;

    TimingPass pass(inv, model);
    PlanTiming const t = pass.run_plan(fragment_peer(1), owed_peer(1));
    // Producer 40 +/- 3, COPY 160 +/- 16, consumer 40 +/- 5. The
    // uncertainties compose as independent terms along the chain.
    double const copy_rmse = std::hypot(3.0, 16.0);
    double const end_rmse = std::hypot(copy_rmse, 5.0);
    CHECK(t.records.size() == 3);
    CHECK(t.records[0].rmse == 3.0);
    CHECK(std::abs(t.records[1].rmse - 16.0) < 1e-9);
    CHECK(std::abs(t.records[2].rmse - 5.0) < 1e-9);
    CHECK(std::abs(t.local_makespan_rmse - end_rmse) < 1e-9);
    CHECK(std::abs(pass.run_makespan_rmse() - end_rmse) < 1e-9);
}

void test_rmse_same_lane_tie_not_double_counted()
{
    NodeInventory const inv = make_ii7_inventory();
    DurationModel model = make_ii7_model();
    model.task_node[key(kKernel, 0)] = 0; // two zero-duration ops
    model.task_node_rmse[key(kKernel, 0)] = 2.0;

    Plan p;
    p.plan_seq = 1;
    p.queue.push_back(make_tile_op(
        kKernel, 0, {operand(1, 0, Access::Write, 0, 0)}));
    p.queue.push_back(make_tile_op(
        kKernel, 0, {operand(2, 0, Access::Write, 0, 0)}));
    TimingPass pass(inv, model);
    PlanTiming const t = pass.run_plan(p, {{}, {}});
    // The second op's end already carries both independent samples;
    // the local max must not add the first op's term again. The trace
    // record carries the op's own duration rmse.
    double const both = std::hypot(2.0, 2.0);
    CHECK(t.records[1].rmse == 2.0);
    CHECK(std::abs(t.local_makespan_rmse - both) < 1e-9);
}

void test_rmse_cross_lane_tie_combines()
{
    NodeInventory const inv = make_ii7_inventory();
    DurationModel model = make_ii7_model();
    model.task_node[key(kKernel, 0)] = 0;
    model.task_node[key(kKernel, 1)] = 0;
    model.task_node_rmse[key(kKernel, 0)] = 2.0;
    model.task_node_rmse[key(kKernel, 1)] = 2.0;

    Plan p;
    p.plan_seq = 1;
    p.queue.push_back(make_tile_op(
        kKernel, 0, {operand(1, 0, Access::Write, 0, 0)}));
    p.queue.push_back(make_tile_op(
        kKernel, 1, {operand(2, 0, Access::Write, 1, 0)}));
    TimingPass pass(inv, model);
    PlanTiming const t = pass.run_plan(p, {{}, {}});
    CHECK(std::abs(t.local_makespan_rmse -
        std::hypot(2.0, 2.0)) < 1e-9);
}

void test_copy_uses_occupied_span_over_rate()
{
    NodeInventory const inv = make_ii7_inventory();
    Plan p;
    p.plan_seq = 1;
    p.queue.push_back(make_copy(1, 0, loc(0, 0), loc(1, 0)));

    {
        DurationModel model;
        model.channel_bytes_per_us.assign(9, 0.0);
        model.channel_rate_rmse.assign(9, 0.0);
        model.channel_bytes_per_us[3] =
            static_cast<double>(chunk_class_bytes()) * 2.0;
        TimingPass pass(inv, model);
        PlanTiming const t = pass.run_plan(p, {{}});
        CHECK(t.records.size() == 1);
        CHECK(t.records[0].end == 0.5);
        CHECK(t.records[0].rmse == 0.0);
    }
    {
        DurationModel model;
        model.channel_bytes_per_us.assign(9, 0.0);
        model.channel_rate_rmse.assign(9, 0.0);
        model.channel_bytes_per_us[3] = 1.5;
        double const c = static_cast<double>(chunk_class_bytes());
        TimingPass pass(inv, model);
        PlanTiming const t = pass.run_plan(p, {{}});
        CHECK(std::abs(t.records[0].end - 2.0 * c / 3.0) < 1e-9);
    }
    {
        DurationModel model;
        model.channel_bytes_per_us.assign(9, 0.0);
        model.channel_rate_rmse.assign(9, 0.0);
        model.channel_bytes_per_us[3] = -1.0;
        TimingPass pass(inv, model);
        CHECK(throws_loud([&] { (void) pass.run_plan(p, {{}}); },
            "duration-model-invalid"));
    }
}
void test_derived_lane_rmse_reversed_order()
{
    NodeInventory const inv = make_ii7_inventory();
    DurationModel model = make_ii7_model();
    model.task_node[key(kKernel, 0)] = 0; // consumer adds no duration
    model.task_node_rmse[key(kKernel, 0)] = 0.0;
    double const r_peer = model.channel_bytes_per_us[3];
    model.channel_rate_rmse.assign(9, 0.0);
    model.channel_rate_rmse[3] = r_peer / 10.0; // COPY 160 +/- 16

    Plan p;
    p.plan_seq = 1;
    p.queue.push_back(make_copy(1, 0, loc(0, 0), loc(1, 0)));
    p.queue.push_back(make_tile_op(
        kKernel, 0, {operand(1, 0, Access::Read, 1, 0)}));
    TimingPass pass(inv, model);
    PlanTiming const t = pass.run_plan(p,
        {{}, {make_op_ref(1, 0)}});
    // The exec lane (index 0) mirrors the channel lane's end; it must
    // not be counted twice just because it is visited first.
    CHECK(std::abs(t.local_makespan_rmse - 16.0) < 1e-9);
    CHECK(std::abs(pass.run_makespan_rmse() - 16.0) < 1e-9);
}

void test_derived_lane_provenance_across_plans()
{
    NodeInventory const inv = make_ii7_inventory();
    DurationModel model = make_ii7_model();
    model.task_node[key(kKernel, 0)] = 0;
    model.task_node_rmse[key(kKernel, 0)] = 0.0;
    double const r_peer = model.channel_bytes_per_us[3];
    model.channel_rate_rmse.assign(9, 0.0);
    model.channel_rate_rmse[3] = r_peer / 10.0;

    TimingPass pass(inv, model);
    Plan p1;
    p1.plan_seq = 1;
    p1.queue.push_back(make_copy(1, 0, loc(0, 0), loc(1, 0)));
    p1.queue.push_back(make_tile_op(
        kKernel, 0, {operand(1, 0, Access::Read, 1, 0)}));
    (void) pass.run_plan(p1, {{}, {make_op_ref(1, 0)}});

    // A later zero-duration pass-through on the derived lane must keep
    // its provenance instead of being counted against the source lane.
    Plan p2;
    p2.plan_seq = 2;
    p2.queue.push_back(make_tile_op(
        kKernel, 0, {operand(1, 0, Access::Read, 1, 0)}));
    PlanTiming const t2 = pass.run_plan(p2, {{}});
    // The plan's own rmse is the quadrature sum of its own ops; the
    // inherited copy uncertainty is retained by the run accumulator.
    CHECK(t2.local_makespan_rmse == 0.0);
    CHECK(std::abs(pass.run_makespan_rmse() - 16.0) < 1e-9);
}

void test_derived_chain_contributes_once()
{
    NodeInventory const inv = make_ii7_inventory();
    DurationModel model = make_ii7_model();
    model.task_node[key(kKernel, 0)] = 0;
    model.task_node[key(kKernel, 1)] = 0;
    model.task_node_rmse[key(kKernel, 0)] = 0.0;
    model.task_node_rmse[key(kKernel, 1)] = 0.0;
    double const r_peer = model.channel_bytes_per_us[3];
    model.channel_rate_rmse.assign(9, 0.0);
    model.channel_rate_rmse[3] = r_peer / 10.0;

    Plan p;
    p.plan_seq = 1;
    p.queue.push_back(make_copy(1, 0, loc(0, 0), loc(1, 0)));
    p.queue.push_back(make_tile_op(
        kKernel, 0, {operand(1, 0, Access::Read, 1, 0)}));
    p.queue.push_back(make_tile_op(
        kKernel, 1, {operand(1, 0, Access::Read, 0, 0)}));
    TimingPass pass(inv, model);
    PlanTiming const t = pass.run_plan(p,
        {{}, {make_op_ref(1, 0)}, {make_op_ref(1, 1)}});
    CHECK(std::abs(t.local_makespan_rmse - 16.0) < 1e-9);
    CHECK(std::abs(pass.run_makespan_rmse() - 16.0) < 1e-9);
}

void test_zero_mean_nonzero_rmse_is_independent()
{
    NodeInventory const inv = make_ii7_inventory();
    DurationModel model = make_ii7_model();
    model.task_node[key(kKernel, 0)] = 0;
    model.task_node_rmse[key(kKernel, 0)] = 5.0;
    double const r_peer = model.channel_bytes_per_us[3];
    model.channel_rate_rmse.assign(9, 0.0);
    model.channel_rate_rmse[3] = r_peer / 10.0;

    Plan p;
    p.plan_seq = 1;
    p.queue.push_back(make_copy(1, 0, loc(0, 0), loc(1, 0)));
    p.queue.push_back(make_tile_op(
        kKernel, 0, {operand(1, 0, Access::Read, 1, 0)}));
    TimingPass pass(inv, model);
    PlanTiming const t = pass.run_plan(p,
        {{}, {make_op_ref(1, 0)}});
    double const expected = std::hypot(16.0, 5.0);
    CHECK(std::abs(t.local_makespan_rmse - expected) < 1e-9);
    CHECK(std::abs(pass.run_makespan_rmse() - expected) < 1e-9);
}

void test_multi_source_combination_counts_once()
{
    NodeInventory const inv = make_ii7_inventory();
    DurationModel model = make_ii7_model();
    model.task_node[key(kKernel, 0)] = 100;
    model.task_node[key(kKernel, 1)] = 100;
    model.task_node[key(kKernel, 2)] = 0;
    model.task_node_rmse[key(kKernel, 0)] = 3.0;
    model.task_node_rmse[key(kKernel, 1)] = 4.0;
    model.task_node_rmse[key(kKernel, 2)] = 0.0;

    Plan p;
    p.plan_seq = 1;
    p.queue.push_back(make_tile_op(
        kKernel, 0, {operand(1, 0, Access::Write, 0, 0)}));
    p.queue.push_back(make_tile_op(
        kKernel, 1, {operand(2, 0, Access::Write, 1, 0)}));
    p.queue.push_back(make_tile_op(
        kKernel, 2, {operand(2, 0, Access::Read, 1, 0)}));
    TimingPass pass(inv, model);
    PlanTiming const t = pass.run_plan(p,
        {{}, {}, {make_op_ref(1, 0), make_op_ref(1, 1)}});
    double const expected = std::hypot(3.0, 4.0);
    CHECK(std::abs(t.local_makespan_rmse - expected) < 1e-9);
    CHECK(std::abs(pass.run_makespan_rmse() - expected) < 1e-9);
}

void test_folded_combination_survives_later_ops()
{
    NodeInventory const inv = make_ii7_inventory();
    DurationModel model = make_ii7_model();
    model.task_node[key(kKernel, 0)] = 100;
    model.task_node[key(kKernel, 1)] = 100;
    model.task_node[key(kKernel, 2)] = 0;
    model.task_node[key(13, 0)] = 50;
    model.task_node[key(13, 1)] = 50;
    model.task_node_rmse[key(kKernel, 0)] = 3.0;
    model.task_node_rmse[key(kKernel, 1)] = 4.0;
    model.task_node_rmse[key(kKernel, 2)] = 0.0;
    model.task_node_rmse[key(13, 0)] = 0.0;
    model.task_node_rmse[key(13, 1)] = 0.0;

    Plan p;
    p.plan_seq = 1;
    p.queue.push_back(make_tile_op(
        kKernel, 0, {operand(1, 0, Access::Write, 0, 0)}));
    p.queue.push_back(make_tile_op(
        kKernel, 1, {operand(2, 0, Access::Write, 1, 0)}));
    p.queue.push_back(make_tile_op(
        kKernel, 2, {operand(2, 0, Access::Read, 1, 0)}));
    p.queue.push_back(make_tile_op(
        13, 0, {operand(3, 0, Access::Write, 0, 0)}));
    p.queue.push_back(make_tile_op(
        13, 1, {operand(4, 0, Access::Write, 1, 0)}));
    TimingPass pass(inv, model);
    PlanTiming const t = pass.run_plan(p,
        {{}, {}, {make_op_ref(1, 1)}, {}, {}});
    double const expected = std::hypot(3.0, 4.0);
    CHECK(std::abs(t.local_makespan_rmse - expected) < 1e-9);
    CHECK(std::abs(pass.run_makespan_rmse() - expected) < 1e-9);
}

void test_tie_combination_on_existing_lane()
{
    NodeInventory const inv = make_ii7_inventory();
    DurationModel model = make_ii7_model();
    model.task_node[key(kKernel, 0)] = 100;
    model.task_node[key(kKernel, 1)] = 100;
    model.task_node[key(kKernel, 2)] = 0;
    model.task_node_rmse[key(kKernel, 0)] = 3.0;
    model.task_node_rmse[key(kKernel, 1)] = 4.0;
    model.task_node_rmse[key(kKernel, 2)] = 0.0;

    Plan p;
    p.plan_seq = 1;
    p.queue.push_back(make_tile_op(
        kKernel, 0, {operand(1, 0, Access::Write, 0, 0)}));
    p.queue.push_back(make_tile_op(
        kKernel, 1, {operand(2, 0, Access::Write, 1, 0)}));
    p.queue.push_back(make_tile_op(
        kKernel, 2, {operand(2, 0, Access::Read, 1, 0)}));
    TimingPass pass(inv, model);
    PlanTiming const t = pass.run_plan(p,
        {{}, {}, {make_op_ref(1, 1)}});
    double const expected = std::hypot(3.0, 4.0);
    CHECK(std::abs(t.local_makespan_rmse - expected) < 1e-9);
    CHECK(std::abs(pass.run_makespan_rmse() - expected) < 1e-9);
}

void test_missing_model_is_zero_mean_infinite_rmse()
{
    NodeInventory const inv = make_ii7_inventory();
    DurationModel model;
    model.channel_bytes_per_us.assign(9, 0.0); // no channel rate
    model.channel_rate_rmse.assign(9, 0.0);

    Plan p;
    p.plan_seq = 1;
    p.queue.push_back(make_tile_op(
        kKernel, 0, {operand(1, 0, Access::Write, 0, 0)}));
    p.queue.push_back(make_copy(1, 0, loc(0, 0), loc(1, 0)));
    TimingPass pass(inv, model);
    PlanTiming const t = pass.run_plan(p, {{}, {}});
    CHECK(t.records.size() == 2);
    CHECK(t.records[0].end == 0.0); // missing task: mean 0
    CHECK(t.records[1].end == 0.0); // missing channel: mean 0
    CHECK(std::isinf(t.records[0].rmse));
    CHECK(std::isinf(t.records[1].rmse));
    CHECK(std::isinf(t.local_makespan_rmse));
    CHECK(std::isinf(pass.run_makespan_rmse()));

    // One unmodeled op at clock 0 while the other lanes are idle at 0:
    // an idle lane must not mask the infinite rmse.
    {
        Plan p;
        p.plan_seq = 1;
        p.queue.push_back(make_tile_op(kGhost, 0, {}));
        TimingPass single(inv, model);
        (void) single.run_plan(p, {});
        CHECK(std::isinf(single.run_makespan_rmse()));
    }

    // An unmodeled op below a modeled higher-mean op: its infinite
    // variance still makes the makespan variance infinite.
    {
        Plan p;
        p.plan_seq = 1;
        p.queue.push_back(make_tile_op(
            kGhost, 0, {operand(1, 0, Access::Write, 0, 0)}));
        p.queue.push_back(make_tile_op(
            kKernel, 1, {operand(2, 0, Access::Write, 1, 0)}));
        DurationModel mixed_model = make_ii7_model();
        TimingPass mixed(inv, mixed_model);
        PlanTiming const t = mixed.run_plan(p, {{}, {}});
        CHECK(t.local_makespan == 40.0);
        CHECK(std::isinf(t.local_makespan_rmse));
        CHECK(std::isinf(mixed.run_makespan_rmse()));
    }
}

} // namespace

int main()
{
    test_ii7_fragments();
    test_concurrency();
    test_duration_model_miss();
    test_continuity_and_seam();
    test_simulate_run_and_swimlanes();
    test_zero_duration_touch();
    test_empty_plan();
    test_rmse_propagation();
    test_rmse_same_lane_tie_not_double_counted();
    test_rmse_cross_lane_tie_combines();
    test_copy_uses_occupied_span_over_rate();
    test_derived_lane_rmse_reversed_order();
    test_derived_lane_provenance_across_plans();
    test_derived_chain_contributes_once();
    test_zero_mean_nonzero_rmse_is_independent();
    test_multi_source_combination_counts_once();
    test_tie_combination_on_existing_lane();
    test_folded_combination_survives_later_ops();
    test_missing_model_is_zero_mean_infinite_rmse();

    if (g_checks_failed != 0)
    {
        std::cerr << g_checks_failed << " check(s) failed\n";
    }
    return g_checks_failed == 0 ? 0 : 1;
}
