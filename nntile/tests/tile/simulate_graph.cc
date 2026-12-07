/*! @copyright (c) 2026-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *                 2023-2026    Artificial Intelligence Research Institute
 *                              (AIRI), Russia. All rights reserved.
 *
 * NNTile is software framework for fast training of big neural networks on
 * distributed-memory heterogeneous systems with GPU acceleration.
 *
 * @file nntile/tests/tile/simulate_graph.cc
 * A small TensorGraph simulated in a build without a device kind: the
 * D3 regression test. A codelet declares the kinds it supports, and a
 * body is bound separately, so a CUDA-free build — where the NNTile
 * codelets declare cuda and carry no body — plans the same graph a CUDA
 * build plans: every task on the CUDA node, and every act priced by the
 * keys a CUDA build measures, with the same makespan. A key that
 * differed between the builds would leave its act unpriced and the
 * run's rmse infinite.
 *
 * @version 2.0.0
 * */

#include "context_fixture.hh"

#include <nntile/constants.hh>
#include <nntile/tensor.hh>
#include <nntile/tile.hh>
#include <nntile/runtime.hh>
#include <nntile/tensor/ops/gemm.hh>
#include <nntile/tensor/ops/add.hh>
#include <nntile/tensor/ops/relu.hh>

#include <nnhaul/profile.hh>
#include <nnhaul/test_hooks.hh>

#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace nntile;
namespace gt = nntile::tensor;

namespace
{

//! The graph: c = A @ B, d = c + x, e = relu(d); one tile per tensor,
//! 16x16 fp32 (1024 bytes).
struct SmallGraph
{
    TensorGraph tg{"sim_graph"};
    TensorRef a = tg.data({16, 16}, DataType::FP32);
    TensorRef b = tg.data({16, 16}, DataType::FP32);
    TensorRef x = tg.data({16, 16}, DataType::FP32);
    TensorRef c = TensorRef::adopt(
        gt::gemm(a, b, Scalar(1.0f), false, false, 1, 0));
    TensorRef d = TensorRef::adopt(gt::add(Scalar(1.0f), c, Scalar(1.0f), x));
    TensorRef e = TensorRef::adopt(gt::relu(d));
};

//! Binds the graph's three inputs and runs it: three tile ops. The
//! vectors must outlive the run.
struct Inputs
{
    std::vector<float> a = std::vector<float>(256, 0.01f);
    std::vector<float> b = std::vector<float>(256, 0.02f);
    std::vector<float> x = std::vector<float>(256, 0.03f);
};

void run(Runtime &runtime, SmallGraph &g, Inputs const &in)
{
    runtime.bind_data(g.a, in.a);
    runtime.bind_data(g.b, in.b);
    runtime.bind_data(g.x, in.x);
    runtime.execute();
    runtime.wait();
}

//! The keys of the graph's acts as a CUDA build measures them: a codelet
//! with its shape string and its node, and the two channels by their
//! lane names. Nothing built enters a key — the same graph gives the
//! same keys in a CUDA-free build, which is what the test proves. To
//! re-read them, run the execute-mode case at the end of this file by
//! name in a CUDA build, and review a change here like code.
char const *const kGemmKey =
    "codelet=nntile_gemm_fp32;shapes=1:1024:r,1:1024:r,1:1024:w,@node=0";
char const *const kAddKey =
    "codelet=nntile_add_fp32;shapes=1:1024:r,1:1024:r,1:1024:w,@node=0";
char const *const kReluKey =
    "codelet=nntile_relu_fp32;shapes=1:1024:r,1:1024:w,@node=0";
char const *const kToDevice = "chan(1,0)";
char const *const kToHost = "chan(0,1)";

//! The prices, set in memory and without error: microseconds per task,
//! bytes per microsecond per channel (one 1024-byte tile a copy takes
//! 1024 us).
double const kGemmUs = 100.0;
double const kAddUs = 10.0;
double const kReluUs = 1.0;
double const kCopyUs = 1024.0;

//! The run's makespan, in microseconds. The three input publishes are
//! host-lane ops priced at zero; then the batch's plan, in order: two
//! input tiles copied host -> device, gemm, the third input copied in,
//! add, one copy device -> host, relu. One device lane and one channel
//! per direction; an op starts when its lane is free and the ops it
//! owes are done:
//!   a, b in:   [0, 1024], [1024, 2048]
//!   gemm:      owes a and b: [2048, 2148]
//!   x in:      behind the gemm in the plan's order: [2148, 3172]
//!   c out:     owes the gemm: [2148, 3172]
//!   add:       owes the gemm and x: [3172, 3182]
//!   relu:      owes add: [3182, 3183]
//! The output's acquire then adds one copy device -> host behind relu:
//! [3183, 4207].
double const kMakespanUs = 3183.0;
double const kMakespanWithOutputUs = 4207.0;

} // namespace

TEST_CASE_METHOD(nntile::test::SimulatedContextFixture,
    "tile simulate graph: a build without a device kind plans and prices "
    "an NNTile graph",
    "[graph][tile][simulate]")
{
    // The graph, priced in memory: every act exactly, without error.
    ::nnhaul::Profile &profile = ::nnhaul::Profile::global();
    profile.set_task(kGemmKey, kGemmUs);
    profile.set_task(kAddKey, kAddUs);
    profile.set_task(kReluKey, kReluUs);
    profile.set_channel(kToDevice, 1024.0 / kCopyUs);
    profile.set_channel(kToHost, 1024.0 / kCopyUs);

    SmallGraph g;
    Inputs const in;
    TileGraph tile_graph = TileGraph::from_tensor_graph(g.tg);
    Runtime runtime(tile_graph);
    runtime.compile();
    REQUIRE(runtime.execution_op_count() == 3);
    run(runtime, g, in);

    // Plans exist, and every submitted task went to the CUDA node: none
    // resolved to the host, none to a kind the build has no body for.
    ::nnhaul::SimulationResult const res = ::nnhaul::simulation_result();
    REQUIRE(res.has_plans);
    std::size_t tasks_seen = 0;
    for (auto const &view : ::nnhaul::tasks())
    {
        INFO("task " << view.codelet);
        REQUIRE(view.phase == ::nnhaul::TaskPhase::Done);
        REQUIRE(view.worker == 0);
        REQUIRE(view.kind == ::nnhaul::Kind::Cuda);
        REQUIRE(view.kind_name == "cuda");
        ++tasks_seen;
    }
    REQUIRE(tasks_seen == 3);

    // Priced whole: a zero rmse is a finite one, and no act went
    // unpriced (an unmodelled duration has an infinite rmse).
    REQUIRE(std::isfinite(res.run_makespan_rmse));
    REQUIRE(res.run_makespan_rmse == 0.0);
    REQUIRE(res.run_makespan == kMakespanUs);

    // The three codelets are the device lane's timed ops, each at its
    // price.
    std::size_t device_ops = 0;
    for (auto const &op : res.trace)
    {
        if (op.kind == ::nnhaul::SimOpKind::TileOp && op.lane == 0)
        {
            ++device_ops;
        }
    }
    REQUIRE(device_ops == 3);

    // The run still yields its product: the output is acquired (a
    // zero placeholder in simulation), on the same priced channels.
    std::vector<float> const out = runtime.get_output<float>(g.e);
    REQUIRE(out.size() == 256);
    ::nnhaul::SimulationResult const after = ::nnhaul::simulation_result();
    REQUIRE(after.has_plans);
    REQUIRE(after.run_makespan_rmse == 0.0);
    REQUIRE(after.run_makespan == kMakespanWithOutputUs);
}

// What the keys are, read back from an execution: a CUDA build on a
// machine with a device. Not part of any suite — run it by name,
//   test_simulate_graph "tile simulate graph keys"
// and compare with the constants above.
TEST_CASE_METHOD(nntile::test::CudaContextFixture,
    "tile simulate graph keys (execute mode, a CUDA build)", "[.][simkeys]")
{
    ::nnhaul::Profile &profile = ::nnhaul::Profile::global();
    profile.clear();
    SmallGraph g;
    Inputs const in;
    TileGraph tile_graph = TileGraph::from_tensor_graph(g.tg);
    Runtime runtime(tile_graph);
    runtime.compile();
    run(runtime, g, in);
    std::vector<float> const out = runtime.get_output<float>(g.e);
    REQUIRE(out.size() == 256);
    ::nnhaul::wait();
    for (std::string const &key : profile.task_keys())
    {
        std::printf("TASK %s\n", key.c_str());
    }
    for (std::string const &key : profile.channel_keys())
    {
        std::printf("CHAN %s\n", key.c_str());
    }
    for (auto const &view : ::nnhaul::tasks())
    {
        std::printf("VIEW %s worker=%d kind=%s\n", view.codelet.c_str(),
            view.worker, view.kind_name.c_str());
    }
    ::nnhaul::SimulationResult const res = ::nnhaul::simulation_result();
    std::printf("SIM has_plans=%d makespan=%.9g rmse=%.9g\n",
        static_cast<int>(res.has_plans), res.run_makespan,
        res.run_makespan_rmse);
}
