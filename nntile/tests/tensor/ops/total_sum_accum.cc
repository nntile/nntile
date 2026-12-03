/*! @copyright (c) 2022-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *                 2023-2026    Artificial Intelligence Research Institute
 *                              (AIRI), Russia. All rights reserved.
 *
 * NNTile is software framework for fast training of big neural networks on
 * distributed-memory heterogeneous systems with GPU acceleration.
 *
 * @file nntile/tests/tensor_graph/total_sum_accum.cc
 * Test TensorGraph total_sum_accum operation.
 *
 * @version 2.0.0
 * */

#include "nntile/tensor/ops/total_sum_accum.hh"

#include "context_fixture.hh"
#include "nntile/tensor.hh"
#include "nntile/tensor/axis_descriptor.hh"
#include "nntile/tile.hh"
#include "nntile/tensor.hh"
#include "nntile/tensor/ops/total_sum_accum.hh"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <catch2/generators/catch_generators_all.hpp>
#include <cstdint>
#include <numeric>

using namespace nntile;
using namespace nntile;
namespace gt = nntile::tensor;
using Catch::Matchers::ContainsSubstring;

namespace
{

constexpr Scalar alpha_one = 1.0;
constexpr Index ignore_index = -1;
constexpr float tolerance = 1e-4f;
constexpr int distr_rank_single = 0;

}

TEST_CASE("TensorGraph total_sum_accum structure", "[graph][tensor]")
{
    TensorGraph graph("test");

    nntile::TensorRef logsumexp = graph.data({4});
    logsumexp->set_name("logsumexp");
    nntile::TensorRef src = graph.data({4, 3});
    src->set_name("src");
    nntile::TensorRef labels = graph.data({4}, DataType::INT64);
    labels->set_name("labels");
    nntile::TensorRef val = graph.data({}, DataType::FP32);
    val->set_name("val");

    gt::total_sum_accum(alpha_one, logsumexp, src, labels, val, ignore_index);

    // val + the implicit count/inv_count scalars are all graph data.
    REQUIRE(graph.num_data() == 6);
    // Two accumulator clears plus the reduction.
    REQUIRE(graph.num_ops() == 3);

    const auto &op = graph.ops()[2];
    REQUIRE(op->op_name() == "TOTAL_SUM_ACCUM");
    REQUIRE(op->inputs().size() == 6);
    REQUIRE(op->outputs().size() == 3);
    REQUIRE(op->outputs()[0] == val);
}

TEST_CASE(
    "TensorGraph total_sum_accum rejects aliased operands", "[graph][tensor]")
{
    TensorGraph graph("test");
    nntile::TensorRef logsumexp = graph.data({4});
    logsumexp->set_name("logsumexp");
    nntile::TensorRef src = graph.data({4, 3});
    src->set_name("src");
    nntile::TensorRef labels = graph.data({4}, DataType::INT64);
    labels->set_name("labels");
    nntile::TensorRef val = graph.data({}, DataType::FP32);
    val->set_name("val");
    nntile::TensorRef count = graph.data({}, DataType::INT64);
    count->set_name("count");

    // val is the sum, inv_count the reciprocal of the count: one tensor in
    // both roles would make the finalize step read what it overwrites.
    REQUIRE_THROWS_WITH(
        gt::total_sum_accum(alpha_one, logsumexp, src, labels, val,
            ignore_index, count, val, false),
        ContainsSubstring("must be distinct tensors"));
    REQUIRE(graph.num_ops() == 0);
}

TEST_CASE("TensorGraph total_sum_accum rejects null", "[graph][tensor]")
{
    TensorGraph graph("test");
    nntile::TensorRef logsumexp = graph.data({4});
    logsumexp->set_name("logsumexp");
    nntile::TensorRef src = graph.data({4, 3});
    src->set_name("src");
    nntile::TensorRef labels = graph.data({4}, DataType::INT64);
    labels->set_name("labels");
    nntile::TensorRef val = graph.data({}, DataType::FP32);
    val->set_name("val");

    REQUIRE_THROWS_AS(gt::total_sum_accum(
                          alpha_one, nullptr, src, labels, val, ignore_index),
        std::invalid_argument);
    REQUIRE_THROWS_AS(
        gt::total_sum_accum(
            alpha_one, logsumexp, nullptr, labels, val, ignore_index),
        std::invalid_argument);
    REQUIRE_THROWS_AS(
        gt::total_sum_accum(
            alpha_one, logsumexp, src, nullptr, val, ignore_index),
        std::invalid_argument);
    REQUIRE_THROWS_AS(
        gt::total_sum_accum(
            alpha_one, logsumexp, src, labels, nullptr, ignore_index),
        std::invalid_argument);
}

TEST_CASE(
    "TensorGraph total_sum_accum aliases before creating scalars",
    "[graph][tensor]")
{
    TensorGraph graph("test");
    nntile::TensorRef logsumexp = graph.data({4});
    logsumexp->set_name("logsumexp");
    nntile::TensorRef src = graph.data({4, 3});
    src->set_name("src");
    nntile::TensorRef labels = graph.data({4}, DataType::INT64);
    labels->set_name("labels");

    // val aliases logsumexp; count and inv_count are omitted. The refusal
    // must come before their emplace_data calls.
    REQUIRE_THROWS_WITH(
        gt::total_sum_accum(alpha_one, logsumexp, src, labels, logsumexp,
            ignore_index),
        ContainsSubstring("must be distinct tensors"));
    REQUIRE(graph.num_data() == 3);
    REQUIRE(graph.num_ops() == 0);
}

TEST_CASE(
    "TensorGraph total_sum_accum rejects aliased supplied scalars",
    "[graph][tensor]")
{
    TensorGraph graph("test");
    nntile::TensorRef logsumexp = graph.data({4});
    logsumexp->set_name("logsumexp");
    nntile::TensorRef src = graph.data({4, 3});
    src->set_name("src");
    nntile::TensorRef labels = graph.data({4}, DataType::INT64);
    labels->set_name("labels");
    nntile::TensorRef val = graph.data({}, DataType::FP32);
    val->set_name("val");

    // Every supplied optional is validated before a missing one is created,
    // so each refusal must also leave the graph's node and op counts alone.
    auto refuse = [&](nntile::TensorRef const &count,
                      nntile::TensorRef const &inv_count)
    {
        std::size_t const data_before = graph.num_data();
        std::size_t const ops_before = graph.num_ops();
        REQUIRE_THROWS_WITH(
            gt::total_sum_accum(alpha_one, logsumexp, src, labels, val,
                ignore_index, count.operator->(), inv_count.operator->(),
                false),
            ContainsSubstring("must be distinct tensors"));
        REQUIRE(graph.num_data() == data_before);
        REQUIRE(graph.num_ops() == ops_before);
    };

    SECTION("val aliases the supplied count")
    {
        refuse(val, nntile::TensorRef{});
    }
    SECTION("val aliases the supplied inv_count")
    {
        refuse(nntile::TensorRef{}, val);
    }
    SECTION("count aliases the supplied inv_count")
    {
        // These dtypes differ (INT64/FP32), so the alias check is what
        // refuses the pair, before any dtype validation.
        nntile::TensorRef accum = graph.data({}, DataType::INT64);
        accum->set_name("accum");
        refuse(accum, accum);
    }
    SECTION("count aliases class_labels")
    {
        // Both INT64: a pair that is otherwise legal.
        refuse(labels, nntile::TensorRef{});
    }
    SECTION("inv_count aliases src")
    {
        // Both FP32: a pair that is otherwise legal.
        refuse(nntile::TensorRef{}, src);
    }
}

TEST_CASE(
    "TensorGraph total_sum_accum rejects wrong dtypes", "[graph][tensor]")
{
    TensorGraph graph("test");
    nntile::TensorRef logsumexp = graph.data({4});
    logsumexp->set_name("logsumexp");
    nntile::TensorRef src = graph.data({4, 3});
    src->set_name("src");
    nntile::TensorRef labels = graph.data({4});
    labels->set_name("labels"); // FP32 default
    nntile::TensorRef val = graph.data({}, DataType::FP32);
    val->set_name("val");

    REQUIRE_THROWS_AS(
        gt::total_sum_accum(
            alpha_one, logsumexp, src, labels, val, ignore_index),
        std::invalid_argument);
}

TEST_CASE_METHOD(nntile::test::ContextFixture,
    "TensorGraph total_sum_accum tiled matches untiled",
    "[graph][tensor]")
{
    const auto [labels_shape, n_class] =
        GENERATE(std::tuple{std::vector<Index>{4}, Index(6)},
            std::tuple{std::vector<Index>{2, 4}, Index(4)});

    std::vector<Index> src_shape = labels_shape;
    src_shape.push_back(n_class);

    const Index labels_nelems = std::accumulate(labels_shape.begin(),
        labels_shape.end(),
        Index(1),
        std::multiplies<>());
    const Index src_nelems = std::accumulate(
        src_shape.begin(), src_shape.end(), Index(1), std::multiplies<>());

    std::vector<float> logsumexp_data(labels_nelems);
    std::vector<float> src_data(src_nelems);
    std::vector<std::int64_t> labels_data(labels_nelems);
    std::vector<float> val_data(1, 0.0f);

    for (Index i = 0; i < labels_nelems; ++i)
    {
        logsumexp_data[i] = static_cast<float>(i % 5);
        labels_data[i] = static_cast<std::int64_t>(i % n_class);
    }
    for (Index i = 0; i < src_nelems; ++i)
    {
        src_data[i] = static_cast<float>(i % 10);
    }

    // --- Untiled run ---
    std::vector<float> untiled_result;
    {
        TensorGraph graph("total_sum_accum_untiled");
        nntile::TensorRef logsumexp_node = graph.data(labels_shape, DataType::FP32);
    logsumexp_node->set_name("logsumexp");
        nntile::TensorRef src_node = graph.data(src_shape, DataType::FP32);
    src_node->set_name("src");
        nntile::TensorRef labels_node = graph.data(labels_shape, DataType::INT64);
    labels_node->set_name("labels");
        nntile::TensorRef val_node = graph.data({}, DataType::FP32);
    val_node->set_name("val");

        gt::total_sum_accum(alpha_one,
            logsumexp_node,
            src_node,
            labels_node,
            val_node,
            ignore_index);

        TileGraph tile_graph = TileGraph::from_tensor_graph(graph);

        Runtime runtime(tile_graph);
        runtime.compile();

        runtime.bind_data(logsumexp_node, logsumexp_data);
        runtime.bind_data(src_node, src_data);
        runtime.bind_data(labels_node, labels_data);
        runtime.bind_data(val_node, val_data);
        runtime.execute();
        runtime.wait();

        untiled_result = runtime.get_output<float>(val_node);
    }

    // --- Tiled run ---
    std::vector<float> tiled_result;
    {
        TensorGraph graph("total_sum_accum_tiled");
        nntile::TensorRef logsumexp_node = graph.data(labels_shape, DataType::FP32);
    logsumexp_node->set_name("logsumexp");
        nntile::TensorRef src_node = graph.data(src_shape, DataType::FP32);
    src_node->set_name("src");
        nntile::TensorRef labels_node = graph.data(labels_shape, DataType::INT64);
    labels_node->set_name("labels");
        nntile::TensorRef val_node = graph.data({}, DataType::FP32);
    val_node->set_name("val");

        gt::total_sum_accum(alpha_one,
            logsumexp_node,
            src_node,
            labels_node,
            val_node,
            ignore_index);
        auto *nclass_axis = src_node->axis(src_node->ndim() - 1);
        for (auto *ag : graph.axis_groups())
        {
            if (ag == nclass_axis)
            {
                ag->set_tiling(ag->extent);
            }
            else
            {
                ag->set_tiling((ag->extent + 1) / 2);
            }
        }

        TileGraph tile_graph = TileGraph::from_tensor_graph(graph);

        Runtime runtime(tile_graph);
        runtime.compile();

        runtime.bind_data(logsumexp_node, logsumexp_data);
        runtime.bind_data(src_node, src_data);
        runtime.bind_data(labels_node, labels_data);
        runtime.bind_data(val_node, val_data);
        runtime.execute();
        runtime.wait();

        tiled_result = runtime.get_output<float>(val_node);
    }

    // --- Compare ---
    constexpr float tol = 1e-4f;
    REQUIRE(tiled_result.size() == untiled_result.size());
    for (size_t i = 0; i < tiled_result.size(); ++i)
    {
        REQUIRE(std::abs(tiled_result[i] - untiled_result[i]) < tol);
    }
}

TEST_CASE_METHOD(nntile::test::ContextFixture,
    "TensorGraph total_sum_accum mean with ignore across tiles",
    "[graph][tensor]")
{
    const std::vector<Index> labels_shape = {2, 4};
    const Index n_class = 4;
    std::vector<Index> src_shape = labels_shape;
    src_shape.push_back(n_class);
    const Index labels_nelems = 8;
    const Index src_nelems = labels_nelems * n_class;
    constexpr Index ignore_index = -100;
    constexpr float alpha = 1.0f;

    std::vector<float> logsumexp_data(labels_nelems);
    std::vector<float> src_data(src_nelems);
    std::vector<std::int64_t> labels_data(labels_nelems);
    std::vector<float> val_data(1, 0.0f);
    for (Index i = 0; i < labels_nelems; ++i)
    {
        logsumexp_data[i] = static_cast<float>(i % 5);
        labels_data[i] = (i % 3 == 2)
            ? static_cast<std::int64_t>(ignore_index)
            : static_cast<std::int64_t>(i % n_class);
    }
    for (Index i = 0; i < src_nelems; ++i)
    {
        src_data[i] = static_cast<float>(i % 10);
    }

    // Independent reference: 6 of 8 labels are valid.
    double ref_sum = 0.0;
    Index ref_count = 0;
    for (Index i = 0; i < labels_nelems; ++i)
    {
        std::int64_t const lab = labels_data[i];
        if (lab == ignore_index || lab < 0 || lab >= n_class)
        {
            continue;
        }
        ref_sum += static_cast<double>(logsumexp_data[i])
            - static_cast<double>(src_data[lab + i * n_class]);
        ++ref_count;
    }
    float const ref_mean = static_cast<float>(ref_sum / ref_count);
    float const ref_inv = 1.0f / static_cast<float>(ref_count);

    auto run = [&](bool tiled)
    {
        TensorGraph graph(tiled ? "mean_tiled" : "mean_untiled");
        nntile::TensorRef lse = graph.data(labels_shape, DataType::FP32);
        nntile::TensorRef src = graph.data(src_shape, DataType::FP32);
        nntile::TensorRef labels = graph.data(labels_shape, DataType::INT64);
        nntile::TensorRef val = graph.data({}, DataType::FP32);
        nntile::TensorRef count = graph.data({}, DataType::INT64);
        nntile::TensorRef inv = graph.data({}, DataType::FP32);
        gt::total_sum_accum(alpha, lse, src, labels, val, ignore_index,
            count, inv, true);
        if(tiled)
        {
            auto *class_axis = src->axis(src->ndim() - 1);
            for(auto *ag : graph.axis_groups())
            {
                ag->set_tiling(ag == class_axis
                    ? ag->extent
                    : (ag->extent + 1) / 2);
            }
        }
        TileGraph tile_graph = TileGraph::from_tensor_graph(graph);
        Runtime runtime(tile_graph);
        runtime.compile();
        runtime.bind_data(lse, logsumexp_data);
        runtime.bind_data(src, src_data);
        runtime.bind_data(labels, labels_data);
        runtime.bind_data(val, val_data);
        runtime.bind_data(count, std::vector<std::int64_t>{0});
        runtime.bind_data(inv, std::vector<float>{0.0f});
        runtime.execute();
        runtime.wait();
        auto got_val = runtime.get_output<float>(val);
        auto got_count = runtime.get_output<std::int64_t>(count);
        auto got_inv = runtime.get_output<float>(inv);
        REQUIRE(got_count.size() == 1);
        REQUIRE(got_inv.size() == 1);
        REQUIRE(got_count[0] == ref_count);
        REQUIRE(got_inv[0] == Catch::Approx(ref_inv));
        REQUIRE(got_val[0] == Catch::Approx(ref_mean).epsilon(1e-5));
    };

    run(false);
    run(true);
}
