/*! @copyright (c) 2022-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *                 2023-2026    Artificial Intelligence Research Institute
 *                              (AIRI), Russia. All rights reserved.
 *
 * NNTile is software framework for fast training of big neural networks on
 * distributed-memory heterogeneous systems with GPU acceleration.
 *
 * @file nntile/tests/tensor_graph/embedding.cc
 * Test TensorGraph embedding operation.
 *
 * @version 2.0.0
 * */

#include "nntile/tensor/ops/embedding.hh"

#include "context_fixture.hh"
#include "nntile/tensor.hh"
#include "nntile/tensor/axis_descriptor.hh"
#include "nntile/tile.hh"
#include "nntile/tensor/ops/embedding.hh"
#include "nntile/tensor.hh"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <catch2/generators/catch_generators_all.hpp>
#include <numeric>
#include <vector>

using namespace nntile;
using namespace nntile;
namespace gt = nntile::tensor;
using Catch::Matchers::ContainsSubstring;

namespace
{

constexpr float tolerance = 1e-5f;
constexpr int distr_rank_single = 0;

// embed_shape: index_shape + [vocab embed_dim] at the last axis (axis ==
// index.ndim)
std::vector<Index> embed_output_shape(const std::vector<Index> &index_shape,
    const std::vector<Index> &vocab_shape)
{
    std::vector<Index> embed_shape = index_shape;
    embed_shape.push_back(vocab_shape[1]);
    return embed_shape;
}

}

TEST_CASE("TensorGraph embedding structure", "[graph][tensor]")
{
    TensorGraph graph("test");

    nntile::TensorRef index = graph.data({5, 4}, DataType::INT64);
    index->set_name("index");
    nntile::TensorRef vocab = graph.data({10, 100});
    vocab->set_name("vocab");
    nntile::TensorRef embed = graph.data({5, 4, 100});
    embed->set_name("embed");

    gt::embedding(index, vocab, embed, 2);

    REQUIRE(graph.num_data() == 3);
    REQUIRE(graph.num_ops() == 1);

    const auto &ops = graph.ops();
    REQUIRE(ops[0]->op_name() == "EMBEDDING");
    REQUIRE(ops[0]->inputs().size() == 2);
    REQUIRE(ops[0]->outputs().size() == 1);
    REQUIRE(ops[0]->outputs()[0] == embed);
}

TEST_CASE("TensorGraph embedding rejects aliased operands", "[graph][tensor]")
{
    TensorGraph graph("test");
    nntile::TensorRef index = graph.data({4}, DataType::INT64);
    index->set_name("index");
    nntile::TensorRef vocab = graph.data({10, 100});
    vocab->set_name("vocab");
    nntile::TensorRef embed = graph.data({4, 100});
    embed->set_name("embed");

    auto embedding = [](TensorGraph::TensorNode *i,
                        TensorGraph::TensorNode *v,
                        TensorGraph::TensorNode *e)
    {
        gt::embedding(i, v, e, 1);
    };

    REQUIRE_THROWS_WITH(embedding(index, index, embed),
        ContainsSubstring("must be distinct tensors"));
    REQUIRE_THROWS_WITH(embedding(index, vocab, index),
        ContainsSubstring("must be distinct tensors"));
    REQUIRE_THROWS_WITH(embedding(index, vocab, vocab),
        ContainsSubstring("must be distinct tensors"));
    // The output-creating overload must refuse before it
    // allocates the output node.
    REQUIRE_THROWS_WITH(gt::embedding(index, index, 1),
        ContainsSubstring("must be distinct tensors"));
    REQUIRE(graph.num_data() == 3);
    REQUIRE(graph.num_ops() == 0);
}

TEST_CASE("TensorGraph embedding rejects null tensors", "[graph][tensor]")
{
    TensorGraph graph("test");
    nntile::TensorRef index = graph.data({5, 4}, DataType::INT64);
    index->set_name("index");
    nntile::TensorRef vocab = graph.data({10, 100});
    vocab->set_name("vocab");
    nntile::TensorRef embed = graph.data({5, 4, 100});
    embed->set_name("embed");

    REQUIRE_THROWS_AS(
        gt::embedding(nullptr, vocab, embed, 2), std::invalid_argument);
    REQUIRE_THROWS_AS(
        gt::embedding(index, nullptr, embed, 2), std::invalid_argument);
    REQUIRE_THROWS_AS(
        gt::embedding(index, vocab, nullptr, 2), std::invalid_argument);
}

TEST_CASE("TensorGraph embedding with output_name", "[graph][tensor]")
{
    TensorGraph graph("test");
    nntile::TensorRef index = graph.data({5, 4}, DataType::INT64);
    index->set_name("index");
    nntile::TensorRef vocab = graph.data({10, 100});
    vocab->set_name("vocab");

    nntile::TensorRef embed = nntile::TensorRef::adopt(gt::embedding(index, vocab, 2));
    embed->set_name("embed");

    REQUIRE(embed != nullptr);
    // C-order vocab: [num_embeddings, embed_dim]; embed.shape[axis] ==
    // vocab.shape[1]
    REQUIRE(embed->shape() == std::vector<Index>{5, 4, 100});
    REQUIRE(graph.num_data() == 3);
    REQUIRE(graph.num_ops() == 1);
}

TEST_CASE_METHOD(nntile::test::ContextFixture,
    "TensorGraph embedding tiled matches untiled",
    "[graph][tensor]")
{
    const auto [index_shape, vocab_shape, axis] = GENERATE(
        std::tuple{
            std::vector<Index>{5, 4}, std::vector<Index>{10, 100}, Index(2)},
        std::tuple{
            std::vector<Index>{3}, std::vector<Index>{8, 50}, Index(1)});

    const Index index_nelems = std::accumulate(
        index_shape.begin(), index_shape.end(), Index(1), std::multiplies<>());
    const Index vocab_nelems = std::accumulate(
        vocab_shape.begin(), vocab_shape.end(), Index(1), std::multiplies<>());

    std::vector<std::int64_t> index_data(index_nelems);
    std::vector<float> vocab_data(vocab_nelems);
    for (Index i = 0; i < index_nelems; ++i)
    {
        index_data[i] = static_cast<std::int64_t>(i % vocab_shape[0]);
    }
    for (Index i = 0; i < vocab_nelems; ++i)
    {
        vocab_data[i] = 0.1f * static_cast<float>(i % 7);
    }

    // --- Untiled run ---
    std::vector<float> untiled_result;
    {
        TensorGraph graph("embedding_untiled");
        nntile::TensorRef index_node = graph.data(index_shape, DataType::INT64);
    index_node->set_name("index");
        nntile::TensorRef vocab_node = graph.data(vocab_shape, DataType::FP32);
    vocab_node->set_name("vocab");

        nntile::TensorRef embed_node = nntile::TensorRef::adopt(gt::embedding(index_node, vocab_node, axis));
    embed_node->set_name("embed");

        TileGraph tile_graph = TileGraph::from_tensor_graph(graph);

        Runtime runtime(tile_graph);
        runtime.compile();

        runtime.bind_data(index_node, index_data);
        runtime.bind_data(vocab_node, vocab_data);
        runtime.execute();
        runtime.wait();

        untiled_result = runtime.get_output<float>(embed_node);
    }

    // --- Tiled run ---
    std::vector<float> tiled_result;
    {
        TensorGraph graph("embedding_tiled");
        nntile::TensorRef index_node = graph.data(index_shape, DataType::INT64);
    index_node->set_name("index");
        nntile::TensorRef vocab_node = graph.data(vocab_shape, DataType::FP32);
    vocab_node->set_name("vocab");

        nntile::TensorRef embed_node = nntile::TensorRef::adopt(gt::embedding(index_node, vocab_node, axis));
    embed_node->set_name("embed");
        auto *embed_dim_axis = vocab_node->axis(1);
        auto *num_embeddings_axis = vocab_node->axis(0);
        for (auto *ag : graph.axis_groups())
        {
            if (ag == embed_dim_axis || ag == num_embeddings_axis)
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

        runtime.bind_data(index_node, index_data);
        runtime.bind_data(vocab_node, vocab_data);
        runtime.execute();
        runtime.wait();

        tiled_result = runtime.get_output<float>(embed_node);
    }

    // --- Compare ---
    constexpr float tol = 1e-5f;
    REQUIRE(tiled_result.size() == untiled_result.size());
    for (size_t i = 0; i < tiled_result.size(); ++i)
    {
        REQUIRE(std::abs(tiled_result[i] - untiled_result[i]) < tol);
    }
}
