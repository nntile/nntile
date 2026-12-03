#include <nntile/common.hh>
/*! @copyright (c) 2022-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *                 2023-2026    Artificial Intelligence Research Institute
 *                              (AIRI), Russia. All rights reserved.
 *
 * NNTile is software framework for fast training of big neural networks on
 * distributed-memory heterogeneous systems with GPU acceleration.
 *
 * @file nntile/src/tensor_graph/embedding_backward.cc
 * TensorGraph embedding_backward operation implementation.
 *
 * @version 2.0.0
 * */

#include "nntile/tensor/ops/embedding_backward.hh"

#include <stdexcept>
#include <vector>

#include "nntile/tensor.hh"
#include "nntile/tensor/tensor_graph_tiling.hh"
#include "nntile/tensor/tile_lowering_helpers.hh"
#include "nntile/tile/ops/embedding_backward.hh"
#include "nntile/tile/lowering_context.hh"
#include "nntile/tensor/ops/embedding_backward.hh"
#include "nntile/core/traits.hh"

namespace nntile::tensor
{

namespace
{

Index uniform_tile_extent_along(
    const nntile::TensorAxisLayout& lay, Index dim, const char* op)
{
    const auto& gs = lay.grid_shape();
    if(dim < 0 || dim >= static_cast<Index>(gs.size()))
    {
        throw std::runtime_error(std::string("lower_to_tile ") + op +
            ": uniform_tile_extent_along: bad dim");
    }
    Index first = -1;
    std::vector<Index> coord(gs.size(), 0);
    for(Index lin = 0; lin < lay.grid_volume(); ++lin)
    {
        lay.grid_coord_from_linear(lin, coord);
        const Index ext = lay.tile_shape_at(coord)[static_cast<size_t>(dim)];
        if(first < 0)
        {
            first = ext;
        }
        else if(ext != first)
        {
            throw std::runtime_error(std::string("lower_to_tile ") + op +
                ": non-uniform tile extent along embedding/vocab axis");
        }
    }
    return first;
}

} // namespace

void embedding_backward(TensorGraph::TensorNode* index,
                        TensorGraph::TensorNode* embed,
                        TensorGraph::TensorNode* vocab,
                        Index axis,
                        Scalar alpha,
                        Scalar beta,
                        int redux)
{
    if(index == nullptr || embed == nullptr || vocab == nullptr)
        throw std::invalid_argument("embedding_backward: tensors must be non-null");
    validate_distinct_operands("embedding_backward",
        {{"index", index}, {"embed", embed}, {"vocab", vocab}});
    if(index->graph() != embed->graph() || embed->graph() != vocab->graph())
        throw std::invalid_argument("embedding_backward: tensors must belong to same graph");
    if(index->dtype() != DataType::INT64)
        throw std::invalid_argument("embedding_backward: index must have INT64 dtype");
    if(embed->dtype() != vocab->dtype())
        throw std::invalid_argument("embedding_backward: embed and vocab must have same dtype");
    if(beta != Scalar{0.0} && beta != Scalar{1.0})
        throw std::invalid_argument("embedding_backward: beta must be 0.0 or 1.0");
    validate_embedding_shape_and_merge(embed, index, vocab,
                                      "embedding_backward");

    auto op = std::make_shared<TensorEmbeddingBackwardOp>(
        index, embed, vocab, axis, alpha, beta, redux);
    vocab->graph()->add_op(op);
}

void TensorEmbeddingBackwardOp::lower_to_tile(const LoweringContext& ctx) const
{
    const TensorAxisLayout* lay_e = ctx.tiling.find(embed);
    const TensorAxisLayout* lay_i = ctx.tiling.find(index);
    const TensorAxisLayout* lay_v = ctx.tiling.find(vocab);
    if(lay_e == nullptr || lay_i == nullptr || lay_v == nullptr)
    {
        throw std::runtime_error(
            "lower_to_tile EMBEDDING_BACKWARD: missing tiling for "
            "index/embed/vocab");
    }

    // Random scatter into vocab rows: cannot tile across vocab_size (axis 0).
    if(lay_v->grid_shape().empty() || lay_v->grid_shape()[0] != 1)
    {
        throw std::runtime_error(
            "lower_to_tile EMBEDDING_BACKWARD: tiling across vocab_size "
            "(vocab axis 0) is not supported");
    }

    const Index vocab_b1 =
        uniform_tile_extent_along(*lay_v, 1, "EMBEDDING_BACKWARD");
    const Index embed_axis_bs =
        uniform_tile_extent_along(*lay_e, axis, "EMBEDDING_BACKWARD");
    if(embed_axis_bs % vocab_b1 != 0)
    {
        throw std::runtime_error(
            "lower_to_tile EMBEDDING_BACKWARD: embed tile extent along axis "
            "must be divisible by vocab tile extent along dim 1");
    }

    const auto& tiles_i = tile_lower::tiles_of(ctx.tile_map, index);
    const auto& tiles_v = tile_lower::tiles_of(ctx.tile_map, vocab);
    const auto& tiles_e = tile_lower::tiles_of(ctx.tile_map, embed);

    if(static_cast<Index>(tiles_e.size()) != lay_e->grid_volume())
    {
        throw std::runtime_error(
            "lower_to_tile EMBEDDING_BACKWARD: embed tile count mismatch");
    }

    const Index g1_vocab =
        lay_v->grid_shape().size() > 1 ? lay_v->grid_shape()[1] : 1;

    // beta=0: first tile op on each vocab tile overwrites (kernel clear);
    // later ops on the same tile accumulate.
    std::vector<char> vocab_written(static_cast<size_t>(lay_v->grid_volume()),
            0);

    std::vector<Index> embed_coord;
    std::vector<Index> index_coord;

    for(Index lin_e = 0; lin_e < lay_e->grid_volume(); ++lin_e)
    {
        lay_e->grid_coord_from_linear(lin_e, embed_coord);

        index_coord.resize(static_cast<size_t>(index->ndim()));
        for(Index j = 0; j < axis; ++j)
        {
            index_coord[static_cast<size_t>(j)] = embed_coord[static_cast<size_t>(j)];
        }
        for(Index j = axis; j < index->ndim(); ++j)
        {
            index_coord[static_cast<size_t>(j)] =
                embed_coord[static_cast<size_t>(j + 1)];
        }
        const Index lin_i = lay_i->grid_linear(index_coord);
        TileGraph::TileNode* index_tile =
            tiles_i[static_cast<size_t>(lin_i)];

        Index axis_lo = 0, axis_hi = 0;
        lay_e->tile_axis_global_range(embed_coord, axis, axis_lo, axis_hi);
        const Index vocab_tile1_start = axis_lo / vocab_b1;

        const auto embed_ts = lay_e->tile_shape_at(embed_coord);
        const Index k_axis = embed_ts[static_cast<size_t>(axis)];
        const Index vocab_span = (k_axis - 1) / vocab_b1 + 1;

        nntile::core::TileTraits embed_traits(embed_ts);
        const Index m =
            embed_traits.matrix_shape[static_cast<size_t>(axis) + 1][1];
        const Index n = embed_traits.matrix_shape[static_cast<size_t>(axis)][0];
        const Index k = embed_traits.shape[axis];

        // vocab axis 0 is untiled (single tile at tv0=0).
        constexpr Index tv0 = 0;
        for(Index tv1 = vocab_tile1_start;
            tv1 < vocab_tile1_start + vocab_span && tv1 < g1_vocab;
            ++tv1)
        {
            std::vector<Index> vocab_coord = {tv0, tv1};
            const Index lin_v = lay_v->grid_linear(vocab_coord);
            TileGraph::TileNode* vocab_tile =
                tiles_v[static_cast<size_t>(lin_v)];
            const auto vocab_ts = lay_v->tile_shape_at(vocab_coord);
            nntile::core::TileTraits vocab_traits(vocab_ts);

            const Index k_start = (tv1 - vocab_tile1_start) * vocab_b1;
            const Index k_size = vocab_traits.shape[1];
            Scalar tile_beta = beta;
            if(beta == Scalar{0.0})
            {
                if(vocab_written[static_cast<size_t>(lin_v)] == 0)
                {
                    tile_beta = Scalar{0.0};
                    vocab_written[static_cast<size_t>(lin_v)] = 1;
                }
                else
                {
                    tile_beta = Scalar{1.0};
                }
            }
            tile::embedding_backward(
                m,
                n,
                k,
                k_start,
                k_size,
                alpha,
                tile_beta,
                index_tile,
                tiles_e[static_cast<size_t>(lin_e)],
                vocab_tile,
                redux);
        }
    }
}

} // namespace nntile::tensor
