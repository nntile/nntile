#include <nntile/common.hh>
/*! @copyright (c) 2022-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *                 2023-2026    Artificial Intelligence Research Institute
 *                              (AIRI), Russia. All rights reserved.
 *
 * NNTile is software framework for fast training of big neural networks on
 * distributed-memory heterogeneous systems with GPU acceleration.
 *
 * @file nntile/src/tensor_graph/rope.cc
 * TensorGraph rope operation implementation.
 *
 * @version 2.0.0
 * */

#include "nntile/tensor/ops/rope.hh"

#include "nntile/dtype.hh"
#include "nntile/tensor.hh"
#include "nntile/tensor/tensor_graph_tiling.hh"
#include "nntile/tensor/tile_lowering_helpers.hh"
#include "nntile/tile/lowering_context.hh"
#include "nntile/tile/ops/rope.hh"
#include "nntile/tensor/ops/rope.hh"

#include <stdexcept>
#include <utility>

namespace nntile::tensor
{

namespace
{

//! Graph axis (0 = outermost) -> storage axis (0 = innermost).
inline Index graph_axis_to_storage(Index graph_axis, Index ndim)
{
    return ndim - 1 - graph_axis;
}

//! Storage axis -> graph axis.
inline Index storage_axis_to_graph(Index storage_axis, Index ndim)
{
    return ndim - 1 - storage_axis;
}

} // anonymous namespace

TensorGraph::TensorNode *rope(TensorGraph::TensorNode *sin,
    TensorGraph::TensorNode *cos,
    TensorGraph::TensorNode *src)
{
    if (sin == nullptr || cos == nullptr || src == nullptr)
    {
        throw std::invalid_argument("rope: input tensors must be non-null");
    }
    validate_distinct_operands("rope",
        {{"sin", sin}, {"cos", cos}, {"src", src}});
    if (sin->graph() != cos->graph() || sin->graph() != src->graph())
    {
        throw std::invalid_argument(
            "rope: input tensors must belong to the same graph");
    }
    if (sin->dtype() != cos->dtype() || sin->dtype() != src->dtype())
    {
        throw std::invalid_argument(
            "rope: input tensors must have the same dtype");
    }

    TensorGraph::TensorNode *dst =
        src->graph()->emplace_data(src->shape(), src->dtype());
    dst->set_axes(src->axes());

    rope(sin, cos, src, dst);

    return dst;
}

void rope(TensorGraph::TensorNode *sin,
    TensorGraph::TensorNode *cos,
    TensorGraph::TensorNode *src,
    TensorGraph::TensorNode *dst)
{
    if (sin == nullptr || cos == nullptr || src == nullptr || dst == nullptr)
    {
        throw std::invalid_argument("rope: input tensors must be non-null");
    }
    validate_distinct_operands("rope",
        {{"sin", sin}, {"cos", cos}, {"src", src}, {"dst", dst}});
    if (sin->graph() != cos->graph() || sin->graph() != src->graph() ||
        sin->graph() != dst->graph())
    {
        throw std::invalid_argument(
            "rope: input tensors must belong to the same graph");
    }
    if (sin->dtype() != cos->dtype() || sin->dtype() != src->dtype() ||
        sin->dtype() != dst->dtype())
    {
        throw std::invalid_argument(
            "rope: input tensors must have the same dtype");
    }
    validate_same_shape_and_merge(src, dst, "rope");

    auto op = std::make_shared<TensorRopeOp>(sin, cos, src, dst);
    src->graph()->add_op(op);
}

void TensorRopeOp::lower_to_tile(const LoweringContext &ctx) const
{
    // Match nntile::tensor::rope_async (src/tensor/rope.cc).
    tile_lower::assert_same_elementwise_layout(src, dst, "ROPE src/dst");

    const TensorAxisLayout *lay_src = ctx.tiling.find(src);
    const TensorAxisLayout *lay_sin = ctx.tiling.find(sin);
    if (lay_src == nullptr || lay_sin == nullptr)
    {
        throw std::runtime_error(
            "lower_to_tile ROPE: missing tiling for src and/or sin");
    }

    const auto &tiles_sin = tile_lower::tiles_of(ctx.tile_map, sin);
    const auto &tiles_cos = tile_lower::tiles_of(ctx.tile_map, cos);
    const auto &tiles_src = tile_lower::tiles_of(ctx.tile_map, src);
    const auto &tiles_dst = tile_lower::tiles_of(ctx.tile_map, dst);

    const Index sin_ndim = sin->ndim();
    const Index src_ndim = src->ndim();
    std::vector<Index> src_coord;
    std::vector<Index> sincos_coord(static_cast<size_t>(sin_ndim));

    for (Index lin = 0; lin < lay_src->grid_volume(); ++lin)
    {
        lay_src->grid_coord_from_linear(lin, src_coord);
        for (Index d = 0; d < sin_ndim; ++d)
        {
            const Index g = storage_axis_to_graph(d, sin_ndim);
            const Index src_s = graph_axis_to_storage(g, src_ndim);
            sincos_coord[static_cast<size_t>(d)] =
                src_coord[static_cast<size_t>(src_s)];
        }
        const Index j = lay_sin->grid_linear(sincos_coord);
        tile::rope(tiles_sin[static_cast<size_t>(j)],
            tiles_cos[static_cast<size_t>(j)],
            tiles_src[static_cast<size_t>(lin)],
            tiles_dst[static_cast<size_t>(lin)]);
    }
}

} // namespace nntile::tensor
