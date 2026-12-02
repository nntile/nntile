#include <nntile/common.hh>
/*! @copyright (c) 2022-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *                 2023-2026    Artificial Intelligence Research Institute
 *                              (AIRI), Russia. All rights reserved.
 *
 * NNTile is software framework for fast training of big neural networks on
 * distributed-memory heterogeneous systems with GPU acceleration.
 *
 * @file nntile/src/tensor_graph/total_sum_accum.cc
 * TensorGraph total_sum_accum operation implementation.
 *
 * @version 2.0.0
 * */

#include "nntile/tensor/ops/total_sum_accum.hh"

#include "nntile/tensor/ops/clear.hh"

#include <stdexcept>

#include "nntile/base_types.hh"
#include "nntile/dtype.hh"
#include "nntile/tensor.hh"
#include "nntile/tensor/tensor_graph_tiling.hh"
#include "nntile/tensor/tile_lowering_helpers.hh"
#include "nntile/tile/lowering_context.hh"
#include "nntile/tile/ops/total_sum_accum.hh"
#include "nntile/tensor/ops/total_sum_accum.hh"

#include "nntile/tensor/ops/clear.hh"

namespace nntile::tensor
{

void TensorTotalSumAccumOp::lower_to_tile(const LoweringContext& ctx) const
{
    // Match nntile::tensor::total_sum_accum_async (src/tensor/total_sum_accum.cc).
    const TensorAxisLayout* lay_l = ctx.tiling.find(class_labels);
    const TensorAxisLayout* lay_s = ctx.tiling.find(src);
    const TensorAxisLayout* lay_e = ctx.tiling.find(logsumexp);
    if(lay_l == nullptr || lay_s == nullptr || lay_e == nullptr)
    {
        throw std::runtime_error(
            "lower_to_tile TOTAL_SUM_ACCUM: missing tiling for class_labels, "
            "src, and/or logsumexp");
    }
    const auto& t_lse = tile_lower::tiles_of(ctx.tile_map, logsumexp);
    const auto& t_src = tile_lower::tiles_of(ctx.tile_map, src);
    const auto& t_lab = tile_lower::tiles_of(ctx.tile_map, class_labels);
    const auto& t_val = tile_lower::tiles_of(ctx.tile_map, val);
    const auto& t_cnt = tile_lower::tiles_of(ctx.tile_map, count);
    const auto& t_inv = tile_lower::tiles_of(ctx.tile_map, inv_count);
    if(t_val.size() != 1 || t_cnt.size() != 1 || t_inv.size() != 1)
    {
        throw std::runtime_error(
            "lower_to_tile TOTAL_SUM_ACCUM: val/count/inv_count must be "
            "single-tile");
    }
    std::vector<Index> src_coord;
    std::vector<Index> lab_coord(static_cast<size_t>(class_labels->ndim()));
    for(Index lin_s = 0; lin_s < lay_s->grid_volume(); ++lin_s)
    {
        lay_s->grid_coord_from_linear(lin_s, src_coord);
        for(Index j = 0; j < class_labels->ndim(); ++j)
        {
            lab_coord[static_cast<size_t>(j)] =
                src_coord[static_cast<size_t>(j)];
        }
        const Index lin_l = lay_l->grid_linear(lab_coord);
        tile::total_sum_accum(
            alpha,
            t_lse[static_cast<size_t>(lin_l)],
            t_src[static_cast<size_t>(lin_s)],
            t_lab[static_cast<size_t>(lin_l)],
            t_val[0],
            t_cnt[0],
            t_inv[0],
            ignore_index,
            mean,
            false);
    }
    // Every accumulate tile has added its columns; one finalize op turns
    // the sum and count into the mean (or writes inv_count = 1 for sum).
    // It shares val/count/inv_count buffers with all accumulate tiles, so
    // the engine serializes it after them.
    tile::total_sum_accum(
        alpha,
        nullptr,
        nullptr,
        nullptr,
        t_val[0],
        t_cnt[0],
        t_inv[0],
        ignore_index,
        mean,
        true);
}

void total_sum_accum(
    Scalar alpha,
    TensorGraph::TensorNode* logsumexp,
    TensorGraph::TensorNode* src,
    TensorGraph::TensorNode* class_labels,
    TensorGraph::TensorNode* val,
    Index ignore_index,
    TensorGraph::TensorNode* count,
    TensorGraph::TensorNode* inv_count,
    bool mean)
{
    if(logsumexp == nullptr || src == nullptr || class_labels == nullptr ||
       val == nullptr)
    {
        throw std::invalid_argument(
            "total_sum_accum: input tensors must be non-null");
    }
    // Validate every caller-supplied operand before creating a missing
    // optional, so a refused call leaves no orphan node behind.
    if(count != nullptr && inv_count != nullptr)
    {
        validate_distinct_operands("total_sum_accum",
            {{"logsumexp", logsumexp}, {"src", src},
             {"class_labels", class_labels}, {"val", val},
             {"count", count}, {"inv_count", inv_count}});
    }
    else if(count != nullptr)
    {
        validate_distinct_operands("total_sum_accum",
            {{"logsumexp", logsumexp}, {"src", src},
             {"class_labels", class_labels}, {"val", val},
             {"count", count}});
    }
    else if(inv_count != nullptr)
    {
        validate_distinct_operands("total_sum_accum",
            {{"logsumexp", logsumexp}, {"src", src},
             {"class_labels", class_labels}, {"val", val},
             {"inv_count", inv_count}});
    }
    else
    {
        validate_distinct_operands("total_sum_accum",
            {{"logsumexp", logsumexp}, {"src", src},
             {"class_labels", class_labels}, {"val", val}});
    }
    // Validate the caller-supplied operands before creating a missing
    // optional, so a refused call leaves no orphan node behind. The full
    // six-way alias check and the checks that include the created
    // ``count``/``inv_count`` still run after creation.
    if(logsumexp->graph() != src->graph() ||
       logsumexp->graph() != class_labels->graph() ||
       logsumexp->graph() != val->graph())
    {
        throw std::invalid_argument(
            "total_sum_accum: input tensors must belong to the same graph");
    }
    if(logsumexp->dtype() != src->dtype())
    {
        throw std::invalid_argument(
            "total_sum_accum: logsumexp and src must have the same dtype");
    }
    if(class_labels->dtype() != DataType::INT64)
    {
        throw std::invalid_argument(
            "total_sum_accum: class_labels must have INT64 dtype");
    }
    if(val->ndim() != 0)
    {
        throw std::invalid_argument(
            "total_sum_accum: val, count and inv_count must be scalars");
    }
    if(val->dtype() != DataType::FP32)
    {
        throw std::invalid_argument(
            "total_sum_accum: val and inv_count must have FP32 dtype");
    }
    // A supplied accumulator is checked here too, so a bad one cannot leave
    // the other, default-created accumulator orphaned.
    if(count != nullptr)
    {
        if(count->graph() != logsumexp->graph())
        {
            throw std::invalid_argument(
                "total_sum_accum: input tensors must belong to the same graph");
        }
        if(count->ndim() != 0)
        {
            throw std::invalid_argument(
                "total_sum_accum: val, count and inv_count must be scalars");
        }
        if(count->dtype() != DataType::INT64)
        {
            throw std::invalid_argument(
                "total_sum_accum: count must have INT64 dtype");
        }
    }
    if(inv_count != nullptr)
    {
        if(inv_count->graph() != logsumexp->graph())
        {
            throw std::invalid_argument(
                "total_sum_accum: input tensors must belong to the same graph");
        }
        if(inv_count->ndim() != 0)
        {
            throw std::invalid_argument(
                "total_sum_accum: val, count and inv_count must be scalars");
        }
        if(inv_count->dtype() != DataType::FP32)
        {
            throw std::invalid_argument(
                "total_sum_accum: val and inv_count must have FP32 dtype");
        }
    }
    validate_same_shape_and_merge(logsumexp, class_labels, "total_sum_accum");
    validate_logsumexp_shape_and_merge(src, logsumexp, "total_sum_accum");
    // Tests and sum-only callers need not pass the accumulation scalars;
    // create graph-private ones when omitted.
    if(count == nullptr)
    {
        count = logsumexp->graph()->emplace_data(
            {}, DataType::INT64)->set_name("count");
    }
    if(inv_count == nullptr)
    {
        inv_count = logsumexp->graph()->emplace_data(
            {}, DataType::FP32)->set_name("inv_count");
    }
    validate_distinct_operands("total_sum_accum",
        {{"logsumexp", logsumexp}, {"src", src},
         {"class_labels", class_labels}, {"val", val},
         {"count", count}, {"inv_count", inv_count}});
    if(logsumexp->graph() != count->graph() ||
       logsumexp->graph() != inv_count->graph())
    {
        throw std::invalid_argument(
            "total_sum_accum: input tensors must belong to the same graph");
    }
    if(count->ndim() != 0 || inv_count->ndim() != 0)
    {
        throw std::invalid_argument(
            "total_sum_accum: val, count and inv_count must be scalars");
    }
    if(inv_count->dtype() != DataType::FP32)
    {
        throw std::invalid_argument(
            "total_sum_accum: val and inv_count must have FP32 dtype");
    }
    if(count->dtype() != DataType::INT64)
    {
        throw std::invalid_argument(
            "total_sum_accum: count must have INT64 dtype");
    }

    // Both accumulators start at zero; earlier callers may also clear them,
    // which is harmless.
    clear(count);
    clear(inv_count);

    auto op = std::make_shared<TensorTotalSumAccumOp>(
        alpha, logsumexp, src, class_labels, val, count, inv_count,
        ignore_index, mean);
    logsumexp->graph()->add_op(op);
}

} // namespace nntile::tensor
