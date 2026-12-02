#include <nntile/common.hh>
/*! @copyright (c) 2022-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *                 2023-2026    Artificial Intelligence Research Institute
 *                              (AIRI), Russia. All rights reserved.
 *
 * NNTile is software framework for fast training of big neural networks on
 * distributed-memory heterogeneous systems with GPU acceleration.
 *
 * @file nntile/src/tensor_graph/adamw_step.cc
 * TensorGraph adamw_step operation implementation.
 *
 * @version 2.0.0
 * */

#include "nntile/tensor/ops/adamw_step.hh"

#include <stdexcept>
#include <vector>

#include "nntile/base_types.hh"
#include "nntile/tensor.hh"
#include "nntile/tile/graph_ops.hh"
#include "nntile/tensor/tile_lowering_helpers.hh"
#include "nntile/tensor/ops/adamw_step.hh"

namespace nntile::tensor
{

void adamw_step(Index num_iter, Scalar beta_1, Scalar beta_2,
                Scalar eps, Scalar lr, Scalar weight_decay,
                TensorGraph::TensorNode* grad,
                TensorGraph::TensorNode* first_moment,
                TensorGraph::TensorNode* second_moment,
                TensorGraph::TensorNode* p)
{
    if(grad == nullptr || first_moment == nullptr ||
       second_moment == nullptr || p == nullptr)
    {
        throw std::invalid_argument("adamw_step: tensors must be non-null");
    }
    validate_distinct_operands("adamw_step",
        {{"grad", grad}, {"first_moment", first_moment},
         {"second_moment", second_moment}, {"p", p}});
    if(grad->graph() != first_moment->graph() ||
       first_moment->graph() != second_moment->graph() ||
       second_moment->graph() != p->graph())
    {
        throw std::invalid_argument(
            "adamw_step: tensors must belong to same graph");
    }
    if(grad->dtype() != first_moment->dtype() ||
       first_moment->dtype() != second_moment->dtype() ||
       second_moment->dtype() != p->dtype())
    {
        throw std::invalid_argument(
            "adamw_step: tensors must have same dtype");
    }
    validate_same_shape_and_merge(grad, first_moment, "adamw_step");
    validate_same_shape_and_merge(grad, second_moment, "adamw_step");
    validate_same_shape_and_merge(grad, p, "adamw_step");
    auto op = std::make_shared<TensorAdamwStepOp>(
        num_iter, beta_1, beta_2, eps, lr, weight_decay,
        grad, first_moment, second_moment, p);
    p->graph()->add_op(op);
}

void TensorAdamwStepOp::lower_to_tile(const LoweringContext& ctx) const
{
    const auto& m = ctx.tile_map;
    const auto& vg = tile_lower::tiles_of(m, grad);
    const auto& vm = tile_lower::tiles_of(m, first_moment);
    const auto& vv = tile_lower::tiles_of(m, second_moment);
    const auto& vp = tile_lower::tiles_of(m, p);
    if(vg.size() != vm.size() || vg.size() != vv.size() || vg.size() != vp.size())
    {
        throw std::runtime_error(
            "lower_to_tile ADAMW_STEP: tile count mismatch");
    }
    tile_lower::assert_same_elementwise_layout(grad, first_moment, "ADAMW_STEP");
    tile_lower::assert_same_elementwise_layout(grad, second_moment, "ADAMW_STEP");
    tile_lower::assert_same_elementwise_layout(grad, p, "ADAMW_STEP");
    const size_t n = vg.size();
    for(size_t i = 0; i < n; ++i)
    {
        tile::adamw_step(num_iter, beta_1, beta_2, eps, lr, weight_decay,
            vg[i], vm[i], vv[i], vp[i]);
    }
}

} // namespace nntile::tensor
