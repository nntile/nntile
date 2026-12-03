#include <nntile/common.hh>
/*! @copyright (c) 2022-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *                 2023-2026    Artificial Intelligence Research Institute
 *                              (AIRI), Russia. All rights reserved.
 *
 * NNTile is software framework for fast training of big neural networks on
 * distributed-memory heterogeneous systems with GPU acceleration.
 *
 * @file nntile/src/tensor_graph/sgd_step.cc
 * TensorGraph sgd_step operation implementation.
 *
 * @version 2.0.0
 * */

#include "nntile/tensor/ops/sgd_step.hh"

#include <stdexcept>
#include <vector>

#include "nntile/base_types.hh"
#include "nntile/tensor.hh"
#include "nntile/tile/graph_ops.hh"
#include "nntile/tensor/tile_lowering_helpers.hh"
#include "nntile/tensor/ops/sgd_step.hh"

namespace nntile::tensor
{



void sgd_step(Index num_iter, Scalar momentum, Scalar lr,
              Scalar weight_decay, Scalar dampening, bool nesterov,
              TensorGraph::TensorNode* grad,
              TensorGraph::TensorNode* velocity,
              TensorGraph::TensorNode* p)
{
    if(grad == nullptr || velocity == nullptr || p == nullptr)
        throw std::invalid_argument("sgd_step: tensors must be non-null");
    validate_distinct_operands("sgd_step",
        {{"grad", grad}, {"velocity", velocity}, {"p", p}});
    if(grad->graph() != velocity->graph() || velocity->graph() != p->graph())
        throw std::invalid_argument("sgd_step: tensors must belong to same graph");
    if(grad->dtype() != velocity->dtype() || velocity->dtype() != p->dtype())
        throw std::invalid_argument("sgd_step: tensors must have same dtype");
    validate_same_shape_and_merge(grad, velocity, "sgd_step");
    validate_same_shape_and_merge(grad, p, "sgd_step");
    auto op = std::make_shared<TensorSgdStepOp>(
        num_iter, momentum, lr, weight_decay, dampening, nesterov,
        grad, velocity, p);
    p->graph()->add_op(op);
}

void TensorSgdStepOp::lower_to_tile(const LoweringContext& ctx) const
{
    const auto& m = ctx.tile_map;
    const auto& vg = tile_lower::tiles_of(m, grad);
    const auto& vv = tile_lower::tiles_of(m, velocity);
    const auto& vp = tile_lower::tiles_of(m, p);
    if(vg.size() != vv.size() || vg.size() != vp.size())
    {
        throw std::runtime_error("lower_to_tile SGD_STEP: tile count mismatch");
    }
    tile_lower::assert_same_elementwise_layout(grad, velocity, "SGD_STEP");
    tile_lower::assert_same_elementwise_layout(grad, p, "SGD_STEP");
    const size_t n = vg.size();
    for(size_t i = 0; i < n; ++i)
    {
        tile::sgd_step(num_iter, momentum, lr, weight_decay, dampening,
            nesterov, vg[i], vv[i], vp[i]);
    }
}

} // namespace nntile::tensor
