/*! @copyright (c) 2022-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *                 2023-2026    Artificial Intelligence Research Institute
 *                              (AIRI), Russia. All rights reserved.
 *
 * NNTile is software framework for fast training of big neural networks on
 * distributed-memory heterogeneous systems with GPU acceleration.
 *
 * @file include/nntile/tensor/ops/total_sum_accum.hh
 * TensorGraph total_sum_accum operation
 *
 * @version 2.0.0
 * */

#pragma once

// NNTile headers
#include <nntile/base_types.hh>
#include <nntile/tensor/graph.hh>

namespace nntile
{
struct LoweringContext;
}

namespace nntile::tensor
{

//! Total sum accumulating: (alpha, logsumexp, src, class_labels, val, ignore_index)
struct TensorTotalSumAccumOp : TensorGraph::OpNode
{
    Scalar alpha;
    Index ignore_index;
    TensorGraph::TensorNode* logsumexp = nullptr;
    TensorGraph::TensorNode* src = nullptr;
    TensorGraph::TensorNode* class_labels = nullptr;
    TensorGraph::TensorNode* val = nullptr;
    TensorGraph::TensorNode* count = nullptr;
    TensorGraph::TensorNode* inv_count = nullptr;
    bool mean = false;

    TensorTotalSumAccumOp() = default;
    TensorTotalSumAccumOp(
        Scalar alpha_,
        TensorGraph::TensorNode* logsumexp_,
        TensorGraph::TensorNode* src_,
        TensorGraph::TensorNode* class_labels_,
        TensorGraph::TensorNode* val_,
        TensorGraph::TensorNode* count_,
        TensorGraph::TensorNode* inv_count_,
        Index ignore_index_,
        bool mean_)
        : alpha(alpha_), ignore_index(ignore_index_), mean(mean_)
        , logsumexp(logsumexp_), src(src_)
        , class_labels(class_labels_), val(val_)
        , count(count_), inv_count(inv_count_)
    {
        inputs_ = {logsumexp, src, class_labels, val, count, inv_count};
        outputs_ = {val, count, inv_count};
    }

    std::string op_name() const override { return "TOTAL_SUM_ACCUM"; }

    std::shared_ptr<TensorGraph::OpNode> clone() const override
    {
        return std::make_shared<TensorTotalSumAccumOp>(*this);
    }

    void lower_to_tile(const LoweringContext& ctx) const override;
};

void total_sum_accum(
    Scalar alpha,
    TensorGraph::TensorNode* logsumexp,
    TensorGraph::TensorNode* src,
    TensorGraph::TensorNode* class_labels,
    TensorGraph::TensorNode* val,
    Index ignore_index = -1,
    TensorGraph::TensorNode* count = nullptr,
    TensorGraph::TensorNode* inv_count = nullptr,
    bool mean = false);

} // namespace nntile::tensor
