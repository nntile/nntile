/*! @copyright (c) 2022-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *                 2023-2026    Artificial Intelligence Research Institute
 *                              (AIRI), Russia. All rights reserved.
 *
 * NNTile is software framework for fast training of big neural networks on
 * distributed-memory heterogeneous systems with GPU acceleration.
 *
 * @file include/nntile/tile/ops/total_sum_accum.hh
 * TileGraph total_sum_accum operation
 *
 * @version 2.0.0
 * */

#pragma once

// NNTile headers
#include <nntile/base_types.hh>
#include <nntile/tile/graph.hh>

namespace nntile::tile
{

//! Total sum accumulating: (alpha, logsumexp, src, class_labels, val, ignore_index)
struct TileTotalSumAccumOp : TileGraph::OpNode
{
    Scalar alpha = 0;
    Index ignore_index = 0;
    TileGraph::TileNode* logsumexp = nullptr;
    TileGraph::TileNode* src = nullptr;
    TileGraph::TileNode* class_labels = nullptr;
    TileGraph::TileNode* val = nullptr; // FP32
    TileGraph::TileNode* count = nullptr; // INT64, valid-label accumulator
    TileGraph::TileNode* inv_count = nullptr; // FP32, 1/count
    bool mean = false;
    bool finalize = false;
    TileTotalSumAccumOp() = default;
    TileTotalSumAccumOp(Scalar a, TileGraph::TileNode* l, TileGraph::TileNode* s, TileGraph::TileNode* cl, TileGraph::TileNode* v, TileGraph::TileNode* c, TileGraph::TileNode* ic, Index ig, bool m, bool f) : alpha(a), ignore_index(ig), logsumexp(l), src(s), class_labels(cl), val(v), count(c), inv_count(ic), mean(m), finalize(f)
    {
        if(finalize)
        {
            // inv_count is produced here; naming it as an input would
            // claim an upstream producer that does not exist.
            inputs_ = {val, count};
            outputs_ = {val, inv_count};
        }
        else
        {
            inputs_ = {logsumexp, src, class_labels, val, count, inv_count};
            outputs_ = {val, count};
        }
    }
    std::string op_name() const override { return "TILE_TOTAL_SUM_ACCUM"; }
    void execute(Runtime& runtime) const override;
    std::shared_ptr<TileGraph::OpNode> clone() const override
    {
        return std::make_shared<TileTotalSumAccumOp>(*this);
    }
};
void total_sum_accum(Scalar a, TileGraph::TileNode* lse, TileGraph::TileNode* src, TileGraph::TileNode* labels, TileGraph::TileNode* val, TileGraph::TileNode* count, TileGraph::TileNode* inv_count, Index ignore_index, bool mean, bool finalize);
} // namespace nntile::tile
