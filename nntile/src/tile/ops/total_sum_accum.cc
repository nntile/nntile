#include <nntile/common.hh>
/*! @copyright (c) 2022-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *                 2023-2026    Artificial Intelligence Research Institute
 *                              (AIRI), Russia. All rights reserved.
 *
 * NNTile is software framework for fast training of big neural networks on
 * distributed-memory heterogeneous systems with GPU acceleration.
 *
 * @file nntile/src/tile_graph/total_sum_accum.cc
 * TileGraph total sum accum operation implementation.
 *
 * @version 2.0.0
 * */

#include "nntile/tile/ops/total_sum_accum.hh"
#include <stdexcept>
#include <nntile/base_types.hh>
#include <nntile/dtype.hh>
#include <nntile/core.hh>
#include <nntile/core/total_sum_accum.hh>
#include <nntile/nnhaul/ops/total_sum_accum.hh>

#include <nntile/runtime.hh>
namespace nntile::tile
{
namespace
{
template<typename T>
void run(
    Runtime& runtime,
    Scalar a,
    TileGraph::TileNode* lse,
    TileGraph::TileNode* s,
    TileGraph::TileNode* cl,
    TileGraph::TileNode* v,
    TileGraph::TileNode* c,
    TileGraph::TileNode* ic,
    Index ig,
    bool mean,
    bool finalize)
{
    nntile::core::total_sum_accum<T>(runtime.worker_hint(),
        a, runtime.get_tile<T>(lse), runtime.get_tile<T>(s),
        runtime.get_tile<nntile::int64_t>(cl), runtime.get_tile<nntile::fp32_t>(v),
        runtime.get_tile<nntile::int64_t>(c), runtime.get_tile<nntile::fp32_t>(ic),
        ig, mean, finalize);
}
} // namespace
void total_sum_accum(Scalar a, TileGraph::TileNode* lse, TileGraph::TileNode* src, TileGraph::TileNode* labels, TileGraph::TileNode* val, TileGraph::TileNode* count, TileGraph::TileNode* inv_count, Index ignore_index, bool mean, bool finalize)
{
    if(!val || !count || !inv_count)
        throw std::invalid_argument("total_sum_accum");
    if(!finalize && (!lse || !src || !labels))
        throw std::invalid_argument("total_sum_accum");
    TileGraph::TileNode *any = val;
    if(lse != nullptr && lse->graph() != any->graph()) throw std::invalid_argument("total_sum_accum");
    if(src != nullptr && src->graph() != any->graph()) throw std::invalid_argument("total_sum_accum");
    if(labels != nullptr && labels->graph() != any->graph()) throw std::invalid_argument("total_sum_accum");
    if(count->graph() != any->graph() || inv_count->graph() != any->graph())
        throw std::invalid_argument("total_sum_accum");
    if(val->ndim() != 0 || count->ndim() != 0 || inv_count->ndim() != 0)
        throw std::invalid_argument(
            "total_sum_accum: val, count and inv_count must be scalars");
    if(val->dtype() != DataType::FP32 || count->dtype() != DataType::INT64 || inv_count->dtype() != DataType::FP32)
        throw std::invalid_argument("total_sum_accum: count INT64, val/inv_count FP32");
    if(lse != nullptr && src != nullptr && lse->dtype() != src->dtype())
        throw std::invalid_argument("total_sum_accum");
    val->graph()->add_op(
        std::make_shared<TileTotalSumAccumOp>(a, lse, src, labels, val, count, inv_count, ignore_index, mean, finalize));
}
void TileTotalSumAccumOp::execute(Runtime& runtime) const
{
    if(finalize)
    {
        // No columns remain: submit a zero-output task that turns the
        // accumulated sum/count into the mean. The dummy typed handles are
        // never dereferenced because n_outputs is zero.
        auto &v = runtime.get_tile<fp32_t>(val);
        auto &c = runtime.get_tile<nntile::int64_t>(count);
        auto &ic = runtime.get_tile<fp32_t>(inv_count);
        nntile::nnhaul::total_sum_accum.submit<std::tuple<fp32_t>>(
            runtime.worker_hint(), alpha, 1, 0, ignore_index, mean, true,
            v, v, c, v, c, ic);
        return;
    }
    DataType dtype = runtime.get_dtype(src);
    switch(dtype)
    {
        case DataType::FP32:
            run<nntile::fp32_t>(runtime, alpha, logsumexp, src, class_labels, val, count, inv_count, ignore_index, mean, finalize);
            break;
        case DataType::FP32_FAST_TF32:
            run<nntile::fp32_fast_tf32_t>(runtime, alpha, logsumexp, src, class_labels, val, count, inv_count, ignore_index, mean, finalize);
            break;
        case DataType::FP32_FAST_FP16:
            run<nntile::fp32_fast_fp16_t>(runtime, alpha, logsumexp, src, class_labels, val, count, inv_count, ignore_index, mean, finalize);
            break;
        case DataType::FP32_FAST_BF16:
            run<nntile::fp32_fast_bf16_t>(runtime, alpha, logsumexp, src, class_labels, val, count, inv_count, ignore_index, mean, finalize);
            break;
        case DataType::FP64:
            run<nntile::fp64_t>(runtime, alpha, logsumexp, src, class_labels, val, count, inv_count, ignore_index, mean, finalize);
            break;
        case DataType::FP16:
            run<nntile::fp16_t>(runtime, alpha, logsumexp, src, class_labels, val, count, inv_count, ignore_index, mean, finalize);
            break;
        case DataType::BF16:
            run<nntile::bf16_t>(runtime, alpha, logsumexp, src, class_labels, val, count, inv_count, ignore_index, mean, finalize);
            break;
        case DataType::INT64:
        case DataType::BOOL:
            throw std::runtime_error("total_sum_accum");
        default:
            throw std::runtime_error("total_sum_accum");
    }
}
} // namespace nntile::tile
