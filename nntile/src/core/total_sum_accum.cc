/*! @copyright (c) 2022-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *                 2023-2026    Artificial Intelligence Research Institute
 *                              (AIRI), Russia. All rights reserved.
 *
 * NNTile is software framework for fast training of big neural networks on
 * distributed-memory heterogeneous systems with GPU acceleration.
 *
 * @file src/core/total_sum_accum.cc
 * Total sum accumulating for Tile<T>
 *
 * @version 2.0.0
 * */

#include "nntile/core/total_sum_accum.hh"
#include "nntile/nnhaul/ops/total_sum_accum.hh"
#include "nntile/nnhaul/sync_defer.hh"

namespace nntile::core
{

template<typename T>
void total_sum_accum_async(int worker_hint, Scalar alpha, const Tile<T> &logsumexp,
        const Tile<T> &src, const Tile<int64_t> &labels,
        const Tile<fp32_t> &val, const Tile<int64_t> &count,
        const Tile<fp32_t> &inv_count, Index ignore_index, bool mean,
        bool finalize)
// TODO - add description
{
    // Check dimensions
    if(logsumexp.ndim != labels.ndim)
    {
        throw std::runtime_error("logsumexp.ndim != labels.ndim");
    }
    if(logsumexp.ndim != src.ndim-1)
    {
        throw std::runtime_error("logsumexp.ndim != src.ndim-1");
    }
    if(val.ndim != 0)
    {
        throw std::runtime_error("val.ndim != 0");
    }
    // Check shapes (C-order: class is the trailing dimension of src)
    for(Index i = 0; i < labels.ndim; ++i)
    {
        if(logsumexp.shape[i] != labels.shape[i])
        {
            throw std::runtime_error("logsumexp.shape[i] != labels.shape[i]");
        }
        if(labels.shape[i] != src.shape[i])
        {
            throw std::runtime_error("labels.shape[i] != src.shape[i]");
        }
    }
    if(val.ndim != 0 || count.ndim != 0 || inv_count.ndim != 0)
    {
        throw std::runtime_error(
            "total_sum_accum: val/count/inv_count must be scalars");
    }
    // finalize-only submissions carry no columns: the nnhaul body divides
    // the accumulated sum by the count gathered by the earlier tiles.
    const Index n_labels = src.shape[src.ndim - 1];
    const Index n_outputs = finalize ? 0 : logsumexp.nelems;
    nnhaul::total_sum_accum.submit<std::tuple<T>>(worker_hint, alpha,
            n_labels, n_outputs, ignore_index, mean, finalize,
            logsumexp, src, labels, val, count, inv_count);
}

//! Tile-wise max and sum of exponents along single given axis
template<typename T>
void total_sum_accum(int worker_hint, Scalar alpha, const Tile<T> &logsumexp,
        const Tile<T> &src, const Tile<int64_t> &class_labels,
        const Tile<fp32_t> &val, const Tile<int64_t> &count,
        const Tile<fp32_t> &inv_count, Index ignore_index, bool mean,
        bool finalize)
{
    total_sum_accum_async<T>(worker_hint, alpha, logsumexp, src,
        class_labels, val, count, inv_count, ignore_index, mean, finalize);
    nntile::nnhaul_task_wait_for_all_unless_deferred();
}

// Explicit instantiation
template
void total_sum_accum_async<fp32_t>(int worker_hint, Scalar alpha, const Tile<fp32_t> &logsumexp,
        const Tile<fp32_t> &src, const Tile<int64_t> &class_labels,
        const Tile<fp32_t> &val, const Tile<int64_t> &count,
        const Tile<fp32_t> &inv_count, Index ignore_index, bool mean,
        bool finalize);

template
void total_sum_accum_async<fp32_fast_tf32_t>(int worker_hint, Scalar alpha,
        const Tile<fp32_fast_tf32_t> &logsumexp,
        const Tile<fp32_fast_tf32_t> &src, const Tile<int64_t> &class_labels,
        const Tile<fp32_t> &val, const Tile<int64_t> &count,
        const Tile<fp32_t> &inv_count, Index ignore_index, bool mean,
        bool finalize);

template
void total_sum_accum_async<fp32_fast_fp16_t>(int worker_hint, Scalar alpha,
        const Tile<fp32_fast_fp16_t> &logsumexp,
        const Tile<fp32_fast_fp16_t> &src, const Tile<int64_t> &class_labels,
        const Tile<fp32_t> &val, const Tile<int64_t> &count,
        const Tile<fp32_t> &inv_count, Index ignore_index, bool mean,
        bool finalize);

template
void total_sum_accum_async<fp32_fast_bf16_t>(int worker_hint, Scalar alpha,
        const Tile<fp32_fast_bf16_t> &logsumexp,
        const Tile<fp32_fast_bf16_t> &src, const Tile<int64_t> &class_labels,
        const Tile<fp32_t> &val, const Tile<int64_t> &count,
        const Tile<fp32_t> &inv_count, Index ignore_index, bool mean,
        bool finalize);

template
void total_sum_accum_async<fp64_t>(int worker_hint, Scalar alpha, const Tile<fp64_t> &logsumexp,
        const Tile<fp64_t> &src, const Tile<int64_t> &class_labels,
        const Tile<fp32_t> &val, const Tile<int64_t> &count,
        const Tile<fp32_t> &inv_count, Index ignore_index, bool mean,
        bool finalize);

template
void total_sum_accum_async<bf16_t>(int worker_hint, Scalar alpha, const Tile<bf16_t> &logsumexp,
        const Tile<bf16_t> &src, const Tile<int64_t> &class_labels,
        const Tile<fp32_t> &val, const Tile<int64_t> &count,
        const Tile<fp32_t> &inv_count, Index ignore_index, bool mean,
        bool finalize);

template
void total_sum_accum_async<fp16_t>(int worker_hint, Scalar alpha, const Tile<fp16_t> &logsumexp,
        const Tile<fp16_t> &src, const Tile<int64_t> &class_labels,
        const Tile<fp32_t> &val, const Tile<int64_t> &count,
        const Tile<fp32_t> &inv_count, Index ignore_index, bool mean,
        bool finalize);

// Explicit instantiation
template
void total_sum_accum<fp32_t>(int worker_hint, Scalar alpha, const Tile<fp32_t> &logsumexp,
        const Tile<fp32_t> &src, const Tile<int64_t> &class_labels,
        const Tile<fp32_t> &val, const Tile<int64_t> &count,
        const Tile<fp32_t> &inv_count, Index ignore_index, bool mean,
        bool finalize);

template
void total_sum_accum<fp32_fast_tf32_t>(int worker_hint, Scalar alpha,
        const Tile<fp32_fast_tf32_t> &logsumexp,
        const Tile<fp32_fast_tf32_t> &src, const Tile<int64_t> &class_labels,
        const Tile<fp32_t> &val, const Tile<int64_t> &count,
        const Tile<fp32_t> &inv_count, Index ignore_index, bool mean,
        bool finalize);

template
void total_sum_accum<fp32_fast_fp16_t>(int worker_hint, Scalar alpha,
        const Tile<fp32_fast_fp16_t> &logsumexp,
        const Tile<fp32_fast_fp16_t> &src, const Tile<int64_t> &class_labels,
        const Tile<fp32_t> &val, const Tile<int64_t> &count,
        const Tile<fp32_t> &inv_count, Index ignore_index, bool mean,
        bool finalize);

template
void total_sum_accum<fp32_fast_bf16_t>(int worker_hint, Scalar alpha,
        const Tile<fp32_fast_bf16_t> &logsumexp,
        const Tile<fp32_fast_bf16_t> &src, const Tile<int64_t> &class_labels,
        const Tile<fp32_t> &val, const Tile<int64_t> &count,
        const Tile<fp32_t> &inv_count, Index ignore_index, bool mean,
        bool finalize);

template
void total_sum_accum<fp64_t>(int worker_hint, Scalar alpha, const Tile<fp64_t> &logsumexp,
        const Tile<fp64_t> &src, const Tile<int64_t> &class_labels,
        const Tile<fp32_t> &val, const Tile<int64_t> &count,
        const Tile<fp32_t> &inv_count, Index ignore_index, bool mean,
        bool finalize);

template
void total_sum_accum<bf16_t>(int worker_hint, Scalar alpha, const Tile<bf16_t> &logsumexp,
        const Tile<bf16_t> &src, const Tile<int64_t> &class_labels,
        const Tile<fp32_t> &val, const Tile<int64_t> &count,
        const Tile<fp32_t> &inv_count, Index ignore_index, bool mean,
        bool finalize);

template
void total_sum_accum<fp16_t>(int worker_hint, Scalar alpha, const Tile<fp16_t> &logsumexp,
        const Tile<fp16_t> &src, const Tile<int64_t> &class_labels,
        const Tile<fp32_t> &val, const Tile<int64_t> &count,
        const Tile<fp32_t> &inv_count, Index ignore_index, bool mean,
        bool finalize);

} // namespace nntile::core
