/*! @copyright (c) 2022-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *                 2023-2026    Artificial Intelligence Research Institute
 *                              (AIRI), Russia. All rights reserved.
 *
 * NNTile is software framework for fast training of big neural networks on
 * distributed-memory heterogeneous systems with GPU acceleration.
 *
 * @file include/nntile/core/total_sum_accum.hh
 * Total sum accumulating for Tile<T>
 *
 * @version 2.0.0
 * */

#pragma once

#include <nntile/core/tile.hh>

namespace nntile::core
{

template<typename T>
void total_sum_accum_async(int worker_hint, Scalar alpha, const Tile<T> &logsumexp,
        const Tile<T> &src, const Tile<int64_t> &class_labels,
        const Tile<fp32_t> &val, const Tile<int64_t> &count,
        const Tile<fp32_t> &inv_count, Index ignore_index, bool mean,
        bool finalize);

template<typename T>
void total_sum_accum(int worker_hint, Scalar alpha, const Tile<T> &logsumexp,
        const Tile<T> &src, const Tile<int64_t> &class_labels,
        const Tile<fp32_t> &val, const Tile<int64_t> &count,
        const Tile<fp32_t> &inv_count, Index ignore_index, bool mean,
        bool finalize);

} // namespace nntile::core
