/*! @copyright (c) 2022-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *                 2023-present Artificial Intelligence Research Institute
 *                              (AIRI), Russia. All rights reserved.
 *
 * NNTile is software framework for fast training of big neural networks on
 * distributed-memory heterogeneous systems with GPU acceleration.
 *
 * @file include/nntile/kernel/total_sum_accum/cpu.hh
 * Total sum accumulated of a buffer on CPU
 *
 * @version 2.0.0
 * */

#pragma once

#include <nntile/base_types.hh>

namespace nntile::kernel::total_sum_accum
{

// Compute total sum accumulating from buffers
template<typename T>
void cpu(Scalar alpha, Index n_labels, Index n_outputs, Index ignore_index,
        const T* logsumexp, const T* src, const int64_t* labels, float *val,
        int64_t *count, float *inv_count, bool mean)
    noexcept;

} // namespace nntile::kernel::total_sum_accum
