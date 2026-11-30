/*! @copyright (c) 2022-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *                 2023-2026    Artificial Intelligence Research Institute
 *                              (AIRI), Russia. All rights reserved.
 *
 * NNTile is software framework for fast training of big neural networks on
 * distributed-memory heterogeneous systems with GPU acceleration.
 *
 * @file src/kernel/total_sum_accum/cpu.cc
 * Total sum accumulated of a buffer on CPU
 *
 * @version 2.0.0
 * */

#include "nntile/kernel/total_sum_accum/cpu.hh"
#include <cmath>
#include <iostream>
#include <limits>
#include "nntile/kernel/cpu.hh"

namespace nntile::kernel::total_sum_accum
{

template<typename T>
void cpu(Scalar alpha, Index n_labels, Index n_outputs, Index ignore_index, const T* logsumexp_,
        const T* src_, const int64_t* labels_, float *val, int64_t *count,
        float *inv_count, bool mean)
    noexcept
//! Total sum accumulating from logsumexp and corrected by elements from src
/*! Mnemonically, the following operations are performed:
 * for every i in [0, n_outputs)
 *      val += alpha * (logsumexp[i]-src[labels[i], i]);
 *
 * @param[in] alpha: Scalar multiplier
 * @param[in] n_labels: Number of possible labels
 * @param[in] n_outputs: Number of elements to sum up.
 * @param[in] logsumexp_: Array with logsumexp values of size n_outputs.
 * @param[in] src_: Matrix of size n_labels times n_outputs stored continuously
 *      in Fortran order
 * @param[in] labels_: Array of size n_outputs with correct labels
 * @param[inout] val: Scalar that accumulates the total sum
 * */
{
    using Y = typename T::repr_t;
    float sum = 0.0, c = 0.0, y, t;
    using I = typename CPUComputeType<int64_t>::value;
    auto labels = reinterpret_cast<const I *>(labels_);
    for(Index i = 0; i < n_outputs; ++i)
    {
        if (labels[i] != ignore_index && labels[i] >= 0 && labels[i] < n_labels)
        {
            if (count != nullptr)
            {
                ++count->value;
            }
            // Kahan summation rule for the following:
            //      *val += logsumexp[i] - src[labels[i] + i*n_labels];
            float logsumexp_val = static_cast<Y>(logsumexp_[i]);
            float src_val = static_cast<Y>(src_[labels[i] + i*n_labels]);
            y = logsumexp_val - c;
            t = sum + y;
            c = (t-sum) - y;
            sum = t;
            y = -src_val - c;
            t = sum + y;
            c = (t-sum) - y;
            sum = t;
        }
    }
    *val = (*val-alpha*c) + alpha*sum;
    if (inv_count != nullptr)
    {
        std::int64_t const n = count != nullptr ? count->value : 0;
        if (mean)
        {
            // PyTorch's mean over an all-ignored target is 0/0 -> nan, and
            // the gradient weight is zero.
            *inv_count = n > 0 ? 1.0f / static_cast<float>(n) : 0.0f;
            *val = n > 0 ? *val * *inv_count
                         : std::numeric_limits<float>::quiet_NaN();
        }
        else
        {
            *inv_count = 1.0f;
        }
    }
}

// Explicit instantiation
template
void cpu<fp32_t>(Scalar alpha, Index n_labels, Index n_outputs, Index ignore_index,
        const fp32_t* logsumexp, const fp32_t* src, const int64_t* labels,
        float *val, int64_t *count, float *inv_count, bool mean)
    noexcept;

template
void cpu<fp64_t>(Scalar alpha, Index n_labels, Index n_outputs, Index ignore_index,
        const fp64_t* logsumexp, const fp64_t* src, const int64_t* labels,
        float *val, int64_t *count, float *inv_count, bool mean)
    noexcept;

template
void cpu<bf16_t>(Scalar alpha, Index n_labels, Index n_outputs, Index ignore_index,
        const bf16_t* logsumexp, const bf16_t* src, const int64_t* labels,
        float *val, int64_t *count, float *inv_count, bool mean)
    noexcept;

template
void cpu<fp16_t>(Scalar alpha, Index n_labels, Index n_outputs, Index ignore_index,
        const fp16_t* logsumexp, const fp16_t* src, const int64_t* labels,
        float *val, int64_t *count, float *inv_count, bool mean)
    noexcept;

} // namespace nntile::kernel::total_sum_accum
