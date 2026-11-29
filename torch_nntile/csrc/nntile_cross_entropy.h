/*! @copyright (c) 2026-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *
 * @file torch_nntile/csrc/nntile_cross_entropy.h
 * @version 2.0.0
 */

#pragma once

#include <ATen/Tensor.h>
#include <cstdint>
#include <tuple>

namespace torch_nntile
{

//! Returns (loss, maxsumexp, inv_count) for backward.
std::tuple<at::Tensor, at::Tensor, at::Tensor> cross_entropy_forward(
    const at::Tensor &logits,
    const at::Tensor &target,
    int64_t reduction,
    int64_t ignore_index);

at::Tensor cross_entropy_backward(
    const at::Tensor &logits,
    const at::Tensor &target,
    const at::Tensor &grad_output,
    const at::Tensor &maxsumexp,
    const at::Tensor &inv_count,
    int64_t ignore_index);

} // namespace torch_nntile
