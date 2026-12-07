/*! @copyright (c) 2026-present Skolkovo Institute of Science and
 *                              Technology (Skoltech), Russia. All rights reserved.
 *
 * NNHaul is a task-based dynamic execution engine over N memory nodes:
 * a virtual planner builds one plan per batch from a drained snapshot,
 * and a literal executor issues exactly the planned operations on the
 * lanes of the node inventory.
 *
 * @file include/nnhaul/cuda.hh
 * The vendor accessors of a running codelet: the CUDA stream and the
 * cuBLAS handle of its node's execution lane. This is the one public
 * NNHaul header that includes vendor headers; nnhaul/nnhaul.hh needs
 * no CUDA toolkit. An embedder includes this header only where CUDA
 * is compiled in.
 *
 * @version 2.0.0
 * */

// SPDX-License-Identifier: MIT

#pragma once

#include <cuda_runtime.h>
#include <cublas_v2.h>

namespace nnhaul
{

/*! The execution lane's stream of the RUNNING codelet's node
 * (in-codelet only, valid while its codelet body runs). */
cudaStream_t cuda_stream();

/*! The cuBLAS handle of the RUNNING codelet's node, bound to that
 * node's execution lane (in-codelet only). */
cublasHandle_t cublas_handle();

} // namespace nnhaul
