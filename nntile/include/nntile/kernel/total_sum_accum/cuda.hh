/*! @copyright (c) 2022-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *                 2023-present Artificial Intelligence Research Institute
 *                              (AIRI), Russia. All rights reserved.
 *
 * NNTile is software framework for fast training of big neural networks on
 * distributed-memory heterogeneous systems with GPU acceleration.
 *
 * @file include/nntile/kernel/total_sum_accum/cuda.hh
 * total_sum_accum operation for buffers on CUDA
 *
 * @version 2.0.0
 * */

#pragma once

#include <nntile/base_types.hh>
#include <cuda_runtime.h>
#include <nntile/kernel/cuda.hh>

namespace nntile::kernel::total_sum_accum
{

template<typename T>
void cuda(cudaStream_t stream, Scalar alpha, Index n_labels, Index n_outputs,
        Index ignore_index, const T *logsumexp, const T *src, const int64_t *labels,
        float *val, int64_t *count, float *inv_count, bool mean)
    noexcept;

//! total_sum_accum over chunked operands on CUDA
/*! Same operation as cuda() above, but each operand's flat element range is
 * backed by a chain of equal-size chunk allocations (a shorter, exact-size
 * tail on the last chunk). The whole op is ONE kernel: the chunk
 * base-pointer arrays are device-table views of the operand tables built
 * by the driver, and each block copies them into shared memory once. Each
 * thread's per-column read (logsumexp[i], labels[i], src[labels[i], i]) is
 * identical to cuda()'s. Within a block the 256 contributions reduce
 * through a fixed warp tree; block partials combine with one global
 * atomicAdd each, so the cross-block order is nondeterministic exactly
 * like cuda()'s own atomic tail. There is no process-global scratch state:
 * concurrent launches on different streams cannot mix partials. `val` must
 * be a single chunk.
 *
 * @param[in] stream: CUDA stream
 * @param[in] alpha: Scalar multiplier
 * @param[in] n_labels: Number of possible labels
 * @param[in] n_outputs: Number of columns to sum up
 * @param[in] ignore_index: Label value to skip
 * @param[in] lse_chunks: Device view of the host logsumexp pointer array
 * @param[in] nlse: Number of logsumexp chunks
 * @param[in] src_chunks: Device view of the host src pointer array
 * @param[in] nsrc: Number of src chunks
 * @param[in] labels_chunks: Device view of the host labels pointer array
 * @param[in] nlab: Number of labels chunks
 * @param[in] val_chunks: Device view of the host val pointer array
 * @param[in] nval: Number of val chunks
 * @param[in] elems_lse: Elements in a full logsumexp chunk (uniform)
 * @param[in] elems_src: Elements in a full src chunk (uniform)
 * @param[in] elems_lab: Labels per full labels chunk (uniform)
 * @param[in] elems_val: Elements in a full val chunk (uniform)
 */
template<typename T>
void chunked(cudaStream_t stream, Scalar alpha, Index n_labels,
        Index n_outputs, Index ignore_index,
        const T *const *lse_chunks, Index nlse,
        const T *const *src_chunks, Index nsrc,
        const int64_t *const *labels_chunks, Index nlab,
        float *const *val_chunks, Index nval,
        Index elems_lse, Index elems_src, Index elems_lab, Index elems_val,
        int64_t *count, float *inv_count, bool mean,
        const T *lse0 = nullptr, const int64_t *labels0 = nullptr,
        float *val0 = nullptr,
        ChunkClass cls = chunk_class())
    noexcept;



} // namespace nntile::kernel::total_sum_accum
