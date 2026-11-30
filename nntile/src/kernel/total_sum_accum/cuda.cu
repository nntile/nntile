/*! @copyright (c) 2022-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *                 2023-2026    Artificial Intelligence Research Institute
 *                              (AIRI), Russia. All rights reserved.
 *
 * NNTile is software framework for fast training of big neural networks on
 * distributed-memory heterogeneous systems with GPU acceleration.
 *
 * @file src/kernel/total_sum_accum/cuda.cu
 * total_sum_accum operation on CUDA
 *
 * @version 2.0.0
 * */

#include "nntile/kernel/total_sum_accum/cuda.hh"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include "nntile/kernel/cuda.hh"

namespace nntile::kernel::total_sum_accum
{

//! Turn the accumulated sum and valid-label count into a mean.
/*! One thread: computes 1/count (0 for an all-ignored mean), scales `val`,
 * and writes the gradient weight. NaN loss for an all-ignored mean matches
 * torch's 0/0.
 */
static __global__
void finalize_kernel(float *val, const int64_t *count, float *inv_count,
    bool mean)
{
    std::int64_t const n = count != nullptr ? count->value : 0;
    if (mean)
    {
        *inv_count = n > 0 ? 1.0f / static_cast<float>(n) : 0.0f;
        *val = n > 0 ? *val * *inv_count
                     : __int_as_float(0x7fc00000);
    }
    else
    {
        *inv_count = 1.0f;
    }
}

template<typename T>
static __global__
void cuda_kernel(Scalar alpha, Index n_labels, Index n_outputs, Index ignore_index,
        const T *logsumexp, const T *src, const Index *labels, float *val,
        int64_t *count)
{
    int i = threadIdx.x + blockIdx.x*blockDim.x;
    using Y = typename T::repr_t;
    __shared__ Y block_val;
    if(threadIdx.x == 0)
    {
        block_val = 0;
    }
    // Barriers must be uniform across the block: a partial last block would
    // otherwise execute __syncthreads() on a divergent subset (undefined).
    __syncthreads();
    if(i < n_outputs)
    {
        Y val1 = static_cast<Y>(logsumexp[i]);
        Y val2 = val1;
        if (labels[i] != ignore_index && labels[i] >= 0 && labels[i] < n_labels)
        {
            val2 = static_cast<Y>(src[labels[i] + i*n_labels]);
            if (count != nullptr)
            {
                atomicAdd(reinterpret_cast<unsigned long long *>(&count->value),
                    1ULL);
            }
        }
        atomicAdd(&block_val, val1-val2);
    }
    __syncthreads();
    if(threadIdx.x == 0)
    {
        atomicAdd(val, static_cast<float>(alpha*block_val));
    }
}

template<typename T>
void cuda(cudaStream_t stream, Scalar alpha, Index n_labels, Index n_outputs,
        Index ignore_index, const T *logsumexp, const T *src, const int64_t *labels_,
        float *val, int64_t *count, float *inv_count, bool mean)
    noexcept
//! Total sum accumulating from logsumexp and corrected by elements from src
/*! Mnemonically, the following operations are performed:
 * for every i in [0, n_outputs)
 *      val += alpha * (logsumexp[i]-src[labels[i], i]);
 *
 * @param[in] alpha: Scalar multiplier
 * @param[in] n_labels: Number of possible labels
 * @param[in] n_outputs: Number of elements to sum up.
 * @param[in] logsumexp: Array with logsumexp values of size n_outputs.
 * @param[in] src: Matrix of size n_labels times n_outputs stored continuously
 *      in Fortran order
 * @param[in] labels: Array of size n_outputs with correct labels
 * @param[inout] val: Scalar that accumulates the total sum
 * */
{
    using I = typename CUDAComputeType<int64_t>::value;
    auto labels = reinterpret_cast<const I *>(labels_);
    if(n_outputs > 0)
    {
        dim3 blocks((n_outputs+255)/256), threads(256);
        (cuda_kernel<T>)<<<blocks, threads, 0, stream>>>(alpha, n_labels,
                n_outputs, ignore_index, logsumexp, src, labels, val, count);
    }
    if (inv_count != nullptr)
    {
        (finalize_kernel)<<<1, 1, 0, stream>>>(val, count, inv_count, mean);
    }
}

//! Chunk descriptors for the one-launch chunked total_sum_accum.
template<typename T>
struct TotalSumAccumChunkTables
{
    const T *const *lse; //!< device view of logsumexp pointer array
    Index nlse;
    const T *const *src; //!< device view of src pointer array
    Index nsrc;
    const int64_t *const *labels; //!< device view of labels pointer array
    Index nlab;
    float *const *val; //!< device view of val pointer array
    Index nval;
    Index elems_lse;
    Index elems_src;
    Index elems_lab;
    Index elems_val;
    int shift_lse;
    int shift_src;
    int shift_lab;
    int shift_val;
    Index n_labels;
    Index n_outputs;
    Index ignore_index;
    Scalar alpha;
};

//! Warp-tree block partial shared by the chunked kernels. cuda() reduces
//! each block's 256 contributions with a same-address __shared__ atomicAdd
//! (arrival-order nondeterministic) and finishes with ONE global atomicAdd
//! per block from thread 0 -- so classic's result is NOT bitwise stable
//! run-to-run (4 blocks, arrival order varies).
//!
//! The chunked kernels keep the same grid geometry (one thread per column)
//! and the same per-block grouping (block partial = its own 256 columns),
//! but replace the 256-way same-address shared atomicAdd with a fixed
//! pairwise tree: __shfl_down within each warp, one store per warp into its
//! own shared slot, thread 0 sums the 8 slots in a fixed order. That makes
//! the within-block reduction deterministic.
//!
//! Cross-block: one global atomicAdd per block, like cuda()'s tail, so
//! the result carries the same arrival-order nondeterminism as classic.
//! There is no process-global scratch or ticket: two launches on different
//! streams cannot mix their partials.
//!
//! Performance note: cuda()'s 256-way same-address shared atomic serializes
//! when the gather responses arrive in a burst (exactly what the chunked
//! src table indirection produces); the tree avoids that serialization
//! pattern. The deterministic tail adds only a few-block serial sum.
template<typename T>
static __device__ __forceinline__ void tsa_tree_partial(float *val,
    Scalar alpha, typename T::repr_t contrib)
{
    using Y = typename T::repr_t;
    __shared__ Y warp_val[8];
    contrib += __shfl_down_sync(0xffffffffu, contrib, 16);
    contrib += __shfl_down_sync(0xffffffffu, contrib, 8);
    contrib += __shfl_down_sync(0xffffffffu, contrib, 4);
    contrib += __shfl_down_sync(0xffffffffu, contrib, 2);
    contrib += __shfl_down_sync(0xffffffffu, contrib, 1);
    if((threadIdx.x & 31) == 0)
    {
        warp_val[threadIdx.x >> 5] = contrib;
    }
    __syncthreads();
    if(threadIdx.x == 0)
    {
        Y block_val = warp_val[0] + warp_val[1] + warp_val[2]
            + warp_val[3] + warp_val[4] + warp_val[5] + warp_val[6]
            + warp_val[7];
        // Cross-block: one global atomicAdd per block, exactly like
        // cuda()'s tail. A process-global scratch/ticket would be shared
        // by two launches on different streams and silently mix their
        // partials; the atomic tail has no cross-launch state.
        atomicAdd(val, static_cast<float>(alpha*block_val));
    }
}

//! Chunk index of a flat element offset (power-of-two shift when possible).
static __device__ __forceinline__ Index tsa_chunk_of(long f, Index elems,
    int shift)
{
    return Index(f >> shift);
}

//! Read element f of an operand through its shared chunk table.
template<typename T>
static __device__ __forceinline__ T tsa_get(const T *const *sh, Index elems,
    int shift, long f)
{
    Index const c = tsa_chunk_of(f, elems, shift);
    return sh[c][f & ((1LL << shift) - 1)];
}

//! Chunk-aware total_sum_accum: thread i reads the same per-column values as
//! cuda() and reduces them with the warp-tree block partial (see
//! tsa_tree_partial): the same block grouping, with the within-block order
//! fixed by the tree and the cross-block combination fixed by the
//! last-block scratch sum.
template<typename T>
static __global__
void chunked_cuda_kernel(TotalSumAccumChunkTables<T> t, int64_t *count)
{
    long const i = long(blockIdx.x)*blockDim.x + threadIdx.x;
    using Y = typename T::repr_t;
    Y contrib{0.0};
    if(i < t.n_outputs)
    {
        Y val1 = static_cast<Y>(tsa_get(t.lse, t.elems_lse, t.shift_lse,
            i));
        Y val2 = val1;
        Index const lc = tsa_chunk_of(i, t.elems_lab, t.shift_lab);
        std::int64_t const lab = t.labels[lc][i - long(lc) * long(t.elems_lab)].value;
        if(lab != t.ignore_index && lab >= 0 && lab < t.n_labels)
        {
            val2 = static_cast<Y>(tsa_get(t.src, t.elems_src, t.shift_src,
                long(lab) + i*long(t.n_labels)));
            if(count != nullptr)
            {
                atomicAdd(reinterpret_cast<unsigned long long *>(&count->value),
                    1ULL);
            }
        }
        contrib = val1 - val2;
    }
    tsa_tree_partial<T>(t.val[0], t.alpha, contrib);
}

//!  Mixed-shape variant for launches whose small
//! operands (logsumexp, labels, val) are all SINGLE-CHUNK while src is
//! multi-chunk -- a shape that occurs when the operands are tiny beside a
//! large src. The single-chunk bases travel as plain kernel parameters
//! (a 1-chunk table is its own base
//! pointer, so the table keeps serving only the genuinely multi-chunk
//! src). This removes one dependent table-slot load per operand per
//! thread from the serial chain of this 4-block latency-bound kernel;
//! the read of src keeps its table hop (the row is a random scatter,
//! no run structure to walk). Block partial via the warp tree (see
//! tsa_tree_partial): same per-block grouping as cuda(), with the
//! deterministic scratch+ticket cross-block tail.
template<typename T>
static __global__
void chunked_smalls_cuda_kernel(Scalar alpha, Index n_labels,
    Index n_outputs, Index ignore_index,
    const T *lse, const T *const *src, Index elems_src, int shift_src,
    const int64_t *labels, float *val, int64_t *count)
{
    long const i = long(blockIdx.x)*blockDim.x + threadIdx.x;
    using Y = typename T::repr_t;
    Y contrib{0.0};
    if(i < n_outputs)
    {
        Y val1 = static_cast<Y>(lse[i]);
        Y val2 = val1;
        std::int64_t const lab = labels[i].value;
        if(lab != ignore_index && lab >= 0 && lab < n_labels)
        {
            val2 = static_cast<Y>(tsa_get(src, elems_src, shift_src,
                long(lab) + i*long(n_labels)));
            if(count != nullptr)
            {
                atomicAdd(reinterpret_cast<unsigned long long *>(&count->value),
                    1ULL);
            }
        }
        contrib = val1 - val2;
    }
    tsa_tree_partial<T>(val, alpha, contrib);
}

//! The common shape reached WITHOUT the direct one-chunk
//! bases (the caller only holds device-resident pointer tables): the small
//! operands (logsumexp, labels, val) are all single-chunk -- a property
//! the host knows from the chunk counts -- so each thread resolves them
//! through one uniform table-slot load each (L1-resident after the first
//! access), and only the genuinely multi-chunk src walks its table. Slim
//! scalar parameters instead of the fat descriptor struct. Block partial
//! via the warp tree (see tsa_tree_partial).
template<typename T>
static __global__
void chunked_smalls_table_cuda_kernel(Scalar alpha, Index n_labels,
    Index n_outputs, Index ignore_index,
    const T *const *lse, const T *const *src, Index elems_src,
    int shift_src, const int64_t *const *labels, float *const *val,
    int64_t *count)
{
    long const i = long(blockIdx.x)*blockDim.x + threadIdx.x;
    using Y = typename T::repr_t;
    Y contrib{0.0};
    if(i < n_outputs)
    {
        const T *lse0 = lse[0];
        const int64_t *lab0 = labels[0];
        Y val1 = static_cast<Y>(lse0[i]);
        Y val2 = val1;
        std::int64_t const lab = lab0[i].value;
        if(lab != ignore_index && lab >= 0 && lab < n_labels)
        {
            val2 = static_cast<Y>(tsa_get(src, elems_src, shift_src,
                long(lab) + i*long(n_labels)));
            if(count != nullptr)
            {
                atomicAdd(reinterpret_cast<unsigned long long *>(&count->value),
                    1ULL);
            }
        }
        contrib = val1 - val2;
    }
    tsa_tree_partial<T>(val[0], alpha, contrib);
}

template<typename T>
void chunked(cudaStream_t stream, Scalar alpha, Index n_labels,
        Index n_outputs, Index ignore_index,
        const T* const* lse_chunks, Index nlse,
        const T* const* src_chunks, Index nsrc,
        const int64_t* const* labels_chunks, Index nlab,
        float* const* val_chunks, Index nval,
        Index elems_lse, Index elems_src, Index elems_lab, Index elems_val,
        int64_t *count, float *inv_count, bool mean,
        const T *lse0, const int64_t *labels0, float *val0,
        ChunkClass cls)
    noexcept
{
    if(n_outputs <= 0)
    {
        // Finalize-only submission: no columns to scan, just turn the
        // accumulated sum/count into the mean.
        if(inv_count != nullptr)
        {
            float *v = val0 != nullptr ? val0 : val_chunks[0];
            (finalize_kernel)<<<1, 1, 0, stream>>>(v, count, inv_count,
                mean);
        }
        return;
    }
    if(n_labels <= 0 or nlse <= 0 or nsrc <= 0 or nlab <= 0
        or nval <= 0)
    {
        return;
    }
    if(nval != 1)
    {
        // val is one float accumulator; the kernel reads val_chunks[0]
        // only. Refuse a chunked val instead of silently ignoring it.
        std::fprintf(stderr, "nntile total_sum_accum: val must be one "
            "chunk (got %d)\n", int(nval));
        std::abort();
    }
    // Mixed shape (small operands single-chunk, src
    // multi-chunk) takes the smalls-direct variant: the 1-chunk bases
    // arrive as plain parameters (a degenerate resolution per
    // operand), only src reads the table. Falls back to the fully
    // tabular kernel whenever any small operand is multi-chunk or the
    // direct bases were not supplied.
    if(lse0 != nullptr && labels0 != nullptr && val0 != nullptr)
    {
        int const shift_src = chunk_shift_of<T>(nsrc, elems_src, cls,
            "nntile_total_sum_accum");
        dim3 blocks((n_outputs + 255) / 256), threads(256);
        (chunked_smalls_cuda_kernel<T>)<<<blocks, threads, 0, stream>>>(
            alpha, n_labels, n_outputs, ignore_index,
            lse0, src_chunks, elems_src, shift_src, labels0, val0, count);
        if(inv_count != nullptr)
        {
            (finalize_kernel)<<<1, 1, 0, stream>>>(val0, count, inv_count,
                mean);
        }
        return;
    }
    // The small operands are single-chunk (host-known from the
    // chunk counts), the direct bases were not supplied -- resolve the
    // three table slots once per thread (uniform L1-resident loads) in the
    // slim smalls-table kernel instead of the fat-struct tabular walk.
    if(nlse == 1 && nlab == 1 && nval == 1)
    {
        int const shift_src = chunk_shift_of<T>(nsrc, elems_src, cls,
            "nntile_total_sum_accum");
        dim3 blocks((n_outputs + 255) / 256), threads(256);
        (chunked_smalls_table_cuda_kernel<T>)<<<blocks, threads, 0, stream>>>(
            alpha, n_labels, n_outputs, ignore_index,
            lse_chunks, src_chunks, elems_src, shift_src, labels_chunks,
            val_chunks, count);
        if(inv_count != nullptr)
        {
            (finalize_kernel)<<<1, 1, 0, stream>>>(val_chunks[0], count,
                inv_count, mean);
        }
        return;
    }
    TotalSumAccumChunkTables<T> t;
    t.lse = lse_chunks;
    t.nlse = nlse;
    t.src = src_chunks;
    t.nsrc = nsrc;
    t.labels = labels_chunks;
    t.nlab = nlab;
    t.val = val_chunks;
    t.nval = nval;
    t.elems_lse = elems_lse;
    t.elems_src = elems_src;
    t.elems_lab = elems_lab;
    t.elems_val = elems_val;
    t.shift_lse = chunk_shift_of<T>(t.nlse, elems_lse, cls, "nntile_total_sum_accum");
    t.shift_src = chunk_shift_of<T>(t.nsrc, elems_src, cls, "nntile_total_sum_accum");
    t.shift_lab = chunk_shift_of<::int64_t>(t.nlab, elems_lab, cls, "nntile_total_sum_accum");
    t.shift_val = chunk_shift_of<T>(t.nval, elems_val, cls, "nntile_total_sum_accum");
    t.n_labels = n_labels;
    t.n_outputs = n_outputs;
    t.ignore_index = ignore_index;
    t.alpha = alpha;
    // Same geometry as the whole-buffer entry: one thread per column.
    // No dynamic shared memory (the tables are read directly; only the
    // static block_val reduction cell remains).
    dim3 blocks((n_outputs + 255) / 256), threads(256);
    (chunked_cuda_kernel<T>)<<<blocks, threads, 0, stream>>>(t, count);
    if(inv_count != nullptr)
    {
        (finalize_kernel)<<<1, 1, 0, stream>>>(val_chunks[0], count, inv_count,
            mean);
    }
}

// Explicit instantiation
template
void cuda<fp32_t>(cudaStream_t stream, Scalar alpha, Index n_labels,
        Index n_outputs, Index ignore_index, const fp32_t* logsumexp, const fp32_t* src,
        const int64_t* labels, float *val, int64_t *count, float *inv_count,
        bool mean)
    noexcept;

template
void cuda<fp64_t>(cudaStream_t stream, Scalar alpha, Index n_labels,
        Index n_outputs, Index ignore_index, const fp64_t* logsumexp, const fp64_t* src,
        const int64_t* labels, float *val, int64_t *count, float *inv_count,
        bool mean)
    noexcept;

template
void cuda<bf16_t>(cudaStream_t stream, Scalar alpha, Index n_labels,
        Index n_outputs, Index ignore_index, const bf16_t* logsumexp, const bf16_t* src,
        const int64_t* labels, float *val, int64_t *count, float *inv_count,
        bool mean)
    noexcept;

template
void cuda<fp16_t>(cudaStream_t stream, Scalar alpha, Index n_labels,
        Index n_outputs, Index ignore_index, const fp16_t* logsumexp, const fp16_t* src,
        const int64_t* labels, float *val, int64_t *count, float *inv_count,
        bool mean)
    noexcept;

template
void chunked<fp32_t>(cudaStream_t stream, Scalar alpha, Index n_labels,
        Index n_outputs, Index ignore_index, const fp32_t *const *lse_chunks,
        Index nlse, const fp32_t *const *src_chunks, Index nsrc,
        const int64_t *const *labels_chunks, Index nlab,
        float *const *val_chunks, Index nval, Index elems_lse, Index elems_src,
        Index elems_lab, Index elems_val, int64_t *count, float *inv_count,
        bool mean, const fp32_t *lse0, const int64_t *labels0, float *val0,
        ChunkClass cls) noexcept;

template
void chunked<fp64_t>(cudaStream_t stream, Scalar alpha, Index n_labels,
        Index n_outputs, Index ignore_index, const fp64_t *const *lse_chunks,
        Index nlse, const fp64_t *const *src_chunks, Index nsrc,
        const int64_t *const *labels_chunks, Index nlab,
        float *const *val_chunks, Index nval, Index elems_lse, Index elems_src,
        Index elems_lab, Index elems_val, int64_t *count, float *inv_count,
        bool mean, const fp64_t *lse0, const int64_t *labels0, float *val0,
        ChunkClass cls) noexcept;

template
void chunked<bf16_t>(cudaStream_t stream, Scalar alpha, Index n_labels,
        Index n_outputs, Index ignore_index, const bf16_t *const *lse_chunks,
        Index nlse, const bf16_t *const *src_chunks, Index nsrc,
        const int64_t *const *labels_chunks, Index nlab,
        float *const *val_chunks, Index nval, Index elems_lse, Index elems_src,
        Index elems_lab, Index elems_val, int64_t *count, float *inv_count,
        bool mean, const bf16_t *lse0, const int64_t *labels0, float *val0,
        ChunkClass cls) noexcept;

template
void chunked<fp16_t>(cudaStream_t stream, Scalar alpha, Index n_labels,
        Index n_outputs, Index ignore_index, const fp16_t *const *lse_chunks,
        Index nlse, const fp16_t *const *src_chunks, Index nsrc,
        const int64_t *const *labels_chunks, Index nlab,
        float *const *val_chunks, Index nval, Index elems_lse, Index elems_src,
        Index elems_lab, Index elems_val, int64_t *count, float *inv_count,
        bool mean, const fp16_t *lse0, const int64_t *labels0, float *val0,
        ChunkClass cls) noexcept;





} // namespace nntile::kernel::total_sum_accum
