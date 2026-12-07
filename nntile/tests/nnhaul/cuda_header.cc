/*! @copyright (c) 2026-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *
 * NNTile is software framework for fast training of big neural networks on
 * distributed-memory heterogeneous systems with GPU acceleration.
 *
 * @file nntile/tests/nnhaul/cuda_header.cc
 * The vendor umbrella <nntile/cuda.hh> and the engine's <nnhaul/cuda.hh>
 * compile the way a CUDA codelet includes them. Nothing runs on a device:
 * the test is that this file builds, and that the names a CUDA codelet
 * uses are the ones the headers promise.
 *
 * @version 2.0.0
 * */

#include <nntile/cuda.hh>

#include <cstdio>
#include <type_traits>

namespace
{

// The engine's accessors of a running codelet hand out vendor types.
static_assert(
    std::is_same<decltype(::nnhaul::cuda_stream()), cudaStream_t>::value,
    "nnhaul::cuda_stream() returns the lane's cudaStream_t");
static_assert(
    std::is_same<decltype(::nnhaul::cublas_handle()), cublasHandle_t>::value,
    "nnhaul::cublas_handle() returns the lane's cublasHandle_t");

// The kernel-side helpers: the launch check and the chunk class.
int chunk_class_shift()
{
    CUDA_CHECK(cudaSuccess, "cuda_header: CUDA_CHECK is usable");
    return ::nntile::kernel::chunk_class().shift;
}

// The cuBLAS wrapper takes the engine's handle type.
template<typename R, typename A0, typename... Rest>
A0 first_argument_of(R (*)(A0, Rest...));
auto const gemm_fp32 = &::nntile::kernel::cublas::gemm<nntile::fp32_t>;
static_assert(
    std::is_same<cublasHandle_t,
        decltype(first_argument_of(gemm_fp32))>::value,
    "kernel::cublas::gemm takes the cublasHandle_t of cublas_handle()");

} // namespace

int main()
{
    // The chunk class needs no engine: it is the build default, or
    // NNHAUL_CHUNK_SIZE_MB when that is set.
    int const shift = chunk_class_shift();
    std::printf("nntile/cuda.hh: chunk class shift %d\n", shift);
    (void)gemm_fp32;
    return shift > 0 ? 0 : 1;
}
