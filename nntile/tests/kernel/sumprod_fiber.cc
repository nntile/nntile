/*! @copyright (c) 2022-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *                 2023-present Artificial Intelligence Research Institute
 *                              (AIRI), Russia. All rights reserved.
 *
 * NNTile is software framework for fast training of big neural networks on
 * distributed-memory heterogeneous systems with GPU acceleration.
 *
 * @file tests/kernel/sumprod_fiber.cc
 * Sums over slices into a fiber of a product of buffers
 *
 * @version 2.0.0
 * */

// Corresponding header
#include "nntile/kernel/sumprod_fiber.hh"

// Standard libraries
#include <vector>
#include <stdexcept>
#include <limits>
#include <iostream>
#include <cmath>
#include <random>
#include <string>

// Third-party libraries
#include <catch2/catch_all.hpp>

// Other NNTile headers
// CUDA_CHECK definition
#include <nntile/kernel/cuda.hh>

// Use namespaces for shorter code
using namespace Catch;
using namespace Catch::Matchers;

// Use tested NNTile namespaces
using namespace nntile;
using namespace nntile::kernel;
using namespace nntile::kernel::sumprod_fiber;

// Type to acquire reference values
using ref_t = double;

// Struct to hold test data and reference results
template<typename T>
struct TestData
{
    using Y = typename T::repr_t;
    Index m; // Size of the first mode of src1 and src2
    Index n; // Size of the last mode of src1 and src2
    Index k; // Size of the middle mode and of the only mode of dst
    Scalar alpha;
    Scalar beta;

    Y eps_check;

    std::vector<T> src1_init;
    std::vector<T> src2_init;
    std::vector<T> dst_init;

    std::vector<T> dst_ref;
};

// Reference implementation of the sumprod_fiber operation
template<typename T>
void reference_sumprod_fiber(TestData<T>& data)
{
    using Y = typename T::repr_t;
    const ref_t alpha = data.alpha;
    const ref_t beta = data.beta;
    const ref_t zero = 0.0;

    data.dst_ref.resize(data.k);
    // Cycle over the only axis of the output fiber
    for(Index i2 = 0; i2 < data.k; ++i2)
    {
        ref_t sum = zero;
        // Cycle over the last mode (columns of the slices)
        for(Index i1 = 0; i1 < data.n; ++i1)
        {
            // Cycle over the first mode (positions inside a fiber)
            for(Index i0 = 0; i0 < data.m; ++i0)
            {
                const Index idx = (i1 * data.k + i2) * data.m + i0;
                const ref_t val1 = static_cast<Y>(data.src1_init[idx]);
                const ref_t val2 = static_cast<Y>(data.src2_init[idx]);
                sum += val1 * val2;
            }
        }
        ref_t dst_val;
        if(beta == zero)
        {
            // dst is ignored when beta is exactly zero
            dst_val = alpha * sum;
        }
        else
        {
            dst_val = beta * static_cast<Y>(data.dst_init[i2]) + alpha * sum;
        }
        data.dst_ref[i2] = static_cast<T>(static_cast<Y>(dst_val));
    }
}

// Enum for data generation strategies
enum class DataGen
{
    PRESET,
    RANDOM
};

// Generates data with preset, deterministic values
template<typename T>
void generate_data(TestData<T>& data, Index m, Index n, Index k,
        DataGen strategy)
{
    using Y = typename T::repr_t;
    data.m = m;
    data.n = n;
    data.k = k;

    const Index src_size = m * k * n;

    data.src1_init.resize(src_size);
    data.src2_init.resize(src_size);
    data.dst_init.resize(k);

    switch(strategy)
    {
        // Non-random input generation. Values are all positive and
        // moderate so that fp16/bf16 accumulators cannot overflow and the
        // reference sum has no cancellation.
        case DataGen::PRESET:
            for(Index i = 0; i < src_size; ++i)
            {
                data.src1_init[i] = Y((i % 7) + 1) / Y{8};
                data.src2_init[i] = Y((i % 5) + 1) / Y{4};
            }
            for(Index i = 0; i < k; ++i)
            {
                data.dst_init[i] = Y((i % 9) - 4) / Y{4};
            }
            break;
        // Specific random initialization
        case DataGen::RANDOM:
        {
            std::mt19937 gen(42);
            std::uniform_real_distribution<Y> dist_src(0.25, 1.0);
            std::uniform_real_distribution<Y> dist_dst(-1.0, 1.0);
            for(Index i = 0; i < src_size; ++i)
            {
                data.src1_init[i] = dist_src(gen);
                data.src2_init[i] = dist_src(gen);
            }
            for(Index i = 0; i < k; ++i)
            {
                data.dst_init[i] = dist_dst(gen);
            }
            break;
        }
    }
}

// Get test input data (reference computation is done separately)
template<typename T>
TestData<T> get_test_input_data(
    Index m,
    Index n,
    Index k,
    Scalar alpha,
    Scalar beta,
    DataGen strategy
)
{
    TestData<T> data;
    // Generate data by a provided strategy
    generate_data(data, m, n, k, strategy);
    // Fill in remaining fields of TestData
    data.alpha = alpha;
    data.beta = beta;
    // Set accuracy threshold for each precision
    if (std::is_same_v<T, bf16_t>)
    {
        data.eps_check = 1e-1;
    }
    else if (std::is_same_v<T, fp16_t>)
    {
        data.eps_check = 1e-2;
    }
    else if (std::is_same_v<T, fp32_t>)
    {
        data.eps_check = 1e-4;
    }
    else if (std::is_same_v<T, fp64_t>)
    {
        data.eps_check = 1e-10;
    }
    else
    {
        throw std::runtime_error("Unsupported data type");
    }
    return data;
}

// Helper function to verify results
template<typename T>
void verify_results(
    const TestData<T>& data,
    const std::vector<T>& src1,
    const std::vector<T>& src2,
    const std::vector<T>& dst
)
{
    using Y = typename T::repr_t;

    // Check that the sources were not modified
    for(Index i = 0; i < data.m * data.k * data.n; ++i)
    {
        REQUIRE(static_cast<Y>(src1[i]) == static_cast<Y>(data.src1_init[i]));
        REQUIRE(static_cast<Y>(src2[i]) == static_cast<Y>(data.src2_init[i]));
    }

    // Check the output fiber
    for(Index i = 0; i < data.k; ++i)
    {
        const Y dst_ref = static_cast<Y>(data.dst_ref[i]);
        INFO("i=" << i << " ref=" << dst_ref
                << " got=" << static_cast<Y>(dst[i]));
        REQUIRE_THAT(
            static_cast<Y>(dst[i]),
            WithinRel(dst_ref, data.eps_check) ||
            WithinAbs(dst_ref, data.eps_check)
        );
    }
}

// Helper function to run CPU test and verify results
template<typename T, bool run_bench>
void run_cpu_test(TestData<T>& data)
{
    std::vector<T> dst_cpu(data.dst_init);
    std::vector<T> src1_cpu(data.src1_init);
    std::vector<T> src2_cpu(data.src2_init);

    if constexpr (run_bench)
    {
        BENCHMARK(
            "[kernel][sumprod_fiber][cpu][m=" +
            std::to_string(data.m) +
            "][n=" + std::to_string(data.n) +
            "][k=" + std::to_string(data.k) + "]"
        )
        {
            cpu<T>(
                data.m,
                data.n,
                data.k,
                data.alpha,
                &src1_cpu[0],
                &src2_cpu[0],
                data.beta,
                &dst_cpu[0]
            );
        };
    }
    else
    {
        cpu<T>(
            data.m,
            data.n,
            data.k,
            data.alpha,
            &src1_cpu[0],
            &src2_cpu[0],
            data.beta,
            &dst_cpu[0]
        );
        verify_results(data, src1_cpu, src2_cpu, dst_cpu);
    }
}

#ifdef NNTILE_USE_CUDA
// Helper function to run CUDA test and verify results
template<typename T, bool run_bench>
void run_cuda_test(TestData<T>& data)
{
    const Index src_size = data.m * data.k * data.n;
    T *dev_src1, *dev_src2, *dev_dst;
    CUDA_CHECK(cudaMalloc(&dev_src1, sizeof(T) * src_size),
               "cudaMalloc dev_src1");
    CUDA_CHECK(cudaMalloc(&dev_src2, sizeof(T) * src_size),
               "cudaMalloc dev_src2");
    CUDA_CHECK(cudaMalloc(&dev_dst, sizeof(T) * data.k),
               "cudaMalloc dev_dst");

    std::vector<T> dst_cuda(data.dst_init);
    std::vector<T> src1_cuda(data.src1_init);
    std::vector<T> src2_cuda(data.src2_init);

    CUDA_CHECK(cudaMemcpy(dev_src1, &src1_cuda[0], sizeof(T) * src_size,
                          cudaMemcpyHostToDevice), "cudaMemcpy dev_src1");
    CUDA_CHECK(cudaMemcpy(dev_src2, &src2_cuda[0], sizeof(T) * src_size,
                          cudaMemcpyHostToDevice), "cudaMemcpy dev_src2");
    CUDA_CHECK(cudaMemcpy(dev_dst, &dst_cuda[0], sizeof(T) * data.k,
                          cudaMemcpyHostToDevice), "cudaMemcpy dev_dst");

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream), "cudaStreamCreate");

    if constexpr (run_bench)
    {
        BENCHMARK(
            "[kernel][sumprod_fiber][cuda][m=" +
            std::to_string(data.m) +
            "][n=" + std::to_string(data.n) +
            "][k=" + std::to_string(data.k) + "]"
        )
        {
            cuda<T>(
                stream,
                data.m,
                data.n,
                data.k,
                data.alpha,
                dev_src1,
                dev_src2,
                data.beta,
                dev_dst
            );
            cudaStreamSynchronize(stream);
        };
    }
    else
    {
        cuda<T>(
            stream,
            data.m,
            data.n,
            data.k,
            data.alpha,
            dev_src1,
            dev_src2,
            data.beta,
            dev_dst
        );
        CUDA_CHECK(cudaStreamSynchronize(stream), "cudaStreamSynchronize");

        CUDA_CHECK(cudaMemcpy(&dst_cuda[0], dev_dst, sizeof(T) * data.k,
                              cudaMemcpyDeviceToHost),
                   "cudaMemcpy dst_cuda");
        CUDA_CHECK(cudaMemcpy(&src1_cuda[0], dev_src1, sizeof(T) * src_size,
                              cudaMemcpyDeviceToHost),
                   "cudaMemcpy src1_cuda");
        CUDA_CHECK(cudaMemcpy(&src2_cuda[0], dev_src2, sizeof(T) * src_size,
                              cudaMemcpyDeviceToHost),
                   "cudaMemcpy src2_cuda");

        verify_results(data, src1_cuda, src2_cuda, dst_cuda);
    }

    CUDA_CHECK(cudaFree(dev_src1), "cudaFree dev_src1");
    CUDA_CHECK(cudaFree(dev_src2), "cudaFree dev_src2");
    CUDA_CHECK(cudaFree(dev_dst), "cudaFree dev_dst");
    CUDA_CHECK(cudaStreamDestroy(stream), "cudaStreamDestroy");
}
#endif // NNTILE_USE_CUDA

// Catch2-based tests
TEMPLATE_TEST_CASE(
    "SumProdFiber Kernel Verification",
    "[sumprod_fiber]",
    fp64_t,
    fp32_t,
    fp16_t,
    bf16_t
)
{
    using T = TestType;
    // m=1 selects the dedicated CUDA branch; m=33 crosses the 32-thread
    // cap of the general branch; n=40 and k=71 are not multiples of the
    // kernel block dimensions and exercise partial tiles.
    const Index m = GENERATE(1, 6, 33);
    const Index n = GENERATE(1, 9, 40);
    const Index k = GENERATE(1, 17, 71);
    const Scalar alpha = GENERATE(0.5, -1.5);
    const Scalar beta = GENERATE(0.0, 1.0, -2.0);
    const DataGen strategy = GENERATE(DataGen::PRESET, DataGen::RANDOM);

    auto data = get_test_input_data<T>(
        m,
        n,
        k,
        alpha,
        beta,
        strategy
    );

    // Compute reference outputs for verification
    reference_sumprod_fiber(data);

    SECTION("cpu")
    {
        run_cpu_test<T, false>(data);
    }

#ifdef NNTILE_USE_CUDA
    SECTION("cuda")
    {
        run_cuda_test<T, false>(data);
    }
#endif // NNTILE_USE_CUDA
}

// Catch2-based benchmarks
TEMPLATE_TEST_CASE(
    "SumProdFiber Kernel Benchmark",
    "[sumprod_fiber][!benchmark]",
    fp64_t,
    fp32_t,
    fp16_t,
    bf16_t
)
{
    using T = TestType;
    const Index m = GENERATE(1, 8, 64);
    const Index n = GENERATE(64, 256);
    const Index k = GENERATE(64, 1024);
    const Scalar alpha = GENERATE(1.0);
    const Scalar beta = GENERATE(-1.0);
    const DataGen strategy = GENERATE(DataGen::PRESET);

    auto data = get_test_input_data<T>(
        m,
        n,
        k,
        alpha,
        beta,
        strategy
    );

    SECTION("cpu")
    {
        run_cpu_test<T, true>(data);
    }

#ifdef NNTILE_USE_CUDA
    SECTION("cuda")
    {
        run_cuda_test<T, true>(data);
    }
#endif // NNTILE_USE_CUDA
}
