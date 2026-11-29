/*! @copyright (c) 2022-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *                 2023-present Artificial Intelligence Research Institute
 *                              (AIRI), Russia. All rights reserved.
 *
 * NNTile is software framework for fast training of big neural networks on
 * distributed-memory heterogeneous systems with GPU acceleration.
 *
 * @file tests/kernel/total_sum_accum.cc
 * Total sum accumulated of a buffer
 *
 * @version 2.0.0
 * */

// Corresponding header
#include "nntile/kernel/total_sum_accum.hh"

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
using namespace nntile::kernel::total_sum_accum;

// Type to acquire reference values
using ref_t = double;

// Struct to hold test data and reference results
template<typename T>
struct TestData
{
    using Y = typename T::repr_t;
    Index n_labels;     // Number of possible labels
    Index n_outputs;    // Number of columns
    Index ignore_index; // Label value to skip
    Scalar alpha;       // Scalar multiplier
    float val_init;     // Initial accumulator value

    Y eps_check;

    std::vector<T> logsumexp;
    std::vector<T> src; // n_labels x n_outputs, column-major
    std::vector<nntile::int64_t> labels;

    float val_ref;
};

// Reference implementation of the total_sum_accum operation. The kernel
// accumulates into a single float, so the reference is computed in double
// and compared with a float-aware tolerance.
template<typename T>
void reference_total_sum_accum(TestData<T>& data)
{
    using Y = typename T::repr_t;
    ref_t sum = 0.0;
    for(Index i = 0; i < data.n_outputs; ++i)
    {
        const std::int64_t label = data.labels[i].value;
        if(label != data.ignore_index && label >= 0 && label < data.n_labels)
        {
            const ref_t lse = static_cast<Y>(data.logsumexp[i]);
            const ref_t src = static_cast<Y>(
                data.src[label + i * data.n_labels]);
            sum += lse - src;
        }
    }
    data.val_ref = static_cast<float>(
        static_cast<ref_t>(data.val_init) + static_cast<ref_t>(data.alpha) * sum);
}

// Enum for data generation strategies
enum class DataGen
{
    PRESET,
    RANDOM
};

// Build a label array that always contains valid labels, the ignore value,
// a negative value and a value above the label range.
template<typename T>
void generate_labels(TestData<T>& data, DataGen strategy)
{
    data.labels.resize(data.n_outputs);
    switch(strategy)
    {
        case DataGen::PRESET:
            for(Index i = 0; i < data.n_outputs; ++i)
            {
                switch(i % 7)
                {
                    case 0:
                        data.labels[i] = (i * 3 + 1) % data.n_labels;
                        break;
                    case 1:
                        data.labels[i] = (i * 5 + 2) % data.n_labels;
                        break;
                    case 2:
                        data.labels[i] = data.ignore_index;
                        break;
                    case 3:
                        data.labels[i] = -1;
                        break;
                    case 4:
                        data.labels[i] = data.n_labels + 2;
                        break;
                    case 5:
                        data.labels[i] = 0;
                        break;
                    default:
                        data.labels[i] = data.n_labels - 1;
                        break;
                }
            }
            break;
        case DataGen::RANDOM:
        {
            std::mt19937 gen(42);
            std::uniform_int_distribution<Index> dist(0, data.n_labels - 1);
            for(Index i = 0; i < data.n_outputs; ++i)
            {
                data.labels[i] = dist(gen);
                if(i % 10 == 0)
                {
                    data.labels[i] = data.ignore_index;
                }
                else if(i % 10 == 1)
                {
                    data.labels[i] = -1;
                }
                else if(i % 10 == 2)
                {
                    data.labels[i] = data.n_labels + 3;
                }
            }
            break;
        }
    }
}

// Generates data with preset, deterministic values
template<typename T>
void generate_data(TestData<T>& data, Index n_labels, Index n_outputs,
        Index ignore_index, DataGen strategy)
{
    using Y = typename T::repr_t;
    data.n_labels = n_labels;
    data.n_outputs = n_outputs;
    data.ignore_index = ignore_index;

    data.logsumexp.resize(n_outputs);
    data.src.resize(n_labels * n_outputs);

    switch(strategy)
    {
        case DataGen::PRESET:
            for(Index i = 0; i < n_outputs; ++i)
            {
                data.logsumexp[i] = Y((i * 5) % 11) / Y{4} + Y{1} / Y{2};
            }
            for(Index i = 0; i < n_labels * n_outputs; ++i)
            {
                data.src[i] = Y((i * 13) % 9 - 4) / Y{4};
            }
            break;
        case DataGen::RANDOM:
        {
            std::mt19937 gen(42);
            std::uniform_real_distribution<Y> dist_lse(0.5, 3.0);
            std::uniform_real_distribution<Y> dist_src(-1.0, 1.0);
            for(Index i = 0; i < n_outputs; ++i)
            {
                data.logsumexp[i] = dist_lse(gen);
            }
            for(Index i = 0; i < n_labels * n_outputs; ++i)
            {
                data.src[i] = dist_src(gen);
            }
            break;
        }
    }
    generate_labels(data, strategy);
}

// Get test input data (reference computation is done separately)
template<typename T>
TestData<T> get_test_input_data(
    Index n_labels,
    Index n_outputs,
    Index ignore_index,
    Scalar alpha,
    float val_init,
    DataGen strategy
)
{
    TestData<T> data;
    generate_data(data, n_labels, n_outputs, ignore_index, strategy);
    data.alpha = alpha;
    data.val_init = val_init;

    // The kernel stores the accumulator as float for every input type, so
    // the same float-aware tolerance is used for all precisions.
    if (std::is_same_v<T, bf16_t> || std::is_same_v<T, fp16_t>)
    {
        data.eps_check = 1e-4;
    }
    else if (std::is_same_v<T, fp32_t>)
    {
        data.eps_check = 1e-4;
    }
    else if (std::is_same_v<T, fp64_t>)
    {
        data.eps_check = 1e-4;
    }
    else
    {
        throw std::runtime_error("Unsupported data type");
    }
    return data;
}

// Helper function to verify results
template<typename T>
void verify_results(const TestData<T>& data, float val)
{
    const ref_t val_ref = data.val_ref;
    INFO("n_labels=" << data.n_labels
            << " n_outputs=" << data.n_outputs
            << " ignore_index=" << data.ignore_index
            << " alpha=" << data.alpha
            << " val_init=" << data.val_init
            << " ref=" << val_ref
            << " got=" << static_cast<ref_t>(val));
    REQUIRE_THAT(
        static_cast<ref_t>(val),
        WithinRel(val_ref, static_cast<ref_t>(data.eps_check)) ||
        WithinAbs(val_ref, static_cast<ref_t>(5e-3))
    );
}

// Helper function to run CPU test and verify results
template<typename T, bool run_bench>
void run_cpu_test(TestData<T>& data)
{
    std::vector<T> logsumexp_cpu(data.logsumexp);
    std::vector<T> src_cpu(data.src);
    std::vector<nntile::int64_t> labels_cpu(data.labels);
    float val_cpu = data.val_init;

    if constexpr (run_bench)
    {
        BENCHMARK(
            "[kernel][total_sum_accum][cpu][n_labels=" +
            std::to_string(data.n_labels) +
            "][n_outputs=" + std::to_string(data.n_outputs) + "]"
        )
        {
            cpu<T>(
                data.alpha,
                data.n_labels,
                data.n_outputs,
                data.ignore_index,
                &logsumexp_cpu[0],
                &src_cpu[0],
                &labels_cpu[0],
                &val_cpu,
                nullptr,
                nullptr,
                false
            );
        };
    }
    else
    {
        cpu<T>(
            data.alpha,
            data.n_labels,
            data.n_outputs,
            data.ignore_index,
            &logsumexp_cpu[0],
            &src_cpu[0],
            &labels_cpu[0],
            &val_cpu,
            nullptr,
            nullptr,
            false
        );
        verify_results(data, val_cpu);
    }
}

#ifdef NNTILE_USE_CUDA
// Helper function to run CUDA test and verify results
template<typename T, bool run_bench>
void run_cuda_test(TestData<T>& data)
{
    T *dev_logsumexp, *dev_src;
    nntile::int64_t *dev_labels;
    float *dev_val;

    CUDA_CHECK(cudaMalloc(&dev_logsumexp, sizeof(T) * data.n_outputs),
               "cudaMalloc dev_logsumexp");
    CUDA_CHECK(cudaMalloc(&dev_src, sizeof(T) * data.n_labels * data.n_outputs),
               "cudaMalloc dev_src");
    CUDA_CHECK(cudaMalloc(&dev_labels, sizeof(nntile::int64_t) * data.n_outputs),
               "cudaMalloc dev_labels");
    CUDA_CHECK(cudaMalloc(&dev_val, sizeof(float)), "cudaMalloc dev_val");

    std::vector<T> logsumexp_cuda(data.logsumexp);
    std::vector<T> src_cuda(data.src);
    std::vector<nntile::int64_t> labels_cuda(data.labels);
    float val_cuda = data.val_init;

    CUDA_CHECK(cudaMemcpy(dev_logsumexp, &logsumexp_cuda[0],
                          sizeof(T) * data.n_outputs, cudaMemcpyHostToDevice),
               "cudaMemcpy dev_logsumexp");
    CUDA_CHECK(cudaMemcpy(dev_src, &src_cuda[0],
                          sizeof(T) * data.n_labels * data.n_outputs,
                          cudaMemcpyHostToDevice), "cudaMemcpy dev_src");
    CUDA_CHECK(cudaMemcpy(dev_labels, &labels_cuda[0],
                          sizeof(nntile::int64_t) * data.n_outputs,
                          cudaMemcpyHostToDevice), "cudaMemcpy dev_labels");
    CUDA_CHECK(cudaMemcpy(dev_val, &val_cuda, sizeof(float),
                          cudaMemcpyHostToDevice), "cudaMemcpy dev_val");

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream), "cudaStreamCreate");

    if constexpr (run_bench)
    {
        BENCHMARK(
            "[kernel][total_sum_accum][cuda][n_labels=" +
            std::to_string(data.n_labels) +
            "][n_outputs=" + std::to_string(data.n_outputs) + "]"
        )
        {
            cuda<T>(
                stream,
                data.alpha,
                data.n_labels,
                data.n_outputs,
                data.ignore_index,
                dev_logsumexp,
                dev_src,
                dev_labels,
                dev_val,
                nullptr,
                nullptr,
                false
            );
            cudaStreamSynchronize(stream);
        };
    }
    else
    {
        cuda<T>(
            stream,
            data.alpha,
            data.n_labels,
            data.n_outputs,
            data.ignore_index,
            dev_logsumexp,
            dev_src,
            dev_labels,
            dev_val,
            nullptr,
            nullptr,
            false
        );
        CUDA_CHECK(cudaStreamSynchronize(stream), "cudaStreamSynchronize");

        CUDA_CHECK(cudaMemcpy(&val_cuda, dev_val, sizeof(float),
                              cudaMemcpyDeviceToHost),
                   "cudaMemcpy val_cuda");

        verify_results(data, val_cuda);
    }

    CUDA_CHECK(cudaFree(dev_logsumexp), "cudaFree dev_logsumexp");
    CUDA_CHECK(cudaFree(dev_src), "cudaFree dev_src");
    CUDA_CHECK(cudaFree(dev_labels), "cudaFree dev_labels");
    CUDA_CHECK(cudaFree(dev_val), "cudaFree dev_val");
    CUDA_CHECK(cudaStreamDestroy(stream), "cudaStreamDestroy");
}
#endif // NNTILE_USE_CUDA

// Catch2-based tests
TEMPLATE_TEST_CASE(
    "TotalSumAccum Kernel Verification",
    "[total_sum_accum]",
    fp64_t,
    fp32_t,
    fp16_t,
    bf16_t
)
{
    using T = TestType;
    // n_labels=1 is the single-label edge case; n_outputs=300 spans more
    // than one CUDA block and leaves a partial last block. ignore_index=0
    // coincides with a valid label, so the ignore branch must win.
    const Index n_labels = GENERATE(1, 5, 17);
    const Index n_outputs = GENERATE(1, 7, 300);
    const Index ignore_index = GENERATE(-100, 0);
    const Scalar alpha = GENERATE(1.0, -0.5);
    const float val_init = GENERATE(0.0f, 0.25f, -1.5f);
    const DataGen strategy = GENERATE(DataGen::PRESET, DataGen::RANDOM);

    auto data = get_test_input_data<T>(
        n_labels,
        n_outputs,
        ignore_index,
        alpha,
        val_init,
        strategy
    );

    // Compute reference outputs for verification
    reference_total_sum_accum(data);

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
    "TotalSumAccum Kernel Benchmark",
    "[total_sum_accum][!benchmark]",
    fp64_t,
    fp32_t,
    fp16_t,
    bf16_t
)
{
    using T = TestType;
    const Index n_labels = GENERATE(1024);
    const Index n_outputs = GENERATE(4096);
    const Index ignore_index = GENERATE(-100);
    const Scalar alpha = GENERATE(1.0);
    const float val_init = GENERATE(0.0f);
    const DataGen strategy = GENERATE(DataGen::PRESET);

    auto data = get_test_input_data<T>(
        n_labels,
        n_outputs,
        ignore_index,
        alpha,
        val_init,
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
