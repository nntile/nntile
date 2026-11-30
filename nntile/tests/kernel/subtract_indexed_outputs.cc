/*! @copyright (c) 2022-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *                 2023-2026    Artificial Intelligence Research Institute
 *                              (AIRI), Russia. All rights reserved.
 *
 * NNTile is software framework for fast training of big neural networks on
 * distributed-memory heterogeneous systems with GPU acceleration.
 *
 * @file tests/kernel/subtract_indexed_outputs.cc
 * Subtract a value from certain elements of a matrix
 *
 * @version 2.0.0
 * */

// Corresponding header
#include "nntile/kernel/subtract_indexed_outputs.hh"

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
using namespace nntile::kernel::subtract_indexed_outputs;

// Type to acquire reference values
using ref_t = double;

// Struct to hold test data and reference results
template<typename T>
struct TestData
{
    using Y = typename T::repr_t;
    Index n_labels;     // Number of possible labels
    Index n_outputs;    // Number of columns
    Index ignore_index; // Label value whose column is zero-filled
    Scalar val;         // Value subtracted from the indexed element

    Y eps_check;

    std::vector<T> dst_init; // n_labels x n_outputs, column-major
    std::vector<nntile::int64_t> labels;

    std::vector<T> dst_ref;
};

// Reference implementation of the subtract_indexed_outputs operation
template<typename T>
void reference_subtract_indexed_outputs(TestData<T>& data)
{
    using Y = typename T::repr_t;
    const Y val = static_cast<Y>(static_cast<ref_t>(data.val));

    data.dst_ref = data.dst_init;
    for(Index i = 0; i < data.n_outputs; ++i)
    {
        const std::int64_t label = data.labels[i].value;
        if(label == data.ignore_index || label < 0 || label >= data.n_labels)
        {
            // Whole column is zeroed
            for(Index j = 0; j < data.n_labels; ++j)
            {
                data.dst_ref[j + i * data.n_labels] = T{};
            }
        }
        else
        {
            const Index idx = label + i * data.n_labels;
            const Y old = static_cast<Y>(data.dst_init[idx]);
            data.dst_ref[idx] = static_cast<T>(old - val);
        }
    }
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
                switch(i % 6)
                {
                    case 0:
                        data.labels[i] = (i * 3 + 1) % data.n_labels;
                        break;
                    case 1:
                        data.labels[i] = data.ignore_index;
                        break;
                    case 2:
                        data.labels[i] = -1;
                        break;
                    case 3:
                        data.labels[i] = data.n_labels + 2;
                        break;
                    case 4:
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
                if(i % 9 == 0)
                {
                    data.labels[i] = data.ignore_index;
                }
                else if(i % 9 == 1)
                {
                    data.labels[i] = -1;
                }
                else if(i % 9 == 2)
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

    const Index num_elems = n_labels * n_outputs;
    data.dst_init.resize(num_elems);

    switch(strategy)
    {
        case DataGen::PRESET:
            for(Index i = 0; i < num_elems; ++i)
            {
                data.dst_init[i] = Y((i % 13) - 6) / Y{4};
            }
            break;
        case DataGen::RANDOM:
        {
            std::mt19937 gen(42);
            std::uniform_real_distribution<Y> dist(-2.0, 2.0);
            for(Index i = 0; i < num_elems; ++i)
            {
                data.dst_init[i] = dist(gen);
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
    Scalar val,
    DataGen strategy
)
{
    TestData<T> data;
    generate_data(data, n_labels, n_outputs, ignore_index, strategy);
    data.val = val;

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
        data.eps_check = 1e-6;
    }
    else if (std::is_same_v<T, fp64_t>)
    {
        data.eps_check = 1e-12;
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
    const std::vector<T>& dst
)
{
    using Y = typename T::repr_t;
    for(Index i = 0; i < data.n_labels * data.n_outputs; ++i)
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
    std::vector<nntile::int64_t> labels_cpu(data.labels);

    if constexpr (run_bench)
    {
        BENCHMARK(
            "[kernel][subtract_indexed_outputs][cpu][n_labels=" +
            std::to_string(data.n_labels) +
            "][n_outputs=" + std::to_string(data.n_outputs) + "]"
        )
        {
            cpu<T>(
                data.n_labels,
                data.n_outputs,
                data.ignore_index,
                data.val,
                &labels_cpu[0],
                &dst_cpu[0]
            );
        };
    }
    else
    {
        cpu<T>(
            data.n_labels,
            data.n_outputs,
            data.ignore_index,
            data.val,
            &labels_cpu[0],
            &dst_cpu[0]
        );
        verify_results(data, dst_cpu);
    }
}

#ifdef NNTILE_USE_CUDA
// Helper function to run CUDA test and verify results
template<typename T, bool run_bench>
void run_cuda_test(TestData<T>& data)
{
    const Index num_elems = data.n_labels * data.n_outputs;
    T *dev_dst;
    nntile::int64_t *dev_labels;
    CUDA_CHECK(cudaMalloc(&dev_dst, sizeof(T) * num_elems),
               "cudaMalloc dev_dst");
    CUDA_CHECK(cudaMalloc(&dev_labels, sizeof(nntile::int64_t) * data.n_outputs),
               "cudaMalloc dev_labels");

    std::vector<T> dst_cuda(data.dst_init);
    std::vector<nntile::int64_t> labels_cuda(data.labels);

    CUDA_CHECK(cudaMemcpy(dev_dst, &dst_cuda[0], sizeof(T) * num_elems,
                          cudaMemcpyHostToDevice), "cudaMemcpy dev_dst");
    CUDA_CHECK(cudaMemcpy(dev_labels, &labels_cuda[0],
                          sizeof(nntile::int64_t) * data.n_outputs,
                          cudaMemcpyHostToDevice), "cudaMemcpy dev_labels");

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream), "cudaStreamCreate");

    if constexpr (run_bench)
    {
        BENCHMARK(
            "[kernel][subtract_indexed_outputs][cuda][n_labels=" +
            std::to_string(data.n_labels) +
            "][n_outputs=" + std::to_string(data.n_outputs) + "]"
        )
        {
            cuda<T>(
                stream,
                data.n_labels,
                data.n_outputs,
                data.ignore_index,
                data.val,
                dev_labels,
                dev_dst
            );
            cudaStreamSynchronize(stream);
        };
    }
    else
    {
        cuda<T>(
            stream,
            data.n_labels,
            data.n_outputs,
            data.ignore_index,
            data.val,
            dev_labels,
            dev_dst
        );
        CUDA_CHECK(cudaStreamSynchronize(stream), "cudaStreamSynchronize");

        CUDA_CHECK(cudaMemcpy(&dst_cuda[0], dev_dst, sizeof(T) * num_elems,
                              cudaMemcpyDeviceToHost),
                   "cudaMemcpy dst_cuda");

        verify_results(data, dst_cuda);
    }

    CUDA_CHECK(cudaFree(dev_dst), "cudaFree dev_dst");
    CUDA_CHECK(cudaFree(dev_labels), "cudaFree dev_labels");
    CUDA_CHECK(cudaStreamDestroy(stream), "cudaStreamDestroy");
}
#endif // NNTILE_USE_CUDA

// Catch2-based tests
TEMPLATE_TEST_CASE(
    "SubtractIndexedOutputs Kernel Verification",
    "[subtract_indexed_outputs]",
    fp64_t,
    fp32_t,
    fp16_t,
    bf16_t
)
{
    using T = TestType;
    // n_labels=1 is the single-label edge case; n_outputs=300 spans more
    // than one CUDA block and leaves a partial last block. ignore_index=0
    // coincides with a valid label, so the zero-fill branch must win.
    const Index n_labels = GENERATE(1, 5, 17);
    const Index n_outputs = GENERATE(1, 4, 300);
    const Index ignore_index = GENERATE(-100, 0);
    const Scalar val = GENERATE(0.0, 0.5, -1.25);
    const DataGen strategy = GENERATE(DataGen::PRESET, DataGen::RANDOM);

    auto data = get_test_input_data<T>(
        n_labels,
        n_outputs,
        ignore_index,
        val,
        strategy
    );

    // Compute reference outputs for verification
    reference_subtract_indexed_outputs(data);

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
    "SubtractIndexedOutputs Kernel Benchmark",
    "[subtract_indexed_outputs][!benchmark]",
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
    const Scalar val = GENERATE(1.0);
    const DataGen strategy = GENERATE(DataGen::PRESET);

    auto data = get_test_input_data<T>(
        n_labels,
        n_outputs,
        ignore_index,
        val,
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
