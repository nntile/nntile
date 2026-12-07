/*! @copyright (c) 2022-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *                 2023-2026    Artificial Intelligence Research Institute
 *                              (AIRI), Russia. All rights reserved.
 *
 * NNTile is software framework for fast training of big neural networks on
 * distributed-memory heterogeneous systems with GPU acceleration.
 *
 * @file include/nntile/cuda.hh
 * The vendor umbrella for a CUDA codelet: the engine's accessors of a
 * running codelet, the kernel-side CUDA helpers and the cuBLAS wrapper.
 * The other NNTile headers need no CUDA toolkit; include this one only
 * where CUDA is compiled in.
 *
 * @version 2.0.0
 * */

#pragma once

// NNTile definitions
#include <nntile/defs.h>

// Entire contents of this file is enabled iff CUDA is enabled
#ifdef NNTILE_USE_CUDA

// NNTile headers
#include <nnhaul/cuda.hh>
#include <nntile/kernel/cuda.hh>
#include <nntile/kernel/cublas.hh>

#endif // NNTILE_USE_CUDA
