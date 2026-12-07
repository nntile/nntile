/*! @copyright (c) 2022-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *                 2023-2026    Artificial Intelligence Research Institute
 *                              (AIRI), Russia. All rights reserved.
 *
 * NNTile is software framework for fast training of big neural networks on
 * distributed-memory heterogeneous systems with GPU acceleration.
 *
 * @file include/nntile/context.hh
 * NNTile context
 *
 * @version 2.0.0
 * */

#pragma once

#include <cstddef>

// NNTile definitions
#include <nntile/defs.h>

// Third-party headers
#include <nnhaul/nnhaul.hh>

// Other NNTile headers

namespace nntile
{

//! NNTile context
/*! It is a singleton that contains all the configuration for the NNTile
 * runtime. It is implemented via a singleton to ensure that entire context
 * is properly initialized before any other NNTile code is executed and that
 * entire context is properly destroyed on exit or error.
 */
class Context
{
public:
    //! Flag if the context is initialized
    int initialized = 0;

    //! Verbosity level
    int verbose;

    // //! Default value of tiling size along each named dimension
    // std::unordered_map<std::string, Index> default_tile_size;

    //! Constructor of the context
    /*! A context is initialized by this constructor or the one below.
    * @param[in] ncuda: only one CUDA worker exists. Values <= 0 select it;
    *      values > 1 are rejected. Select the GPU with
    *      ``CUDA_VISIBLE_DEVICES``; ``NNHAUL_DEVICES`` is rejected.
    * @param[in] verbose: whether verbose output is enabled
    * @param[in] cpu_cap_bytes: host memory ceiling (0 = no explicit cap)
    * @param[in] cuda_cap_bytes_each: per-device memory ceiling
    *      (0 = no explicit cap; the arena grows on demand)
    */
    Context(
        int ncuda=-1,
        int verbose=0,
        std::size_t cpu_cap_bytes=0,
        std::size_t cuda_cap_bytes_each=0
    );

    //! Constructor of the context over a worker description
    /*! The same runtime as the constructor above, over the device nodes
    * ``workers`` describes (NNHaul's ``init(const Workers&)``): their
    * kinds, caps and names. The description names exactly one compute
    * worker, whatever its kind; ``NNHAUL_DEVICES`` is rejected.
    * @param[in] workers: the device nodes of the runtime
    * @param[in] verbose: whether verbose output is enabled
    */
    Context(const ::nnhaul::Workers &workers, int verbose=0);

    //! The one owner of the "exactly one compute worker" limit
    /*! Throws std::runtime_error for ``n`` above 1 and accepts the rest;
    * the constructor that takes a count makes a value at or below 0 the
    * one default worker. NNTile 2.0 places every task of a
    * process on one compute worker: the chunked tile transport is
    * single-device, and no placement of a graph over several workers
    * exists. Lifted when multi-worker placement arrives.
    * @param[in] n: compute workers a caller asks for
    */
    static void validate_compute_worker_count(int n);

    //! Destructor of the context
    ~Context()
    {
        // It is safe to call shutdown multiple times
        shutdown();
    }

    //! Shut down the context on demand
    /*! It is safe to call this function multiple times, provided previous
     * calls did not fail.
     */
    void shutdown();
};

//! Whether a ``Context`` is initialized in this process
/*! True from the end of a successful ``Context`` constructor until its
 * ``shutdown()``: the engine is up and a second ``Context`` is rejected.
 */
bool context_initialized();

} // namespace nntile
