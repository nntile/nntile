/*! @copyright (c) 2022-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *                 2023-2026    Artificial Intelligence Research Institute
 *                              (AIRI), Russia. All rights reserved.
 *
 * NNTile is software framework for fast training of big neural networks on
 * distributed-memory heterogeneous systems with GPU acceleration.
 *
 * @file nntile/tests/context_fixture.hh
 * Catch2 fixture providing Context for graph tests.
 *
 * @version 2.0.0
 * */

#pragma once

#include "nntile/context.hh"

#include <cstdlib>
#include <string>
#include <unistd.h>

namespace nntile
{
namespace test
{

//! Catch2 fixture that constructs Context with named constexpr parameters
struct ContextFixture
{
    static constexpr int n_cuda = 0;

    Context context;

    ContextFixture()
        : context(n_cuda)
    {
    }
};

//! Catch2 fixture for a simulate-only context: no device is probed,
//! plans are built and timed, and nothing executes. The mode is pinned
//! before the context starts, as torch_nntile.init_context(simulate=True)
//! does; the pinned request ends with the context.
struct SimulatedContextFixture
{
    //! The scratch profile a simulated runtime saves at shutdown once a
    //! test edited it: never a developer's default file. Named by
    //! NNHAUL_PROFILE_PATH when the environment names none; the runtime
    //! reads the knob at init. Declared before the context, so it goes
    //! after it: the context's shutdown saves the profile, then this
    //! removes the file and the knob with it.
    struct ScratchProfile
    {
        // Empty: the environment named the profile, and it stays.
        std::string path;

        ScratchProfile()
        {
            if (std::getenv("NNHAUL_PROFILE_PATH") == nullptr)
            {
                path = "/tmp/nntile-simulated-"
                    + std::to_string(static_cast<long>(::getpid()))
                    + ".profile";
                (void) ::unlink(path.c_str());
                (void) ::setenv("NNHAUL_PROFILE_PATH", path.c_str(), 1);
            }
        }

        ~ScratchProfile()
        {
            if (!path.empty())
            {
                (void) ::unlink(path.c_str());
                (void) ::unsetenv("NNHAUL_PROFILE_PATH");
            }
        }
    } scratch_profile;

    //! Pins the simulate-only mode before `context` starts.
    bool const pinned = [] {
        ::nnhaul::set_simulation_mode(true);
        return true;
    }();

    Context context{0};

    SimulatedContextFixture() = default;
    ~SimulatedContextFixture() = default;

    SimulatedContextFixture(SimulatedContextFixture const &) = delete;
    SimulatedContextFixture &operator=(SimulatedContextFixture const &) = delete;
};

//! Catch2 fixture for CUDA tests (n_cuda=1)
struct CudaContextFixture
{
    static constexpr int n_cuda = 1;

    Context context;

    CudaContextFixture()
        : context(n_cuda)
    {
    }
};

} // namespace test
} // namespace nntile
