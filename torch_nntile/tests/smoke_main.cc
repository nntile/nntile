/*! @copyright (c) 2026-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *
 * @file torch_nntile/tests/smoke_main.cc
 * The main() of the C++ smoke tests: Catch2's session, then the engine's
 * shutdown.
 * @version 2.0.0
 */

#include <torch_nntile/runtime.hh>

#include <catch2/catch_session.hpp>

int main(int argc, char **argv)
{
    int const result = Catch::Session().run(argc, argv);
    // The engine goes down here, with the CUDA runtime alive. A context
    // left to the static destruction goes down at _dl_fini instead, after
    // exit() has run the destructors of the statics built during main and
    // after the CUDA runtime finalized: every release of that shutdown
    // fails, and any static it touches is used after its destruction.
    // (A Python program gets this teardown from torch_nntile's atexit
    // hook.)
    torch_nntile::shutdown_context();
    return result;
}
