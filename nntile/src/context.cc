/*! @copyright (c) 2022-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *                 2023-2026    Artificial Intelligence Research Institute
 *                              (AIRI), Russia. All rights reserved.
 *
 * @file src/context.cc
 * Context init and shutdown on the NNHaul runtime.
 * @version 2.0.0
 */

#include "nntile/context.hh"
#include "nntile/defs.h"


#include <cstdio>
#include <dlfcn.h>
#include <link.h>
#include <string>
#include <nnhaul/nnhaul.hh>

#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <thread>

namespace nntile
{

namespace
{

//! Set by the ``Context`` constructor, cleared by ``Context::shutdown()``.
bool g_context_initialized = false;

} // namespace

bool context_initialized()
{
    return g_context_initialized;
}

#ifdef NNTILE_USE_CUDA
#endif // NNTILE_USE_CUDA

Context::Context(
    int ncuda,
    int verbose,
    std::size_t cpu_cap_bytes,
    std::size_t cuda_cap_bytes_each):
    initialized(0),
    verbose(verbose)
{
    if (std::getenv("NNHAUL_DEVICES") != nullptr)
    {
        throw std::runtime_error(
            "NNTile 2.0 runs on one CUDA device selected by "
            "CUDA_VISIBLE_DEVICES; NNHAUL_DEVICES is not supported");
    }
    if (g_context_initialized)
    {
        throw std::runtime_error("NNHaul is already initialized");
    }
    // libnnhaul is GPU-only: it creates one CUDA worker and no CPU
    // worker. Worker 0 is the default CUDA worker; callers that pass
    // ncuda <= 0 still get it, otherwise a CUDA codelet with no hint
    // throws.
    if (ncuda < 1)
    {
        ncuda = 1;
    }
    if (ncuda > 1)
    {
        throw std::runtime_error(
            "NNTile on NNHaul supports one CUDA worker: the chunked tile "
            "transport is single-device. Run one process per GPU (ncuda=1).");
    }
    bool const simulate = ::nnhaul::simulation_requested();
    // Leave cuda_cap_bytes_each == 0 when the caller named none: nnhaul
    // reads 0 as "unlimited", so the device arena grows only on demand
    // and stops at the first failed cudaMalloc. There is deliberately no
    // automatic fraction-of-free-VRAM cap: such a cap let one process
    // grow into nearly the whole GPU and starve every other process's
    // CUDA context. A caller that needs a durable budget sets
    // NNHAUL_LIMIT_CUDA_MEM (or passes cuda_cap_bytes_each) explicitly.
    // Leave cpu_cap_bytes == 0 when the caller named none: nnhaul reads
    // 0 as "unlimited", i.e. the host pool grows only on demand and has
    // no soft wall to seek. Do NOT substitute a fraction of physical RAM
    // here -- nnhaul's planning-time growth fills a finite limit to the
    // wall and faults in every page, which on a large host turns the
    // first host-pool acquire into an allocation of half the machine.
    // A caller that wants a ceiling passes cpu_cap_bytes explicitly or
    // sets NNHAUL_LIMIT_CPU_MEM.
#if defined(__unix__) || defined(__APPLE__)
    {
        // A preloaded copy of nnhaul (e.g. a plugin linked against the
        // static archive with RTLD_GLOBAL) could satisfy these symbols
        // with a second engine. Require the DSO that actually defines
        // nnhaul::init to be an nnhaul shared library; packaged names
        // such as libnnhaul-<hash>.so (auditwheel) are accepted. A
        // deliberately renamed preload is outside this guarantee.
        Dl_info info{};
        if(dladdr(reinterpret_cast<void *>(&::nnhaul::init), &info) == 0
            || info.dli_fname == nullptr)
        {
            throw std::runtime_error(
                "nntile: cannot identify the DSO providing NNHaul");
        }
        std::string const dso(info.dli_fname);
        std::string const base = dso.substr(dso.find_last_of('/') + 1);
        if(base.rfind("libnnhaul", 0) != 0)
        {
            throw std::runtime_error(
                "nntile: NNHaul symbols resolve to '" + dso
                + "', not an nnhaul shared library; a preloaded copy of "
                  "the engine would run a second instance");
        }
    }
#endif
    // Pin the mode we decided above, so a concurrent setter cannot make
    // the engine disagree with the CUDA-probe decision.
    bool const prior_pin = ::nnhaul::simulation_mode_pinned();
    ::nnhaul::set_simulation_mode(simulate);
    try
    {
        ::nnhaul::init(
            0,
            ncuda,
            cpu_cap_bytes,
            cuda_cap_bytes_each);
    }
    catch (...)
    {
        // Restore the raw pre-pin request: a failed init must not turn
        // an env-only NNHAUL_SIMULATE into a sticky programmatic flag.
        ::nnhaul::set_simulation_mode(prior_pin);
        throw;
    }
#ifdef NNTILE_USE_CUDA
    // CUDA codelets take this worker when insert has no worker hint.
    ::nnhaul::set_default_cuda_worker(0);
#endif
    g_context_initialized = true;
    initialized = 1;
    if (verbose > 0)
    {
        std::cout << "NNTile context is initialized (NNHaul: ncuda="
                  << ncuda << ")\n";
    }
}

void Context::shutdown()
{
    if (initialized == 0)
    {
        return;
    }
    try
    {
        ::nnhaul::wait();
    }
    catch (std::exception const &e)
    {
        // Teardown must not rethrow from a destructor path; the fault
        // was already latched by the engine and is reported here.
        std::fprintf(stderr, "nntile: NNHaul teardown: %s\n", e.what());
    }
    ::nnhaul::shutdown();
    g_context_initialized = false;
    initialized = 0;
}

} // namespace nntile
