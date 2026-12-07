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

#include <algorithm>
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

//! The checks both constructors make before anything else: the context
//! is free, and the one device is selected the supported way.
void require_context_free()
{
    if (std::getenv("NNHAUL_DEVICES") != nullptr)
    {
        throw std::runtime_error(
            "NNTile 2.0 runs on one compute worker, whatever its kind "
            "(a CUDA one is selected with CUDA_VISIBLE_DEVICES); "
            "NNHAUL_DEVICES is not supported");
    }
    if (g_context_initialized)
    {
        throw std::runtime_error("NNHaul is already initialized");
    }
}

//! The device nodes of a description, for the verbose line: "cuda x1".
std::string describe(const ::nnhaul::Workers &workers)
{
    std::string out;
    for (::nnhaul::WorkerSpec const &spec : workers.devices)
    {
        if (!out.empty())
        {
            out += ", ";
        }
        out += spec.kind + " x" + std::to_string(spec.count);
    }
    return out;
}

//! Starts NNHaul over `workers`, the act both constructors share. On
//! success the context is initialized; a throw leaves it un-initialized.
void start_context(const ::nnhaul::Workers &workers, int verbose)
{
    bool const simulate = ::nnhaul::simulation_requested();
    // Leave a cap at 0 when the caller named none: nnhaul reads 0 as
    // "unlimited", so the device arena and the host pool grow only on
    // demand. There is deliberately no automatic fraction-of-free-VRAM
    // cap: such a cap let one process grow into nearly the whole GPU
    // and starve every other process's CUDA context. A caller that
    // needs a durable budget sets NNHAUL_LIMIT_CUDA_MEM (or the
    // spec's cap) explicitly. Do NOT substitute a fraction of physical
    // RAM for the host either -- nnhaul's planning-time growth fills a
    // finite limit to the wall and faults in every page, which on a
    // large host turns the first host-pool acquire into an allocation
    // of half the machine. A caller that wants a ceiling passes
    // host_cap_bytes explicitly or sets NNHAUL_LIMIT_CPU_MEM.
#if defined(__unix__) || defined(__APPLE__)
    {
        // A preloaded copy of nnhaul (e.g. a plugin linked against the
        // static archive with RTLD_GLOBAL) could satisfy these symbols
        // with a second engine. Require the DSO that actually defines
        // nnhaul::init to be an nnhaul shared library; packaged names
        // such as libnnhaul-<hash>.so (auditwheel) are accepted. A
        // deliberately renamed preload is outside this guarantee.
        using KeptInit = void (*)(int, int, std::size_t, std::size_t);
        KeptInit const init_fn = &::nnhaul::init;
        Dl_info info{};
        if(dladdr(reinterpret_cast<void *>(init_fn), &info) == 0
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
        ::nnhaul::init(workers);
    }
    catch (...)
    {
        // Restore the raw pre-pin request: a failed init must not turn
        // an env-only NNHAUL_SIMULATE into a sticky programmatic flag.
        ::nnhaul::set_simulation_mode(prior_pin);
        throw;
    }
#ifdef NNTILE_USE_CUDA
    // CUDA codelets take the CUDA node when insert has no worker hint.
    for (::nnhaul::WorkerSpec const &spec : workers.devices)
    {
        if (spec.kind == ::nnhaul::kind_cuda)
        {
            ::nnhaul::set_default_cuda_worker(0);
            break;
        }
    }
#endif
    g_context_initialized = true;
    if (verbose > 0)
    {
        std::cout << "NNTile context is initialized (NNHaul: "
                  << describe(workers) << ")\n";
    }
}

} // namespace

bool context_initialized()
{
    return g_context_initialized;
}

void Context::validate_compute_worker_count(int n)
{
    if (n > 1)
    {
        throw std::runtime_error(
            "NNTile on NNHaul supports one compute worker, whatever its "
            "kind: the chunked tile transport is single-device. Run one "
            "process per compute worker (ncuda=1).");
    }
}

Context::Context(
    int ncuda,
    int verbose,
    std::size_t cpu_cap_bytes,
    std::size_t cuda_cap_bytes_each):
    initialized(0),
    verbose(verbose)
{
    require_context_free();
    // This constructor describes one CUDA worker and no node of another
    // kind. Worker 0 is the default CUDA worker; callers that pass
    // ncuda <= 0 still get it, otherwise a CUDA codelet with no hint
    // throws.
    validate_compute_worker_count(ncuda);
    ::nnhaul::Workers workers;
    workers.devices.push_back(::nnhaul::WorkerSpec{
        ::nnhaul::kind_cuda, ncuda < 1 ? 1 : ncuda, cuda_cap_bytes_each,
        std::string()});
    workers.host_cap_bytes = cpu_cap_bytes;
    start_context(workers, verbose);
    initialized = 1;
}

Context::Context(const ::nnhaul::Workers &workers, int verbose):
    initialized(0),
    verbose(verbose)
{
    require_context_free();
    std::size_t total = 0;
    for (::nnhaul::WorkerSpec const &spec : workers.devices)
    {
        if (spec.count > 0)
        {
            total += static_cast<std::size_t>(spec.count);
        }
    }
    // A description that names no device node, or a negative count, is
    // NNHaul's own refusal. Two compute workers are enough to refuse
    // any larger count.
    if (total > 0)
    {
        validate_compute_worker_count(
            static_cast<int>(std::min<std::size_t>(total, 2)));
    }
    start_context(workers, verbose);
    initialized = 1;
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
