/*! @copyright (c) 2026-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *
 * NNHaul is a task-based dynamic execution engine over N memory nodes:
 * a virtual planner builds one plan per batch from a drained snapshot,
 * and a literal executor issues exactly the planned operations on the
 * lanes of the node inventory.
 *
 * @file tests/test_worker_version.cc
 * The worker loader refuses a library that fails one of its checks —
 * another API version (both versions named), a missing entry point, a
 * create that returns no worker, a kind whose name() throws (at the
 * loader, or at the registry), a path that is no library — and each
 * refusal names the knob, the path and the cause. No runtime, no
 * device: the checks come before any kind is registered.
 *
 * @version 2.0.0
 * */

// SPDX-License-Identifier: MIT

#include "knobs.hh"

#include <nnhaul/worker.hh>

#include <cstdio>
#include <string>
#include <vector>

namespace
{

int g_failed = 0;

//! load_worker(path) must throw nnhaul::Error, with every `expected`
//! piece of text in it.
void refused(char const *path, std::vector<char const *> const &expected)
{
    bool threw = false;
    std::string what;
    try
    {
        (void) nnhaul::load_worker(path);
    }
    catch(nnhaul::Error const &e)
    {
        threw = true;
        what = e.what();
    }
    if(!threw)
    {
        std::fprintf(stderr, "the loader accepted '%s'\n", path);
        g_failed += 1;
        return;
    }
    for(char const *piece : expected)
    {
        if(what.find(piece) == std::string::npos)
        {
            std::fprintf(stderr, "refusal of '%s' lacks \"%s\": %s\n", path,
                piece, what.c_str());
            g_failed += 1;
        }
    }
    std::printf("worker_version: refused (%s)\n", what.c_str());
}

//! After a refusal nothing is registered: an execute-mode init finds
//! no such kind and leaves no runtime behind.
void nothing_registered()
{
    nnhaul::set_simulation_mode(false);
    bool threw = false;
    std::string what;
    try
    {
        nnhaul::init(nnhaul::Workers{
            {nnhaul::WorkerSpec{"bad", 1, 0, ""}}, 0});
    }
    catch(nnhaul::Error const &e)
    {
        threw = true;
        what = e.what();
    }
    if(!threw)
    {
        std::fprintf(stderr, "init started a runtime over a refused kind\n");
        g_failed += 1;
    }
    // The refusal is the registry's own: no kind named "bad" is there.
    // (A build without the CUDA kind has no kind registered at all, and
    // says so in its own words.)
    if(what.find("no worker kind 'bad' is registered") == std::string::npos
            && what.find("no device kind is registered")
                == std::string::npos)
    {
        std::fprintf(stderr, "init's refusal is not the missing kind: %s\n",
            what.c_str());
        g_failed += 1;
    }
    threw = false;
    try
    {
        (void) nnhaul::host_worker();
    }
    catch(nnhaul::Error const &)
    {
        threw = true;
    }
    if(!threw)
    {
        std::fprintf(stderr, "a refused description left a runtime\n");
        g_failed += 1;
    }
}

} // namespace

int main()
{
    // The refusals below are the loader's own and an executing init()'s:
    // a library the environment names would be loaded first, at the init
    // below, and a simulated runtime refuses another way.
    forget_runtime_knobs();

    // A kind built for another API version.
    refused(NNHAUL_BAD_WORKER_VERSION,
        {"NNHAUL_WORKERS", NNHAUL_BAD_WORKER_VERSION, "999", "expects 1"});
    // A library without the two entry points.
    refused(NNHAUL_BAD_WORKER_EXPORTS,
        {"does not export nnhaul_worker_api_version and "
         "nnhaul_create_worker"});
    // A create that returns no worker.
    refused(NNHAUL_BAD_WORKER_NULL, {"returned no worker"});
    // A kind whose name() throws: the loader's refusal, and the kind
    // released (it was the loader's from the create on).
    refused(NNHAUL_BAD_WORKER_NAME,
        {"NNHAUL_WORKERS", NNHAUL_BAD_WORKER_NAME,
         "threw from its kind's name()", "is broken"});
    // ... and at the registry's second ask of it.
    refused(NNHAUL_BAD_WORKER_NAME_TWICE,
        {"NNHAUL_WORKERS", NNHAUL_BAD_WORKER_NAME_TWICE,
         "threw at the registry (which asks the kind's name() again)",
         "is broken"});
    // A path that is no library at all.
    refused(NNHAUL_NO_SUCH_WORKER, {"cannot load", NNHAUL_NO_SUCH_WORKER});
    // An empty path names nothing.
    refused("", {"NNHAUL_WORKERS", "empty library path"});

    nothing_registered();

    if(g_failed != 0)
    {
        std::fprintf(stderr, "worker_version: %d check(s) failed\n",
            g_failed);
        return 1;
    }
    std::printf("worker_version: all checks passed\n");
    return 0;
}
