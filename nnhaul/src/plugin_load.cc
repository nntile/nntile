/*! @copyright (c) 2026-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *
 * NNHaul is a task-based dynamic execution engine over N memory nodes:
 * a virtual planner builds one plan per batch from a drained snapshot,
 * and a literal executor issues exactly the planned operations on the
 * lanes of the node inventory.
 *
 * @file src/plugin_load.cc
 * The checks every plugin library gets before one of its entry points
 * is called: the NNHAUL_PLANNER loader and the NNHAUL_WORKERS loader
 * share them, so a planner and a worker kind are held to one rule —
 * a plugin shares the engine's toolchain and release.
 *
 * @version 2.0.0
 * */

// SPDX-License-Identifier: MIT

#include "plugin_load.hh"

#include <nnhaul/nnhaul.hh>

#include <dlfcn.h>
#include <string>

extern "C" void const *nnhaul_engine_identity();

namespace nnhaul
{

void *open_plugin(char const *knob, char const *path)
{
    void *handle = ::dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if(handle == nullptr)
    {
        throw Error(std::string(knob) + ": cannot load '" + path +
            "': " + ::dlerror());
    }
    // A plugin built against the static archive carries its own engine;
    // issuing its plan through this runtime would violate the one-engine
    // contract. Compare the process token before anything else runs.
    bool engine_ok = false;
    if(void *sym = ::dlsym(handle, "nnhaul_engine_identity"))
    {
        auto identity_fn = reinterpret_cast<void const *(*)()>(sym);
        engine_ok = identity_fn() == nnhaul_engine_identity();
    }
    // A static host has a null token on both sides; compare the actual
    // chunk_class implementation instead. A plugin that pulled its own
    // static engine has a different function address.
    if(void *cc = ::dlsym(handle, "_ZN6nnhaul11chunk_classEv"))
    {
        if(reinterpret_cast<void *>(cc)
            != reinterpret_cast<void *>(&::nnhaul::chunk_class))
        {
            engine_ok = false;
#ifdef NNHAUL_BUILT_SHARED
            throw Error(std::string(knob) + ": '" + path +
                "' contains its own static nnhaul engine; link the "
                "same engine build as the host");
#else
            // The host itself is static: the plugin linked the same
            // build and still carries a second engine, since a static
            // archive cannot be shared. Only the shared library can.
            throw Error(std::string(knob) + ": '" + path +
                "' contains its own static nnhaul engine beside the "
                "host's static one; a static engine cannot be shared "
                "with a plugin — link the shared libnnhaul instead");
#endif
        }
    }
    // A pre-identity static build still exports the engine's runtime
    // singleton. If it is there without our token, the plugin carries
    // its own engine; a header-only plugin exports neither and is fine.
    if(!engine_ok && ::dlsym(handle, "_ZN6nnhaul2rtE") != nullptr)
    {
        throw Error(std::string(knob) + ": '" + path +
            "' contains its own static nnhaul engine; link the "
            "shared libnnhaul instead");
    }
    return handle;
}

} // namespace nnhaul
