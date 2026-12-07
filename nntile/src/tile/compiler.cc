/*! @copyright (c) 2026-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *
 * @file src/tile/compiler.cc
 * The compiler seam: the default compiler, the selection and the plugin
 * loader.
 *
 * @version 2.0.0
 * */

// SPDX-License-Identifier: MIT

#include "nntile/tile/compiler.hh"

#include <dlfcn.h>

#include <atomic>
#include <cstdlib>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>

namespace nntile::compiler
{

// A process-unique token of this library. A plugin that carries a copy of
// the library of its own (a static archive, or another build) exports
// another one, and what it hands the host would be read through another
// build's classes: the loader refuses it, as the engine's loaders refuse
// a plugin with an engine of its own.
extern "C" void const *nntile_library_identity() noexcept
{
    static int const library_token = 0;
    return &library_token;
}

namespace
{

//! The code the engine ran before the seam: each touched tensor's layout
//! derived from its axis descriptors, then the phase lowered op by op.
class DefaultCompiler final: public TensorToTileCompiler
{
  public:
    char const *name() const override
    {
        return "nntile.default";
    }

    void choose_tiling(TensorGraph const &graph,
        TensorGraph::PhaseSnapshot const &phase,
        TensorGraphTiling &tiling) const override
    {
        tiling.ensure_phase_layouts(graph, phase);
    }

    void compile_phase(TensorGraph const &graph,
        TensorGraph::PhaseSnapshot const &phase,
        std::shared_ptr<TensorGraphTiling const> tiling,
        TileGraph &tile_graph,
        TileGraphIncrementalState &state,
        TensorNodeToTileMap &tile_map) const override
    {
        append_tensor_graph_phase(graph, phase, std::move(tiling),
            tile_graph, state, tile_map);
    }
};

//! The compiler ``set_compiler`` named, or nullptr: read on every
//! compilation, written rarely.
std::atomic<TensorToTileCompiler *> &in_process()
{
    static std::atomic<TensorToTileCompiler *> pointer{nullptr};
    return pointer;
}

// Never destroyed, as the default compiler and a plugin's object are
// not: a compilation may come while other static objects go out of life.
std::mutex &load_mutex()
{
    static std::mutex *const mu = new std::mutex;
    return *mu;
}

//! One load and one create per path string per process, of the plugins
//! that pass: a refused one is not kept, and a further call opens it
//! again. The object lives in the plugin, so the handle stays open for
//! the process lifetime.
std::map<std::string, TensorToTileCompiler *> &loaded_compilers()
{
    static std::map<std::string, TensorToTileCompiler *> *const loaded =
        new std::map<std::string, TensorToTileCompiler *>;
    return *loaded;
}

} // namespace

const TensorToTileCompiler &compiler()
{
    if(TensorToTileCompiler *pointer =
        in_process().load(std::memory_order_acquire))
    {
        return *pointer;
    }
    char const *path = std::getenv("NNTILE_COMPILER");
    if(path != nullptr && *path != '\0')
    {
        return *load_compiler(path);
    }
    // Never destroyed: the selection outlives ``main``, as a plugin's
    // object does.
    static DefaultCompiler *const the_default = new DefaultCompiler;
    return *the_default;
}

void set_compiler(TensorToTileCompiler *compiler)
{
    in_process().store(compiler, std::memory_order_release);
}

TensorToTileCompiler *load_compiler(char const *path)
{
    // Reached by compiler() never: an empty knob is no value there. So
    // the caller passed the empty path itself, and the knob is not named.
    if(path == nullptr || *path == '\0')
    {
        throw std::runtime_error("nntile::compiler::load_compiler: empty path");
    }
    std::string const key(path);
    std::lock_guard<std::mutex> const lock(load_mutex());
    auto &loaded = loaded_compilers();
    auto const it = loaded.find(key);
    if(it != loaded.end())
    {
        return it->second;
    }
    // The plugin's static initializers run inside the open, and what they
    // throw is not caught: the open is declared not to throw.
    void *const handle = ::dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if(handle == nullptr)
    {
        char const *cause = ::dlerror();
        throw std::runtime_error(std::string("NNTILE_COMPILER: '") + path
            + "' does not open: " + (cause != nullptr ? cause : "?"));
    }
    // Before anything else of the plugin is asked for. A plugin linked to
    // the library the host runs exports the token from there, the host's
    // own; a plugin that carries a copy of its own, another one.
    void *const identity = ::dlsym(handle, "nntile_library_identity");
    if(identity != nullptr)
    {
        auto const identity_fn = reinterpret_cast<void const *(*)()>(identity);
        void const *token = nullptr;
        try
        {
            token = identity_fn();
        }
        catch(...)
        {
            throw std::runtime_error(std::string("NNTILE_COMPILER: '")
                + path + "' threw from nntile_library_identity");
        }
        if(token != nntile_library_identity())
        {
            throw std::runtime_error(std::string("NNTILE_COMPILER: '")
                + path + "' carries a copy of the nntile library of its "
                  "own; link the shared library the host runs");
        }
    }
    auto version_fn = reinterpret_cast<nntile_compiler_api_version_fn>(
        ::dlsym(handle, "nntile_compiler_api_version"));
    auto create_fn = reinterpret_cast<nntile_compiler_create_fn>(
        ::dlsym(handle, "nntile_create_compiler"));
    if(version_fn == nullptr || create_fn == nullptr)
    {
        std::string missing;
        if(version_fn == nullptr)
        {
            missing = "nntile_compiler_api_version";
        }
        if(create_fn == nullptr)
        {
            missing += version_fn == nullptr ? " and " : "";
            missing += "nntile_create_compiler";
        }
        throw std::runtime_error(std::string("NNTILE_COMPILER: '") + path
            + "' does not export " + missing);
    }
    std::uint32_t version = 0;
    try
    {
        version = version_fn();
    }
    catch(...)
    {
        throw std::runtime_error(std::string("NNTILE_COMPILER: '") + path
            + "' threw from nntile_compiler_api_version");
    }
    if(version != kApiVersion)
    {
        throw std::runtime_error(std::string("NNTILE_COMPILER: '") + path
            + "' implements compiler API version "
            + std::to_string(version) + ", this library expects "
            + std::to_string(kApiVersion));
    }
    TensorToTileCompiler *result = nullptr;
    try
    {
        result = create_fn();
    }
    catch(std::exception const &err)
    {
        throw std::runtime_error(std::string("NNTILE_COMPILER: '") + path
            + "' threw from nntile_create_compiler: " + err.what());
    }
    catch(...)
    {
        throw std::runtime_error(std::string("NNTILE_COMPILER: '") + path
            + "' threw a non-standard exception from "
              "nntile_create_compiler");
    }
    if(result == nullptr)
    {
        throw std::runtime_error(std::string("NNTILE_COMPILER: '") + path
            + "' returned no compiler");
    }
    loaded.emplace(key, result);
    return result;
}

} // namespace nntile::compiler
