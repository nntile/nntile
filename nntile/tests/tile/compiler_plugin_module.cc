/*! @copyright (c) 2026-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *                2023-2026    Artificial Intelligence Research Institute
 *                              (AIRI), Russia. All rights reserved.
 *
 * NNTile is software framework for fast training of big neural networks on
 * distributed-memory heterogeneous systems with GPU acceleration.
 *
 * @file nntile/tests/tile/compiler_plugin_module.cc
 * Compiler plugins for tests_tile_compiler_plugin, one per build of this
 * file (NNTILE_TEST_COMPILER_FAULT): the example plugin (0), which keeps
 * the tree's own rule and lowering under a name of its own and counts what
 * it is asked for; nine the loader must refuse: another API version (1),
 * no create entry point (2), a create that returns no compiler (3), a
 * create that throws a standard exception (4), one that throws a
 * non-standard exception (5), a version function that throws (6), a
 * plugin that carries a copy of the library of its own (7), one
 * whose token function throws (8), one with neither entry point (9);
 * one it cannot refuse, whose static initializer throws (10): the process
 * ends in the open; and two that ask what the header says of the loader:
 * one whether its lock is held while a plugin runs (11), and one that
 * links no nntile library, so that it has no token to be told by (12).
 *
 * @version 2.0.0
 * */

// SPDX-License-Identifier: MIT

#include <nntile/tile/compiler.hh>

#include <dlfcn.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <thread>
#include <utility>

#ifndef NNTILE_TEST_COMPILER_FAULT
#error "NNTILE_TEST_COMPILER_FAULT must be defined: 0 to 12"
#endif

// The builds whose create hands back the example compiler.
#if NNTILE_TEST_COMPILER_FAULT <= 1 \
    || (NNTILE_TEST_COMPILER_FAULT >= 6 && NNTILE_TEST_COMPILER_FAULT <= 8) \
    || NNTILE_TEST_COMPILER_FAULT == 11
namespace
{

//! What the example plugin has been asked for, each: read by the test
//! through the readers its build exports.
std::atomic<int> creates{0};
std::atomic<int> tiling_choices{0};
std::atomic<int> compiled_phases{0};

//! The example plugin: the default compiler's two steps under its own
//! name.
class Example final: public nntile::compiler::TensorToTileCompiler
{
  public:
    char const *name() const override
    {
        return "nntile.test_plugin";
    }

    void choose_tiling(nntile::TensorGraph const &graph,
        nntile::TensorGraph::PhaseSnapshot const &phase,
        nntile::TensorGraphTiling &tiling) const override
    {
        tiling_choices.fetch_add(1, std::memory_order_relaxed);
        tiling.ensure_phase_layouts(graph, phase);
    }

    void compile_phase(nntile::TensorGraph const &graph,
        nntile::TensorGraph::PhaseSnapshot const &phase,
        std::shared_ptr<nntile::TensorGraphTiling const> tiling,
        nntile::TileGraph &tile_graph,
        nntile::TileGraphIncrementalState &state,
        nntile::TensorNodeToTileMap &tile_map) const override
    {
        compiled_phases.fetch_add(1, std::memory_order_relaxed);
        nntile::append_tensor_graph_phase(graph, phase, std::move(tiling),
            tile_graph, state, tile_map);
    }
};

Example g_example;

//! This build's create: the example, counted.
nntile::compiler::TensorToTileCompiler *create_example()
{
    creates.fetch_add(1, std::memory_order_relaxed);
    return &g_example;
}

} // namespace
#endif

#if NNTILE_TEST_COMPILER_FAULT == 0
// The example plugin, and the readers of its three counts.
extern "C" std::uint32_t nntile_compiler_api_version()
{
    return nntile::compiler::kApiVersion;
}
extern "C" nntile::compiler::TensorToTileCompiler *nntile_create_compiler()
{
    return create_example();
}
extern "C" int nntile_test_compiler_creates()
{
    return creates.load();
}
extern "C" int nntile_test_compiler_tiling_choices()
{
    return tiling_choices.load();
}
extern "C" int nntile_test_compiler_compiled_phases()
{
    return compiled_phases.load();
}
#elif NNTILE_TEST_COMPILER_FAULT == 1
// Another API version. Its version function counts how often it is
// asked: a refused plugin is asked again at every load of its path.
namespace
{
std::atomic<int> version_asks{0};
}
extern "C" std::uint32_t nntile_compiler_api_version()
{
    version_asks.fetch_add(1, std::memory_order_relaxed);
    return nntile::compiler::kApiVersion + 1;
}
extern "C" int nntile_test_compiler_version_asks()
{
    return version_asks.load();
}
extern "C" nntile::compiler::TensorToTileCompiler *nntile_create_compiler()
{
    return create_example();
}
#elif NNTILE_TEST_COMPILER_FAULT == 2
// No create entry point.
extern "C" std::uint32_t nntile_compiler_api_version()
{
    return nntile::compiler::kApiVersion;
}
#elif NNTILE_TEST_COMPILER_FAULT == 3
// A create that returns no compiler.
extern "C" std::uint32_t nntile_compiler_api_version()
{
    return nntile::compiler::kApiVersion;
}
extern "C" nntile::compiler::TensorToTileCompiler *nntile_create_compiler()
{
    return nullptr;
}
#elif NNTILE_TEST_COMPILER_FAULT == 4
// A create that throws a standard exception.
extern "C" std::uint32_t nntile_compiler_api_version()
{
    return nntile::compiler::kApiVersion;
}
extern "C" nntile::compiler::TensorToTileCompiler *nntile_create_compiler()
{
    throw std::runtime_error("the test plugin's create refuses");
}
#elif NNTILE_TEST_COMPILER_FAULT == 5
// A create that throws a non-standard exception.
extern "C" std::uint32_t nntile_compiler_api_version()
{
    return nntile::compiler::kApiVersion;
}
extern "C" nntile::compiler::TensorToTileCompiler *nntile_create_compiler()
{
    throw 7;
}
#elif NNTILE_TEST_COMPILER_FAULT == 6
// A version function that throws.
extern "C" nntile::compiler::TensorToTileCompiler *nntile_create_compiler()
{
    return create_example();
}
extern "C" std::uint32_t nntile_compiler_api_version()
{
    throw std::runtime_error("the test plugin's version refuses");
}
#elif NNTILE_TEST_COMPILER_FAULT == 7
// A copy of the library of the plugin's own: fit in every other way, but
// it exports a token of its own, as a plugin that carries another build
// of the library does.
extern "C" void const *nntile_library_identity()
{
    static int const own_token = 0;
    return &own_token;
}
extern "C" std::uint32_t nntile_compiler_api_version()
{
    return nntile::compiler::kApiVersion;
}
extern "C" nntile::compiler::TensorToTileCompiler *nntile_create_compiler()
{
    return create_example();
}
#elif NNTILE_TEST_COMPILER_FAULT == 8
// A token function that throws.
extern "C" void const *nntile_library_identity()
{
    throw std::runtime_error("the test plugin's token refuses");
}
extern "C" std::uint32_t nntile_compiler_api_version()
{
    return nntile::compiler::kApiVersion;
}
extern "C" nntile::compiler::TensorToTileCompiler *nntile_create_compiler()
{
    return create_example();
}
#elif NNTILE_TEST_COMPILER_FAULT == 9
// Neither entry point: the library opens and exports nothing the loader
// asks for.
#elif NNTILE_TEST_COMPILER_FAULT == 10
// A static initializer that throws: the library does not finish opening,
// and nothing catches it.
namespace
{
struct RefusesToInitialize
{
    RefusesToInitialize()
    {
        throw std::runtime_error("the test plugin's initializer refuses");
    }
};
RefusesToInitialize const g_refuses;
} // namespace
#elif NNTILE_TEST_COMPILER_FAULT == 11
// A plugin that asks whether the loader's lock is held while it runs. At
// the places the header names (the static initializer, the token, the
// version function, the create function, which calls back twice: by a load
// and through the knob), a thread of its own calls back into the loader
// and is given a third of a second to return; a reader says at which
// places it was still waiting when the place ended. The calls are
// loads of a plugin already loaded, which need no open of their own: were
// the lock not held, each would return at once. Left waiting, the thread
// goes on once the load that ran its place is over. The token this build
// exports hands the host's own back, that the loader go on to ask the
// rest.
namespace
{
std::atomic<int> waited{0};

void call_back(int place, char const *path)
{
    std::shared_ptr<std::atomic<bool>> returned =
        std::make_shared<std::atomic<bool>>(false);
    std::thread probe([path, returned] {
        try
        {
            if(path != nullptr)
            {
                (void)nntile::compiler::load_compiler(path);
            }
            else
            {
                (void)nntile::compiler::compiler();
            }
        }
        catch(...)
        {
        }
        returned->store(true, std::memory_order_relaxed);
    });
    for(int i = 0; i < 300 && !returned->load(std::memory_order_relaxed);
        ++i)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    if(!returned->load(std::memory_order_relaxed))
    {
        waited.fetch_or(place, std::memory_order_relaxed);
    }
    probe.detach();
}

struct ProbeTheOpen
{
    ProbeTheOpen()
    {
        call_back(1, NNTILE_TEST_COMPILER_OTHER);
    }
} const g_probe_the_open;
} // namespace

extern "C" void const *nntile_library_identity()
{
    call_back(16, NNTILE_TEST_COMPILER_OTHER);
    // The host's token: its function is in the global scope, this build's
    // own in the handle only.
    using Identity = void const *(*)();
    Identity const host = reinterpret_cast<Identity>(
        ::dlsym(RTLD_DEFAULT, "nntile_library_identity"));
    return host == nullptr ? nullptr : host();
}
extern "C" std::uint32_t nntile_compiler_api_version()
{
    call_back(32, NNTILE_TEST_COMPILER_OTHER);
    return nntile::compiler::kApiVersion;
}
extern "C" nntile::compiler::TensorToTileCompiler *nntile_create_compiler()
{
    call_back(2, NNTILE_TEST_COMPILER_OTHER);
    // Through the knob, which the test has name the plugin already
    // loaded: compiler() comes back to the loader for it.
    call_back(4, nullptr);
    return create_example();
}
extern "C" int nntile_test_compiler_waited()
{
    return waited.load();
}
extern "C" int nntile_test_compiler_control()
{
    // The same call back with no load running. It has to return inside its
    // window: where it does not, the machine is too slow for the others to
    // say anything, and the test fails on this.
    call_back(8, NNTILE_TEST_COMPILER_OTHER);
    return waited.load();
}
#elif NNTILE_TEST_COMPILER_FAULT == 12
// A plugin that links no nntile library at all, so that it has no token
// to export: outside the check that tells a copy of the library, as the
// header says. Its compiler lays out nothing and lowers nothing, for it
// has no rule and no lowering to call.
namespace
{
class LinksNothing final: public nntile::compiler::TensorToTileCompiler
{
  public:
    char const *name() const override
    {
        return "nntile.test_links_nothing";
    }

    void choose_tiling(nntile::TensorGraph const &,
        nntile::TensorGraph::PhaseSnapshot const &,
        nntile::TensorGraphTiling &) const override
    {
    }

    void compile_phase(nntile::TensorGraph const &,
        nntile::TensorGraph::PhaseSnapshot const &,
        std::shared_ptr<nntile::TensorGraphTiling const>,
        nntile::TileGraph &, nntile::TileGraphIncrementalState &,
        nntile::TensorNodeToTileMap &) const override
    {
    }
};

LinksNothing g_links_nothing;
} // namespace

extern "C" std::uint32_t nntile_compiler_api_version()
{
    return nntile::compiler::kApiVersion;
}
extern "C" nntile::compiler::TensorToTileCompiler *nntile_create_compiler()
{
    return &g_links_nothing;
}
#else
#error "NNTILE_TEST_COMPILER_FAULT must be 0 to 12"
#endif
