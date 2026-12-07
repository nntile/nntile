/*! @copyright (c) 2026-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *                2023-2026    Artificial Intelligence Research Institute
 *                              (AIRI), Russia. All rights reserved.
 *
 * NNTile is software framework for fast training of big neural networks on
 * distributed-memory heterogeneous systems with GPU acceleration.
 *
 * @file nntile/tests/tile/compiler_plugin.cc
 * The compiler seam of nntile/tile/compiler.hh: the selection, by every
 * way there is to name a compiler, from several threads too; the refusals
 * of an unfit plugin; the loader's lock under a plugin's own code, and a
 * plugin with no token outside the check for a copy of the library; what
 * the seam promises of a tiling and of a phase, and that the whole-graph
 * builder asks no compiler;
 * the default compiler's TileGraph beside the one the two calls the
 * engine made before the seam still build; the map and the state after a
 * phase, holding each tensor it touched; an upload buffer's single tile,
 * and the refusals of none and of several; a download buffer laid out in
 * the phase that gathers into it; the example plugin's tiles through
 * Runtime, executed (a CUDA build) and simulated; the engine's own
 * session, asking the selected compiler, reporting an unfit one as its
 * own error and the compiler's own throw as the phase's fault; and, in a
 * child process, the one plugin the loader cannot refuse. Every case
 * sets the whole selection before it compiles: none depends on what an
 * earlier case left.
 *
 * @version 2.0.0
 * */

#include "context_fixture.hh"

#include <nntile/constants.hh>
#include <nntile/defs.h>
#include <nntile/phase_session.hh>
#include <nntile/tensor.hh>
#include <nntile/tile.hh>
#include <nntile/runtime.hh>
#include <nntile/tensor/ops/add.hh>
#include <nntile/tensor/ops/fill.hh>
#include <nntile/tensor/ops/gemm.hh>
#include <nntile/tensor/ops/relu.hh>
#include <nntile/tensor/phase_codec.hh>
#include <nntile/tile/compiler.hh>
#include <nntile/tile/lower_staging_tensor.hh>

#include <nnhaul/profile.hh>

// The CUDA runtime is needed by the executed case only; it exists when
// the CUDA kind is built.
#ifdef NNTILE_USE_CUDA
#include <cuda_runtime.h>
#endif

#include <catch2/catch_test_macros.hpp>

#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

using namespace nntile;
namespace compiler = nntile::compiler;
namespace gt = nntile::tensor;

namespace
{

//! The default rule and lowering, called the way the engine called them
//! before the seam.
void default_tiling(TensorGraph const &graph,
    TensorGraph::PhaseSnapshot const &phase, TensorGraphTiling &tiling)
{
    tiling.ensure_phase_layouts(graph, phase);
}

void default_phase(TensorGraph const &graph,
    TensorGraph::PhaseSnapshot const &phase,
    std::shared_ptr<TensorGraphTiling const> tiling, TileGraph &tile_graph,
    TileGraphIncrementalState &state, TensorNodeToTileMap &tile_map)
{
    append_tensor_graph_phase(graph, phase, std::move(tiling), tile_graph,
        state, tile_map);
}

//! The two calls the engine made at its compile site before the seam, as
//! they were written. Not a compiler: it has the seam's two steps only.
struct BeforeTheSeam
{
    void choose_tiling(TensorGraph const &graph,
        TensorGraph::PhaseSnapshot const &phase,
        TensorGraphTiling &tiling) const
    {
        default_tiling(graph, phase, tiling);
    }

    void compile_phase(TensorGraph const &graph,
        TensorGraph::PhaseSnapshot const &phase,
        std::shared_ptr<TensorGraphTiling const> tiling,
        TileGraph &tile_graph, TileGraphIncrementalState &state,
        TensorNodeToTileMap &tile_map) const
    {
        default_phase(graph, phase, std::move(tiling), tile_graph, state,
            tile_map);
    }
};

//! An in-process compiler: what a host hands to ``set_compiler``.
class InProcess final: public compiler::TensorToTileCompiler
{
  public:
    char const *name() const override
    {
        return "test.in_process";
    }

    void choose_tiling(TensorGraph const &graph,
        TensorGraph::PhaseSnapshot const &phase,
        TensorGraphTiling &tiling) const override
    {
        default_tiling(graph, phase, tiling);
    }

    void compile_phase(TensorGraph const &graph,
        TensorGraph::PhaseSnapshot const &phase,
        std::shared_ptr<TensorGraphTiling const> tiling,
        TileGraph &tile_graph, TileGraphIncrementalState &state,
        TensorNodeToTileMap &tile_map) const override
    {
        default_phase(graph, phase, std::move(tiling), tile_graph, state,
            tile_map);
    }
};

//! What the engine keeps a phase's state and map for, read after the
//! phase: for every tensor in ``touched``, the map holds the tiles the
//! tile graph has for it, as many as its layout has, and the state the
//! same tiles with the layout's fingerprint, by which a later phase knows
//! the tensor as tiled already. False where one is not so.
bool tiles_are_kept(TileGraph const &tile_graph,
    TensorGraphTiling const &tiling, TileGraphIncrementalState const &state,
    TensorNodeToTileMap const &tile_map,
    std::initializer_list<TensorGraph::TensorNode const *> touched)
{
    for(TensorGraph::TensorNode const *t: touched)
    {
        TensorAxisLayout const *const layout = tiling.find(t);
        TileGraph::TensorDescriptor const *const descriptor =
            tile_graph.get_tensor_descriptor(t);
        std::vector<TileGraph::TileNode *> const *const in_map =
            tile_map.try_get(t);
        std::vector<TileGraph::TileNode *> const *const in_state =
            state.tensor_to_tiles.try_get(t);
        std::uint64_t const *const fingerprint =
            state.tensor_layout_fp.try_get(t);
        if(layout == nullptr || descriptor == nullptr || in_map == nullptr
                || in_state == nullptr || fingerprint == nullptr)
        {
            return false;
        }
        if(static_cast<Index>(in_map->size()) != layout->grid_volume()
                || *in_map != descriptor->tiles
                || *in_state != *in_map
                || *fingerprint != layout->layout_fingerprint_hash())
        {
            return false;
        }
    }
    return true;
}

//! The map's tiles of ``node``: none where it holds none.
std::vector<TileGraph::TileNode *> tiles_in(TensorNodeToTileMap const &tile_map,
    TensorGraph::TensorNode const *node)
{
    std::vector<TileGraph::TileNode *> const *const tiles =
        tile_map.try_get(node);
    return tiles != nullptr ? *tiles : std::vector<TileGraph::TileNode *>{};
}

//! The two phases' outcome: the tile graph as text, read while the graphs
//! live; whether it is bound to the tiling; whether the map and the state
//! hold after each phase what the engine reads of them.
struct TwoPhases
{
    std::string graph;
    bool bound = true;
    bool mapped = true;
};

//! Two phases through ``compiler_``, the way the engine compiles them: one
//! tiling for the session, one tile graph whose state and map carry over
//! from the first phase to the second, as at the engine's sites. c = a + b,
//! then e = c + d with d new in the second phase.
template<typename Compiler>
TwoPhases two_phases_quietly(Compiler const &compiler_)
{
    TwoPhases run;
    TensorGraph tg("compiler_two_phases");
    TensorRef a = tg.data({6});
    a->set_name("a");
    TensorRef b = tg.data({6});
    b->set_name("b");
    TensorRef c = TensorRef::adopt(gt::add(Scalar(1.0f), a, Scalar(1.0f), b));
    c->set_name("c");
    std::shared_ptr<TensorGraphTiling> const tiling =
        std::make_shared<TensorGraphTiling>();
    TileGraph tile_graph("compiler_two_phases_tiles");
    TileGraphIncrementalState state;
    TensorNodeToTileMap tile_map;
    TensorGraph::PhaseSnapshot const phase1 = tg.seal_phase();
    compiler_.choose_tiling(tg, phase1, *tiling);
    compiler_.compile_phase(tg, phase1, tiling, tile_graph, state, tile_map);
    // The tile graph is bound to the tiling the phase was lowered with.
    run.bound = run.bound && tile_graph.tiling_scheme() == tiling.get();
    // The map and the state hold the three tensors the phase touched.
    run.mapped = run.mapped
        && tiles_are_kept(tile_graph, *tiling, state, tile_map,
            {a.get(), b.get(), c.get()});
    // What the engine keeps of c for the second phase, which touches c
    // again.
    std::vector<TileGraph::TileNode *> const c_tiles =
        tiles_in(tile_map, c.get());

    TensorRef d = tg.data({6});
    d->set_name("d");
    TensorRef e = TensorRef::adopt(gt::add(Scalar(1.0f), c, Scalar(1.0f), d));
    e->set_name("e");
    TensorGraph::PhaseSnapshot const phase2 = tg.seal_phase();
    compiler_.choose_tiling(tg, phase2, *tiling);
    compiler_.compile_phase(tg, phase2, tiling, tile_graph, state, tile_map);
    run.bound = run.bound && tile_graph.tiling_scheme() == tiling.get();
    // After the second phase all five tensors are held, the first phase's
    // two that it did not touch too, and c with the tiles it kept: five
    // tile groups in all were handed out, one per tensor.
    run.mapped = run.mapped
        && tiles_are_kept(tile_graph, *tiling, state, tile_map,
            {a.get(), b.get(), c.get(), d.get(), e.get()})
        && c_tiles.size() == 1 && tiles_in(tile_map, c.get()) == c_tiles
        && state.next_tile_group_id == 5;
    run.graph = tile_graph.to_string();
    return run;
}

//! The same, asserted on the test's own thread.
template<typename Compiler>
std::string two_phases(Compiler const &compiler_)
{
    TwoPhases const run = two_phases_quietly(compiler_);
    REQUIRE(run.bound);
    REQUIRE(run.mapped);
    return run.graph;
}

//! The graph of the executed and the simulated cases, the one of
//! simulate_graph.cc: c = A @ B, d = c + x, e = relu(d); one tile per
//! tensor, 16x16 fp32 (1024 bytes).
struct SmallGraph
{
    TensorGraph tg{"compiler_graph"};
    TensorRef a = tg.data({16, 16}, DataType::FP32);
    TensorRef b = tg.data({16, 16}, DataType::FP32);
    TensorRef x = tg.data({16, 16}, DataType::FP32);
    TensorRef c = TensorRef::adopt(
        gt::gemm(a, b, Scalar(1.0f), false, false, 1, 0));
    TensorRef d = TensorRef::adopt(gt::add(Scalar(1.0f), c, Scalar(1.0f), x));
    TensorRef e = TensorRef::adopt(gt::relu(d));
};

//! Binds the graph's three inputs and runs it. The vectors must outlive
//! the run.
struct Inputs
{
    std::vector<float> a = std::vector<float>(256, 0.01f);
    std::vector<float> b = std::vector<float>(256, 0.02f);
    std::vector<float> x = std::vector<float>(256, 0.03f);
};

void run(Runtime &runtime, SmallGraph &g, Inputs const &in)
{
    runtime.bind_data(g.a, in.a);
    runtime.bind_data(g.b, in.b);
    runtime.bind_data(g.x, in.x);
    runtime.execute();
    runtime.wait();
}

//! The graph's one phase through ``compiler_``: the engine's compile site
//! on a fresh session. The tile graph is the caller's, for its tiles
//! point back into it.
template<typename Compiler>
void lower(SmallGraph &g, Compiler const &compiler_,
    TileGraph &tile_graph)
{
    TensorGraph::PhaseSnapshot const phase = g.tg.seal_phase();
    std::shared_ptr<TensorGraphTiling> const tiling =
        std::make_shared<TensorGraphTiling>();
    compiler_.choose_tiling(g.tg, phase, *tiling);
    TileGraphIncrementalState state;
    TensorNodeToTileMap tile_map;
    compiler_.compile_phase(g.tg, phase, tiling, tile_graph, state,
        tile_map);
    REQUIRE(tile_graph.tiling_scheme() == tiling.get());
    // What the engine reads after the phase, for each of the six tensors.
    REQUIRE(tiles_are_kept(tile_graph, *tiling, state, tile_map,
        {g.a.get(), g.b.get(), g.x.get(), g.c.get(), g.d.get(), g.e.get()}));
}

//! The example plugin selected, the way a process selects one before it
//! has a compiler of its own: the knob names it.
compiler::TensorToTileCompiler const &select_plugin()
{
    compiler::set_compiler(nullptr);
    ::setenv("NNTILE_COMPILER", NNTILE_TEST_COMPILER_PLUGIN, 1);
    return compiler::compiler();
}

//! The example plugin's three counts: its creations, then the tilings and
//! the phases it was asked for, through the readers it exports. The
//! library is opened again by its path, which is the handle the loader's
//! dlopen made: the counts of the object in use.
struct PluginCounts
{
    int creates;
    int choices;
    int phases;
};

bool same(PluginCounts const &one, PluginCounts const &other)
{
    return one.creates == other.creates && one.choices == other.choices
        && one.phases == other.phases;
}

//! ``before`` with ``choices`` tilings and ``phases`` compilations more:
//! the counts after a compilation of ``phases`` phases.
PluginCounts asked(PluginCounts const &before, int choices, int phases)
{
    return {before.creates, before.choices + choices, before.phases + phases};
}

PluginCounts plugin_counts()
{
    void *const handle =
        ::dlopen(NNTILE_TEST_COMPILER_PLUGIN, RTLD_NOW | RTLD_LOCAL);
    REQUIRE(handle != nullptr);
    using reader_fn = int (*)();
    auto const reader = [&](char const *name) {
        auto const fn = reinterpret_cast<reader_fn>(::dlsym(handle, name));
        REQUIRE(fn != nullptr);
        return fn();
    };
    return {reader("nntile_test_compiler_creates"),
            reader("nntile_test_compiler_tiling_choices"),
            reader("nntile_test_compiler_compiled_phases")};
}

//! What the loader threw for ``path``, or empty when it did not throw.
std::string refusal(char const *path)
{
    try
    {
        (void)compiler::load_compiler(path);
    }
    catch(std::runtime_error const &err)
    {
        return err.what();
    }
    return "";
}

//! Quote one argument for /bin/sh with single quotes.
std::string shell_quote(std::string const &text)
{
    std::string quoted = "'";
    for(char c: text)
    {
        if(c == '\'')
        {
            quoted += "'\\''";
        }
        else
        {
            quoted += c;
        }
    }
    quoted += "'";
    return quoted;
}

//! The keys and the prices of simulate_graph.cc, where each number is
//! derived: the graph here is that one.
char const *const kGemmKey =
    "codelet=nntile_gemm_fp32;shapes=1:1024:r,1:1024:r,1:1024:w,@node=0";
char const *const kAddKey =
    "codelet=nntile_add_fp32;shapes=1:1024:r,1:1024:r,1:1024:w,@node=0";
char const *const kReluKey =
    "codelet=nntile_relu_fp32;shapes=1:1024:r,1:1024:w,@node=0";
char const *const kToDevice = "chan(1,0)";
char const *const kToHost = "chan(0,1)";
double const kGemmUs = 100.0;
double const kAddUs = 10.0;
double const kReluUs = 1.0;
double const kCopyUs = 1024.0;
//! The run's makespan without and with the output's acquire, in
//! microseconds.
double const kMakespanUs = 3183.0;
double const kMakespanWithOutputUs = 4207.0;

} // namespace

TEST_CASE(
    "tile compiler: with no knob the default compiler builds the TileGraph "
    "of before the seam",
    "[graph][tile][compiler]")
{
    ::unsetenv("NNTILE_COMPILER");
    compiler::set_compiler(nullptr);
    compiler::TensorToTileCompiler const &selected = compiler::compiler();
    REQUIRE(std::string(selected.name()) == "nntile.default");
    // The same object every time.
    REQUIRE(&selected == &compiler::compiler());

    std::string const through_seam = two_phases(selected);
    std::string const before_seam = two_phases(BeforeTheSeam{});
    // What the comparison is worth: five tensors, five tiles, two ops.
    REQUIRE(through_seam.find("tensors=5, tiles=5, ops=2")
            != std::string::npos);
    INFO(through_seam << "--- before the seam:\n" << before_seam);
    REQUIRE(through_seam == before_seam);
}

TEST_CASE(
    "tile compiler: a plugin through NNTILE_COMPILER, an in-process "
    "compiler first, the knob read again every time",
    "[graph][tile][compiler]")
{
    compiler::set_compiler(nullptr);
    ::setenv("NNTILE_COMPILER", NNTILE_TEST_COMPILER_PLUGIN, 1);
    compiler::TensorToTileCompiler const &plugin = compiler::compiler();
    REQUIRE(std::string(plugin.name()) == "nntile.test_plugin");
    // One object, one creation per path string: the loader hands back
    // the one in use, and does not ask the plugin for another.
    PluginCounts const first = plugin_counts();
    REQUIRE(&plugin == compiler::load_compiler(NNTILE_TEST_COMPILER_PLUGIN));
    REQUIRE(&plugin == &compiler::compiler());
    REQUIRE(plugin_counts().creates == first.creates);
    // One creation per path string. Another string for the same file
    // is another path to the loader: it asks the plugin for its object
    // again, which the example keeps one of, and compiles nothing. The
    // system's loader here knows both strings for one file and hands
    // back the library it has, so the object is the one in use, as is
    // required below. (Where a loader would not, it would load a second
    // library, and its plugin would be another object.)
    PluginCounts const once = plugin_counts();
    std::string const other_path = std::string(NNTILE_TEST_COMPILER_PLUGIN)
        .insert(std::string(NNTILE_TEST_COMPILER_PLUGIN).rfind('/') + 1,
                "./");
    REQUIRE(other_path != NNTILE_TEST_COMPILER_PLUGIN);
    REQUIRE(&plugin == compiler::load_compiler(other_path.c_str()));
    PluginCounts const twice = plugin_counts();
    REQUIRE(twice.creates == once.creates + 1);
    REQUIRE(twice.choices == once.choices);
    REQUIRE(twice.phases == once.phases);
    // The plugin lowers like the default: it keeps the default's rule.
    REQUIRE(two_phases(plugin) == two_phases(BeforeTheSeam{}));

    // A host's own compiler comes before the knob, an unfit one too:
    // with the pointer set, the knob is not read.
    InProcess mine;
    ::setenv("NNTILE_COMPILER", NNTILE_TEST_COMPILER_BAD_VERSION, 1);
    compiler::set_compiler(&mine);
    REQUIRE(&compiler::compiler() == &mine);
    REQUIRE(std::string(compiler::compiler().name()) == "test.in_process");
    ::setenv("NNTILE_COMPILER", NNTILE_TEST_COMPILER_PLUGIN, 1);
    compiler::set_compiler(nullptr);
    REQUIRE(&compiler::compiler() == &plugin);

    // The knob is read at every compilation: removed, the default is back.
    ::unsetenv("NNTILE_COMPILER");
    REQUIRE(std::string(compiler::compiler().name()) == "nntile.default");
    // Set to nothing, it is no value: the default, and no refusal.
    ::setenv("NNTILE_COMPILER", "", 1);
    REQUIRE(std::string(compiler::compiler().name()) == "nntile.default");

    // Named again, the plugin is the same object, not a second load.
    ::setenv("NNTILE_COMPILER", NNTILE_TEST_COMPILER_PLUGIN, 1);
    REQUIRE(&compiler::compiler() == &plugin);
}

TEST_CASE(
    "tile compiler: an unfit plugin is refused, naming the knob, its path "
    "and the cause",
    "[graph][tile][compiler]")
{
    auto names = [](std::string const &what, std::string const &part) {
        INFO("message: " << what);
        REQUIRE(what.find(part) != std::string::npos);
    };
    // Every refusal of a plugin, or of a path, names the knob, then the
    // path in quotes, then the cause: the first two here for each, the
    // cause where the refusal is asserted.
    auto refusal_of = [&](char const *path) {
        std::string const message = refusal(path);
        INFO("message: " << message);
        REQUIRE(message.find(std::string("NNTILE_COMPILER: '") + path
                            + "' ") != std::string::npos);
        return message;
    };
    // No path: the one refusal that names no knob, for no knob can lead
    // here (an empty one is no value).
    names(refusal(nullptr), "nntile::compiler::load_compiler: empty path");
    names(refusal(""), "nntile::compiler::load_compiler: empty path");
    REQUIRE(refusal(nullptr).find("NNTILE_COMPILER") == std::string::npos);
    // A path to nothing, and a file that is no shared library: the knob,
    // the path, and the cause in the loader's own words, which is never
    // nothing and never the fallback for none.
    std::string const kOpens = "' does not open: ";
    auto names_a_cause = [&](std::string const &message) {
        std::size_t const at = message.find(kOpens);
        REQUIRE(at != std::string::npos);
        std::string const cause = message.substr(at + kOpens.size());
        INFO("cause: " << cause);
        REQUIRE(!cause.empty());
        REQUIRE(cause != "?");
    };
    std::string const missing =
        std::string(NNTILE_TEST_COMPILER_PLUGIN) + ".missing";
    std::string what = refusal_of(missing.c_str());
    names_a_cause(what);
    std::string const not_a_library =
        std::string(NNTILE_TEST_COMPILER_PLUGIN) + ".not_a_library";
    {
        std::ofstream out(not_a_library);
        out << "not a shared library\n";
    }
    what = refusal_of(not_a_library.c_str());
    std::remove(not_a_library.c_str());
    names_a_cause(what);
    // A refusal is kept as no entry: the same path, with the example
    // plugin's file in its place now, is opened again and loads.
    std::filesystem::copy_file(NNTILE_TEST_COMPILER_PLUGIN, not_a_library);
    compiler::TensorToTileCompiler *const reopened =
        compiler::load_compiler(not_a_library.c_str());
    REQUIRE(std::string(reopened->name()) == "nntile.test_plugin");
    std::remove(not_a_library.c_str());
    // Another API version: both are named, the one the plugin reports and
    // the one this library expects.
    auto version_asks = [] {
        void *const handle = ::dlopen(NNTILE_TEST_COMPILER_BAD_VERSION,
            RTLD_NOW | RTLD_LOCAL);
        REQUIRE(handle != nullptr);
        auto const reader = reinterpret_cast<int (*)()>(::dlsym(handle,
            "nntile_test_compiler_version_asks"));
        REQUIRE(reader != nullptr);
        return reader();
    };
    int const asks = version_asks();
    what = refusal_of(NNTILE_TEST_COMPILER_BAD_VERSION);
    names(what, "implements compiler API version "
                + std::to_string(compiler::kApiVersion + 1)
                + ", this library expects "
                + std::to_string(compiler::kApiVersion));
    // Nothing of a refusal is kept: asked once for that refusal, the
    // plugin is asked again for the next.
    REQUIRE(version_asks() == asks + 1);
    (void)refusal(NNTILE_TEST_COMPILER_BAD_VERSION);
    REQUIRE(version_asks() == asks + 2);
    // No create entry point: the one missing is named, not both.
    what = refusal_of(NNTILE_TEST_COMPILER_BAD_NOCREATE);
    names(what, "' does not export nntile_create_compiler");
    REQUIRE(what.find("nntile_compiler_api_version") == std::string::npos);
    // Neither entry point: both are named.
    what = refusal_of(NNTILE_TEST_COMPILER_BAD_NOENTRIES);
    names(what, "' does not export nntile_compiler_api_version and "
                "nntile_create_compiler");
    // A version function that throws.
    what = refusal_of(NNTILE_TEST_COMPILER_BAD_VERSION_THROWS);
    names(what, "' threw from nntile_compiler_api_version");
    // A copy of the library of the plugin's own, and one whose token
    // function throws.
    what = refusal_of(NNTILE_TEST_COMPILER_BAD_OWN_LIBRARY);
    names(what, "' carries a copy of the nntile library of its own");
    what = refusal_of(NNTILE_TEST_COMPILER_BAD_IDENTITY_THROWS);
    names(what, "' threw from nntile_library_identity");
    // A create that returns no compiler.
    what = refusal_of(NNTILE_TEST_COMPILER_BAD_NONE);
    names(what, "' returned no compiler");
    // A create that throws: its own words are kept.
    what = refusal_of(NNTILE_TEST_COMPILER_BAD_THROWS);
    names(what, "' threw from nntile_create_compiler: the test plugin's "
                "create refuses");
    // A create that throws a non-standard exception.
    what = refusal_of(NNTILE_TEST_COMPILER_BAD_THROWS_INT);
    names(what, "' threw a non-standard exception from "
                "nntile_create_compiler");

    // The selection is as loud: the first compilation throws.
    ::setenv("NNTILE_COMPILER", NNTILE_TEST_COMPILER_BAD_VERSION, 1);
    bool threw = false;
    try
    {
        (void)compiler::compiler();
    }
    catch(std::runtime_error const &err)
    {
        threw = true;
        names(std::string(err.what()), "implements compiler API version "
            + std::to_string(compiler::kApiVersion + 1));
    }
    REQUIRE(threw);
    // A refusal keeps no compiler: a fit plugin after it loads.
    REQUIRE(std::string(select_plugin().name()) == "nntile.test_plugin");
}

// Hidden: only a re-exec'ed child names this case, as the census child of
// phase_session.cc. The plugin's static initializer throws inside the
// open, and by the header's word nothing catches it.
TEST_CASE(
    "tile compiler: a child opens a plugin whose static initializer throws",
    "[.][compiler-init-child]")
{
    // No core file, whatever the system would write of the end.
    struct rlimit const none{0, 0};
    (void)::setrlimit(RLIMIT_CORE, &none);
    std::string const thrown =
        refusal(NNTILE_TEST_COMPILER_BAD_INIT_THROWS);
    if(!thrown.empty())
    {
        // Reached where the open lets the throw out to its caller: said
        // for the parent, which reads this output.
        std::printf("%s\n", thrown.c_str());
        std::fflush(stdout);
    }
}

TEST_CASE(
    "tile compiler: a plugin whose static initializer throws is not "
    "refused: nothing catches what the open runs",
    "[graph][tile][compiler]")
{
    // The open runs the plugin's static initializers before the loader
    // asks anything, and catches nothing they throw. Here the open is
    // declared not to throw, so the child ends inside it, by a signal.
    // Where a loader would let the throw out, the child would report the
    // initializer's own words and end well: that is taken too, for the
    // header promises no more than that nothing catches it. A refusal
    // would end the child well with the loader's words: not taken.
    char self_buf[4096];
    ::ssize_t const self_len =
        ::readlink("/proc/self/exe", self_buf, sizeof(self_buf) - 1);
    REQUIRE(self_len > 0);
    self_buf[self_len] = '\0';
    // (The name is given without a comma in it: Catch2 splits a filter
    // at commas.)
    std::string const cmd = shell_quote(self_buf) + " "
        + shell_quote("tile compiler: a child opens a plugin whose static"
                      " initializer throws")
        + " 2>/dev/null";
    FILE *const out = ::popen(cmd.c_str(), "r");
    REQUIRE(out != nullptr);
    std::string text;
    char line[256];
    while(::fgets(line, sizeof(line), out) != nullptr)
    {
        text += line;
    }
    int const status = ::pclose(out);
    INFO("child wait status " << status << "; the child said: " << text);
    REQUIRE(status != -1);
    // The shell ends as its command did: a child ended by a signal is
    // reported as an exit of 128 and the signal's number, a child of the
    // shell's own as signalled.
    int signal = 0;
    int exit = -1;
    if(WIFSIGNALED(status))
    {
        signal = WTERMSIG(status);
    }
    else if(WIFEXITED(status))
    {
        exit = WEXITSTATUS(status);
        if(exit > 128)
        {
            signal = exit - 128;
        }
    }
    INFO("the child's end: signal " << signal << ", exit " << exit);
    bool const ended_in_the_open = signal == SIGABRT;
    bool const threw_out_of_the_open = exit == 0
        && text.find("the test plugin's initializer refuses")
            != std::string::npos;
    REQUIRE((ended_in_the_open || threw_out_of_the_open));
    REQUIRE(text.find("NNTILE_COMPILER: '") == std::string::npos);
}

TEST_CASE(
    "tile compiler: a call back into the loader waits for its lock at "
    "every place a plugin runs",
    "[graph][tile][compiler]")
{
    // The header: the plugin is opened, and the two entry points and the
    // token the loader asks of it are called, under the loader's lock, so
    // a call back into the loader from there deadlocks. Shown without one:
    // a plugin that, at each place, starts a call back on a thread of its
    // own and gives it a third of a second to return. Each call back loads
    // the example plugin, which is loaded already and needs no open: were
    // the lock not held, it would return at once. Not shown: that the lock
    // is not recursive, which only the plugin's own thread could tell, by
    // waiting for ever.
    ::setenv("NNTILE_COMPILER", NNTILE_TEST_COMPILER_PLUGIN, 1);
    compiler::set_compiler(nullptr);
    REQUIRE(std::string(compiler::load_compiler(NNTILE_TEST_COMPILER_PLUGIN)
        ->name()) == "nntile.test_plugin");
    compiler::TensorToTileCompiler *const probing =
        compiler::load_compiler(NNTILE_TEST_COMPILER_PROBES_THE_LOCK);
    REQUIRE(std::string(probing->name()) == "nntile.test_plugin");
    // The reader is taken once the library is open. Opened here first,
    // the library would run the initializer's probe outside the loader,
    // where no lock is held.
    void *const module =
        ::dlopen(NNTILE_TEST_COMPILER_PROBES_THE_LOCK, RTLD_NOW | RTLD_LOCAL);
    REQUIRE(module != nullptr);
    using reader_fn = int (*)();
    auto const waited = reinterpret_cast<reader_fn>(
        ::dlsym(module, "nntile_test_compiler_waited"));
    auto const control = reinterpret_cast<reader_fn>(
        ::dlsym(module, "nntile_test_compiler_control"));
    REQUIRE(waited != nullptr);
    REQUIRE(control != nullptr);
    int const places = waited();
    INFO("waiting at " << places);
    // 1: the static initializer; 2 and 4: the create function, by a call
    // into load_compiler and by one into compiler(), which comes back to
    // the loader through the knob; 16: the token; 32: the version
    // function, each by a call into load_compiler.
    REQUIRE((places & 1) != 0);
    REQUIRE((places & 2) != 0);
    REQUIRE((places & 4) != 0);
    REQUIRE((places & 16) != 0);
    REQUIRE((places & 32) != 0);
    // The control, the same call back started once no load runs: it
    // returned inside its window. Were the machine too slow for a call
    // back to return in it, this one would have waited too.
    int const control_places = control();
    INFO("the control waited at " << control_places);
    REQUIRE((control_places & 8) == 0);
}

TEST_CASE(
    "tile compiler: a plugin that exports no token is outside the check "
    "for a copy of the library",
    "[graph][tile][compiler]")
{
    // The check compares the plugin's token with the host's. A plugin
    // that exports none is not compared, as the header says: this one
    // links no nntile library, so it has none to export, and it loads.
    // What it hands back has the interface by declaration only: the test
    // asks it for nothing but its name.
    void *const module =
        ::dlopen(NNTILE_TEST_COMPILER_HIDES_THE_TOKEN, RTLD_NOW | RTLD_LOCAL);
    REQUIRE(module != nullptr);
    REQUIRE(::dlsym(module, "nntile_library_identity") == nullptr);
    compiler::TensorToTileCompiler *const unchecked =
        compiler::load_compiler(NNTILE_TEST_COMPILER_HIDES_THE_TOKEN);
    REQUIRE(std::string(unchecked->name()) == "nntile.test_links_nothing");
}

TEST_CASE(
    "tile compiler: the selection changes under the threads that compile",
    "[graph][tile][compiler]")
{
    ::unsetenv("NNTILE_COMPILER");
    compiler::set_compiler(nullptr);
    // Two threads change the selection while one thread compiles through
    // what it gets, as the engine does, one compilation at a time and
    // with no lock on the selection, and a fourth reads the selection.
    // Every compiler named here outlives all of them, as the contract
    // asks of a host. Shown: each compilation takes a live compiler and
    // builds the TileGraph of before the seam, its map and state holding
    // the tensors of each phase, and each read a name of one of the
    // three. Not shown: a race, as no detector of one runs on this tree;
    // nor that a change landed inside a compilation, for a changer's
    // first change may come late and its last between two compilations.
    InProcess one;
    InProcess two;
    std::string const expected = two_phases(BeforeTheSeam{});
    std::atomic<int> compiled{0};
    std::atomic<int> read{0};
    std::atomic<int> foreign{0};
    std::atomic<int> amiss{0};
    constexpr int kRounds = 2000;
    auto change = [&](int t) {
        for(int i = 0;
            compiled.load(std::memory_order_relaxed) < kRounds; ++i)
        {
            compiler::set_compiler((i + t) % 2 == 0 ? &one : &two);
        }
    };
    auto compile = [&] {
        for(int i = 0; i < kRounds; ++i)
        {
            TwoPhases const run = two_phases_quietly(compiler::compiler());
            if(run.graph != expected || !run.bound || !run.mapped)
            {
                amiss.fetch_add(1, std::memory_order_relaxed);
            }
            compiled.fetch_add(1, std::memory_order_relaxed);
        }
    };
    auto name_the_selection = [&] {
        // One read at least, whatever the scheduling: the compilations
        // may be over before the thread's first look.
        do
        {
            char const *const name = compiler::compiler().name();
            read.fetch_add(1, std::memory_order_relaxed);
            if(std::string(name) != "test.in_process"
                && std::string(name) != "nntile.default")
            {
                foreign.fetch_add(1, std::memory_order_relaxed);
            }
        } while(compiled.load(std::memory_order_relaxed) < kRounds);
    };
    std::thread changer_one(change, 0);
    std::thread changer_two(change, 1);
    std::thread compiler_thread(compile);
    std::thread reader(name_the_selection);
    changer_one.join();
    changer_two.join();
    compiler_thread.join();
    reader.join();
    REQUIRE(compiled.load() == kRounds);
    REQUIRE(read.load() > 0);
    REQUIRE(foreign.load() == 0);
    REQUIRE(amiss.load() == 0);
    compiler::set_compiler(nullptr);
}

TEST_CASE(
    "tile compiler: a layout already in the tiling stays",
    "[graph][tile][compiler]")
{
    // A tensor of the first phase is touched again by the second: the
    // layout chosen for it there is the one the second phase finds, not
    // what the rule would choose now. Its axis is public: tiled before
    // the first phase, it gives the tensor two tiles; cleared after it,
    // a layout computed again would be one tile. The second phase still
    // finds the two.
    auto kept = [](compiler::TensorToTileCompiler const &compiler_) {
        TensorGraph tg("compiler_layout_kept");
        TensorRef a = tg.data({6});
        a->set_name("a");
        a->axis(0)->set_tiling(3);
        TensorRef b = tg.data({6});
        b->set_name("b");
        b->axis(0)->set_tiling(3);
        TensorRef c = TensorRef::adopt(gt::add(Scalar(1.0f), a, Scalar(1.0f), b));
        c->set_name("c");
        std::shared_ptr<TensorGraphTiling> const tiling =
            std::make_shared<TensorGraphTiling>();
        TensorGraph::PhaseSnapshot const phase1 = tg.seal_phase();
        compiler_.choose_tiling(tg, phase1, *tiling);
        TensorAxisLayout const *const first = tiling->find(a.get());
        REQUIRE(first != nullptr);
        REQUIRE(first->grid_volume() == 2);
        std::uint64_t const fingerprint = first->layout_fingerprint_hash();
        // The rule's input, changed: the axis back to one tile.
        a->axis(0)->clear_tiling();
        TensorAxisLayout const afresh(a.get());
        REQUIRE(afresh.grid_volume() == 1);
        REQUIRE(afresh.layout_fingerprint_hash() != fingerprint);
        TensorRef d = tg.data({6});
        d->set_name("d");
        TensorRef e = TensorRef::adopt(gt::add(Scalar(1.0f), a, Scalar(1.0f), d));
        e->set_name("e");
        TensorGraph::PhaseSnapshot const phase2 = tg.seal_phase();
        compiler_.choose_tiling(tg, phase2, *tiling);
        TensorAxisLayout const *const again = tiling->find(a.get());
        REQUIRE(again != nullptr);
        return again->grid_volume() == 2
            && again->layout_fingerprint_hash() == fingerprint;
    };
    ::unsetenv("NNTILE_COMPILER");
    compiler::set_compiler(nullptr);
    REQUIRE(kept(compiler::compiler()));
    REQUIRE(kept(select_plugin()));
}

TEST_CASE(
    "tile compiler: the whole-graph builder asks no compiler",
    "[graph][tile][compiler]")
{
    // The header says of TileGraph::from_tensor_graph that it is no phase
    // and asks no compiler: it lowers a whole graph by the default's
    // rule. A plugin is selected here, and it is asked for nothing.
    compiler::TensorToTileCompiler const &plugin = select_plugin();
    PluginCounts const before = plugin_counts();
    SmallGraph g;
    TileGraph const whole = TileGraph::from_tensor_graph(g.tg);
    // The graph is lowered: its three ops.
    REQUIRE(whole.num_ops() == 3);
    REQUIRE(same(plugin_counts(), before));
}

TEST_CASE(
    "tile compiler: after a phase the map and the state hold the tensors "
    "it touched, from the default and from a plugin",
    "[graph][tile][compiler]")
{
    // What the engine keeps a phase's state and map for: the next phase
    // lowers through the map, and finds in the state the tiles of a
    // tensor touched before. A compiler that appended a phase's tiles and
    // ops and left the map empty would build the TileGraph of before the
    // seam, tile for tile, and nothing else in this suite would fail: so
    // two_phases_quietly reads the two after each phase as well. The
    // second phase starts with the first's map and state, as at the
    // engine's sites.
    ::unsetenv("NNTILE_COMPILER");
    compiler::set_compiler(nullptr);
    REQUIRE(two_phases_quietly(compiler::compiler()).mapped);
    REQUIRE(two_phases_quietly(select_plugin()).mapped);
}

TEST_CASE(
    "tile compiler: the default compiler throws on a phase whose tiling "
    "lacks a layout",
    "[graph][tile][compiler]")
{
    ::unsetenv("NNTILE_COMPILER");
    compiler::set_compiler(nullptr);
    compiler::TensorToTileCompiler const &selected = compiler::compiler();
    SmallGraph g;
    TensorGraph::PhaseSnapshot const phase = g.tg.seal_phase();
    // The second step alone: no tiling was chosen for the phase.
    std::shared_ptr<TensorGraphTiling> const tiling =
        std::make_shared<TensorGraphTiling>();
    TileGraph tile_graph("compiler_unlowered");
    TileGraphIncrementalState state;
    TensorNodeToTileMap tile_map;
    bool threw = false;
    try
    {
        selected.compile_phase(g.tg, phase, tiling, tile_graph, state,
            tile_map);
    }
    catch(std::runtime_error const &err)
    {
        threw = true;
        INFO(err.what());
        REQUIRE(std::string(err.what()).find("missing tiling for tensor '")
                != std::string::npos);
    }
    REQUIRE(threw);
}

TEST_CASE(
    "tile compiler: a staged tensor the compiler gave no layout is refused",
    "[graph][tile][compiler]")
{
    // What the recorder hands the compiler for a tensor it stages alone,
    // a host upload buffer: a phase of no op that carries that tensor
    // alone. Its layout comes from the compiler alone, and the staging's
    // lowering stops at one missing.
    TensorGraph tg("compiler_staged_refused");
    TensorRef s = tg.data({12, 8});
    s->set_name("staged");
    TensorGraph::PhaseSnapshot phase;
    phase.op_begin = phase.op_end = tg.num_ops();
    phase.carried_tensors = {s.get()};

    // A compiler that chooses nothing for it.
    struct NoLayout final: compiler::TensorToTileCompiler
    {
        char const *name() const override
        {
            return "test.no_layout";
        }

        void choose_tiling(TensorGraph const &,
            TensorGraph::PhaseSnapshot const &,
            TensorGraphTiling &) const override
        {
        }

        void compile_phase(TensorGraph const &,
            TensorGraph::PhaseSnapshot const &,
            std::shared_ptr<TensorGraphTiling const>, TileGraph &,
            TileGraphIncrementalState &, TensorNodeToTileMap &)
            const override
        {
        }
    } const none;
    TensorGraphTiling tiling;
    none.choose_tiling(tg, phase, tiling);
    REQUIRE(tiling.find(s.get()) == nullptr);
    TileGraph tile_graph("compiler_staged_refused_tiles");
    TileGraphIncrementalState state;
    TensorNodeToTileMap tile_map;
    bool threw = false;
    try
    {
        lower_staging_tensor_immediate(tg, s.get(),
            std::make_shared<TensorGraphTiling>(tiling), tile_graph, state,
            tile_map);
    }
    catch(std::runtime_error const &err)
    {
        threw = true;
        INFO(err.what());
        REQUIRE(std::string(err.what()).find(
            "missing tiling for staging 'staged'") != std::string::npos);
    }
    REQUIRE(threw);
}

TEST_CASE(
    "tile compiler: a staged tensor whose tiling gives it several tiles is "
    "refused",
    "[graph][tile][compiler]")
{
    // The engine stages a tensor in one piece. A tiling that splits the
    // tensor is had the public way: the tensor's axis is tiled, and the
    // default rule follows it. The staging's lowering stops at that.
    TensorGraph tg("compiler_staged_split");
    TensorRef s = tg.data({12, 8});
    s->set_name("staged");
    s->axis(0)->set_tiling(6);
    TensorGraph::PhaseSnapshot phase;
    phase.op_begin = phase.op_end = tg.num_ops();
    phase.carried_tensors = {s.get()};
    ::unsetenv("NNTILE_COMPILER");
    compiler::set_compiler(nullptr);
    TensorGraphTiling tiling;
    compiler::compiler().choose_tiling(tg, phase, tiling);
    TensorAxisLayout const *layout = tiling.find(s.get());
    REQUIRE(layout != nullptr);
    REQUIRE(layout->grid_volume() == 2);
    TileGraph tile_graph("compiler_staged_split_tiles");
    TileGraphIncrementalState state;
    TensorNodeToTileMap tile_map;
    bool threw = false;
    try
    {
        lower_staging_tensor_immediate(tg, s.get(),
            std::make_shared<TensorGraphTiling>(tiling), tile_graph, state,
            tile_map);
    }
    catch(std::runtime_error const &err)
    {
        threw = true;
        INFO(err.what());
        REQUIRE(std::string(err.what()).find("staging must be single-tile")
                != std::string::npos);
    }
    REQUIRE(threw);
}

TEST_CASE(
    "tile compiler: a host download buffer is laid out in the phase that "
    "gathers into it, as any tensor is",
    "[graph][tile][compiler]")
{
    // What the recorder records for a readout: a fresh tensor, a clear
    // and a gather into it, then the phase compiled like any other. So the
    // buffer takes its layout from the rule in that phase, by its axes:
    // one tile for plain axes, two where the axis is tiled. Nothing asks
    // for it on its own, and no refusal of the staging stands in that
    // phase's way: that the buffer is read in one piece is the recorder's
    // own check.
    auto tiles_of_the_buffer = [](bool tiled) {
        TensorGraph tg("compiler_download");
        TensorRef logical = tg.data({12, 8});
        logical->set_name("logical");
        TensorRef buffer = tg.data({12, 8});
        buffer->set_name("buffer");
        if(tiled)
        {
            buffer->axis(0)->set_tiling(6);
        }
        gt::clear(buffer.get());
        gt::gather(logical.get(), buffer.get());
        REQUIRE(tg.num_ops() == 2);
        TensorGraph::PhaseSnapshot const phase = tg.seal_phase();
        std::shared_ptr<TensorGraphTiling> const tiling =
            std::make_shared<TensorGraphTiling>();
        compiler::compiler().choose_tiling(tg, phase, *tiling);
        TensorAxisLayout const *const layout = tiling->find(buffer.get());
        REQUIRE(layout != nullptr);
        return layout->grid_volume();
    };
    ::unsetenv("NNTILE_COMPILER");
    compiler::set_compiler(nullptr);
    REQUIRE(std::string(compiler::compiler().name()) == "nntile.default");
    REQUIRE(tiles_of_the_buffer(false) == 1);
    REQUIRE(tiles_of_the_buffer(true) == 2);
}

TEST_CASE(
    "tile compiler: a tensor the engine stages alone gets one tile, from "
    "the default and from a plugin",
    "[graph][tile][compiler]")
{
    // What the recorder hands the compiler for a tensor it stages alone,
    // a host upload buffer: a phase of no op that carries that tensor
    // alone. The engine stages a tensor in one piece, so its layout must
    // be a single tile.
    auto staged_tiles = [](compiler::TensorToTileCompiler const &compiler_) {
        TensorGraph tg("compiler_staged");
        TensorRef s = tg.data({12, 8});
        s->set_name("staged");
        TensorGraph::PhaseSnapshot phase;
        phase.op_begin = phase.op_end = tg.num_ops();
        phase.carried_tensors = {s.get()};
        TensorGraphTiling tiling;
        compiler_.choose_tiling(tg, phase, tiling);
        TensorAxisLayout const *layout = tiling.find(s.get());
        REQUIRE(layout != nullptr);
        return layout->grid_volume();
    };
    ::unsetenv("NNTILE_COMPILER");
    compiler::set_compiler(nullptr);
    REQUIRE(std::string(compiler::compiler().name()) == "nntile.default");
    REQUIRE(staged_tiles(compiler::compiler()) == 1);
    REQUIRE(staged_tiles(select_plugin()) == 1);
}

TEST_CASE_METHOD(nntile::test::SimulatedContextFixture,
    "tile compiler: the engine's session asks the selected compiler",
    "[graph][tile][compiler][simulate]")
{
    compiler::TensorToTileCompiler const &plugin = select_plugin();
    REQUIRE(std::string(plugin.name()) == "nntile.test_plugin");
    PluginCounts const before = plugin_counts();

    TensorGraph client("compiler_client");
    TensorRef w = client.data({4});
    w->set_name("w");
    TensorRef x = client.data({4});
    x->set_name("x");
    TensorRef y = client.data({4});
    y->set_name("y");
    tensor::fill(Scalar{2.0}, w);
    tensor::fill(Scalar{3.0}, x);
    tensor::add(Scalar{1.0}, w, Scalar{1.0}, x, y);

    PhaseSession session;
    nlohmann::json const phase1 = tensor::encode_phase(client);
    client.seal_phase();
    std::vector<std::uint8_t> payload =
        session.flush(phase1, {static_cast<std::int64_t>(y->id())}, {});
    REQUIRE(payload.size() == 4 * sizeof(float));
    // One choice of a tiling, one compilation.
    REQUIRE(same(plugin_counts(), asked(before, 1, 1)));

    // The second phase reads the first's result and the resident weight,
    // and brings a new tensor.
    TensorRef z = client.data({4});
    z->set_name("z");
    tensor::add(Scalar{1.0}, y, Scalar{1.0}, w, z);
    nlohmann::json const phase2 = tensor::encode_phase(client);
    client.seal_phase();
    payload = session.flush(phase2, {static_cast<std::int64_t>(z->id())}, {});
    REQUIRE(payload.size() == 4 * sizeof(float));
    PluginCounts const after_two = plugin_counts();
    REQUIRE(same(after_two, asked(before, 2, 2)));

    // An empty phase only gathers: the compiler is not asked.
    payload = session.flush(tensor::encode_phase(client),
        {static_cast<std::int64_t>(z->id())}, {});
    REQUIRE(payload.size() == 4 * sizeof(float));
    REQUIRE(same(plugin_counts(), after_two));
}

TEST_CASE_METHOD(nntile::test::SimulatedContextFixture,
    "tile compiler: a session whose knob names an unfit plugin reports "
    "the engine's own error",
    "[graph][tile][compiler][simulate]")
{
    compiler::set_compiler(nullptr);
    ::setenv("NNTILE_COMPILER", NNTILE_TEST_COMPILER_BAD_VERSION, 1);

    TensorGraph client("compiler_unfit");
    TensorRef w = client.data({4});
    w->set_name("w");
    TensorRef x = client.data({4});
    x->set_name("x");
    TensorRef y = TensorRef::adopt(gt::add(Scalar(1.0f), w, Scalar(1.0f), x));
    y->set_name("y");
    nlohmann::json const phase = tensor::encode_phase(client);
    client.seal_phase();

    // Not the phase's fault: the code is the engine's own, and the
    // message is the loader's refusal whole: the knob, the path and the
    // cause.
    PhaseSession session;
    bool threw = false;
    try
    {
        (void)session.flush(phase, {static_cast<std::int64_t>(y->id())}, {});
    }
    catch(PhaseSessionError const &err)
    {
        threw = true;
        INFO("code " << err.code << ": " << err.what());
        REQUIRE(err.code == "Internal");
        REQUIRE(std::string(err.what()).find(std::string("NNTILE_COMPILER: '")
                + NNTILE_TEST_COMPILER_BAD_VERSION + "' implements compiler "
                  "API version "
                  + std::to_string(compiler::kApiVersion + 1)
                  + ", this library expects "
                  + std::to_string(compiler::kApiVersion)) != std::string::npos);
    }
    REQUIRE(threw);
}

TEST_CASE_METHOD(nntile::test::SimulatedContextFixture,
    "tile compiler: a session reports what the compiler throws on a phase "
    "as the phase's fault",
    "[graph][tile][compiler][simulate]")
{
    // What the compiler throws on a phase is the phase's fault, by the
    // seam's contract (compiler.hh): from either of its steps, and
    // whatever it throws.
    struct RefusesPhases final: compiler::TensorToTileCompiler
    {
        int step;
        bool standard;

        RefusesPhases(int step_, bool standard_): step(step_),
            standard(standard_)
        {
        }

        char const *name() const override
        {
            return "test.refuses_phases";
        }

        void refuse() const
        {
            if(standard)
            {
                throw std::runtime_error("the test compiler refuses the phase");
            }
            throw 7;
        }

        void choose_tiling(TensorGraph const &graph,
            TensorGraph::PhaseSnapshot const &phase,
            TensorGraphTiling &tiling) const override
        {
            if(step == 0)
            {
                refuse();
            }
            default_tiling(graph, phase, tiling);
        }

        void compile_phase(TensorGraph const &graph,
            TensorGraph::PhaseSnapshot const &phase,
            std::shared_ptr<TensorGraphTiling const> tiling,
            TileGraph &tile_graph, TileGraphIncrementalState &state,
            TensorNodeToTileMap &tile_map) const override
        {
            if(step == 1)
            {
                refuse();
            }
            default_phase(graph, phase, std::move(tiling), tile_graph, state,
                tile_map);
        }
    };
    // The session takes the compiler through the seam, as the engine does.
    auto reports = [&](std::string const &text) {
        TensorGraph client("compiler_phase_fault");
        TensorRef w = client.data({4});
        w->set_name("w");
        TensorRef x = client.data({4});
        x->set_name("x");
        TensorRef y = TensorRef::adopt(gt::add(Scalar(1.0f), w, Scalar(1.0f), x));
        y->set_name("y");
        nlohmann::json const phase = tensor::encode_phase(client);
        client.seal_phase();
        PhaseSession session;
        bool threw = false;
        try
        {
            (void)session.flush(phase, {static_cast<std::int64_t>(y->id())}, {});
        }
        catch(PhaseSessionError const &err)
        {
            threw = true;
            INFO("code " << err.code << ": " << err.what());
            REQUIRE(err.code == "InvalidPhase");
            REQUIRE(std::string(err.what()).find(text) != std::string::npos);
        }
        REQUIRE(threw);
    };
    ::unsetenv("NNTILE_COMPILER");
    for(int step = 0; step < 2; ++step)
    {
        for(bool standard: {true, false})
        {
            RefusesPhases refusing{step, standard};
            compiler::set_compiler(&refusing);
            reports(standard ? "the test compiler refuses the phase"
                             : "a value that is not a std::exception");
            // The selection cleared before the compiler goes out of
            // life, as the contract asks of a host.
            compiler::set_compiler(nullptr);
        }
    }
}

#ifdef NNTILE_USE_CUDA
// Returns early where the host has no device, as nnhaul_simulate's
// device-gated cases do: the binary passes without one, so it is tier1 in
// this build too.
TEST_CASE(
    "tile compiler: the plugin's tile ops execute through Runtime",
    "[graph][tile][compiler]")
{
    int devices = 0;
    if(cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
    {
        return;
    }
    nntile::test::ContextFixture context;
    compiler::TensorToTileCompiler const &plugin = select_plugin();
    PluginCounts const before = plugin_counts();

    SmallGraph g;
    TileGraph tile_graph("compiler_tile_graph");
    lower(g, plugin, tile_graph);
    // Asked once for the tiling and once for the phase.
    REQUIRE(same(plugin_counts(), asked(before, 1, 1)));

    Inputs const in;
    Runtime runtime(tile_graph);
    runtime.compile();
    REQUIRE(runtime.execution_op_count() == 3);
    run(runtime, g, in);
    // relu(A @ B + x): every element of A is 0.01, of B 0.02, of x 0.03.
    std::vector<float> const out = runtime.get_output<float>(g.e);
    REQUIRE(out.size() == 256);
    for(float value: out)
    {
        REQUIRE(std::abs(value - 0.0332f) < 1e-6f);
    }
}
#endif

TEST_CASE_METHOD(nntile::test::SimulatedContextFixture,
    "tile compiler: the plugin's tile ops simulate through Runtime",
    "[graph][tile][compiler][simulate]")
{
    // The graph, priced in memory: every act exactly, without error.
    ::nnhaul::Profile &profile = ::nnhaul::Profile::global();
    profile.set_task(kGemmKey, kGemmUs);
    profile.set_task(kAddKey, kAddUs);
    profile.set_task(kReluKey, kReluUs);
    profile.set_channel(kToDevice, 1024.0 / kCopyUs);
    profile.set_channel(kToHost, 1024.0 / kCopyUs);

    compiler::TensorToTileCompiler const &plugin = select_plugin();
    PluginCounts const before = plugin_counts();
    SmallGraph g;
    TileGraph tile_graph("compiler_tile_graph");
    lower(g, plugin, tile_graph);
    REQUIRE(same(plugin_counts(), asked(before, 1, 1)));

    Inputs const in;
    Runtime runtime(tile_graph);
    runtime.compile();
    REQUIRE(runtime.execution_op_count() == 3);
    run(runtime, g, in);

    // Planned whole and priced exactly: the makespan of simulate_graph.
    ::nnhaul::SimulationResult const res = ::nnhaul::simulation_result();
    REQUIRE(res.has_plans);
    REQUIRE(res.run_makespan_rmse == 0.0);
    REQUIRE(res.run_makespan == kMakespanUs);
    std::vector<float> const out = runtime.get_output<float>(g.e);
    REQUIRE(out.size() == 256);
    ::nnhaul::SimulationResult const after = ::nnhaul::simulation_result();
    REQUIRE(after.run_makespan_rmse == 0.0);
    REQUIRE(after.run_makespan == kMakespanWithOutputUs);
}
