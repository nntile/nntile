/*! @copyright (c) 2026-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *
 * @file torch_nntile/tests/graph_recorder_compiler_seam.cc
 * The recorder's sites through the compiler seam (nntile/tile/compiler.hh),
 * driven as a host drives them: the upload of a new tensor asks the
 * selected compiler for the staging layout, ahead of the compile gate, and
 * compile_graph() asks it for the phase, letting what it throws through to
 * its caller. After an upload that threw, the session needs no reset. The
 * overwrite of a view meets the gate first, and a refusal inside its
 * compile is a failed compile.
 *
 * @version 2.0.0
 */

#include "parity_helpers.hh"

#include <nntile/tile/compiler.hh>
#include <torch_nntile/runtime.hh>

// torch's headers define CHECK for their logging; Catch2's is the one
// this test writes.
#undef CHECK
#include <catch2/catch_test_macros.hpp>

#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace
{

namespace compiler = nntile::compiler;

//! A compiler of the test's own: the default's rule and lowering, with
//! the asks counted, or a refusal at one of its two steps.
class OfTheTest final: public compiler::TensorToTileCompiler
{
  public:
    enum Step { Never, Tiling, Phase };

    //! The step that refuses.
    Step refusing = Never;
    //! Whether a refusal is a std::runtime_error; else a value that is
    //! no std::exception.
    bool standard = true;
    mutable int choices = 0;
    mutable int phases = 0;

    char const *name() const override
    {
        return "test.recorder";
    }

    void refuse() const
    {
        if(standard)
        {
            throw std::runtime_error("the test compiler refuses the phase");
        }
        throw 7;
    }

    void choose_tiling(nntile::TensorGraph const &graph,
        nntile::TensorGraph::PhaseSnapshot const &phase,
        nntile::TensorGraphTiling &tiling) const override
    {
        ++choices;
        if(refusing == Tiling)
        {
            refuse();
        }
        tiling.ensure_phase_layouts(graph, phase);
    }

    void compile_phase(nntile::TensorGraph const &graph,
        nntile::TensorGraph::PhaseSnapshot const &phase,
        std::shared_ptr<nntile::TensorGraphTiling const> tiling,
        nntile::TileGraph &tile_graph,
        nntile::TileGraphIncrementalState &state,
        nntile::TensorNodeToTileMap &tile_map) const override
    {
        ++phases;
        if(refusing == Phase)
        {
            refuse();
        }
        nntile::append_tensor_graph_phase(graph, phase, std::move(tiling),
            tile_graph, state, tile_map);
    }
};

//! The context the recorder needs for the case, with the compile gate on,
//! and the selection and the session closed at its end.
struct Context
{
    Context()
    {
        torch_nntile::test::enable_local_compiler_for_tests();
        if(!torch_nntile::is_context_initialized())
        {
            torch_nntile::init_context(1, 0, false);
        }
    }

    ~Context()
    {
        compiler::set_compiler(nullptr);
        torch_nntile::wait_for_all();
        torch_nntile::reset_graph_session();
    }
};

//! The compile gate off while this lives, on again after.
struct GateOff
{
    GateOff()
    {
        ::unsetenv("NNTILE_ENABLE_LOCAL_COMPILER");
    }

    ~GateOff()
    {
        torch_nntile::test::enable_local_compiler_for_tests();
    }
};

//! An upload of a new tensor to the device: the recorder's staging site.
at::Tensor upload(std::vector<float> const &values)
{
    return torch::tensor(values,
        torch::TensorOptions().dtype(torch::kFloat32)).to(
        torch_nntile::test::nntile_device());
}

//! A graph pending on the session: two uploads and their add. Its
//! tensors stay alive until the session is closed.
struct PendingAdd
{
    at::Tensor lhs = upload({1.0f, 2.0f});
    at::Tensor rhs = upload({3.0f, 4.0f});
    at::Tensor out = at::add(lhs, rhs);
};

//! An overwrite of a view of an uploaded tensor, with work pending: the
//! recorder reads the view's tensor whole first, as a read does.
struct PendingOverwrite
{
    at::Tensor base = upload({0.0f, 0.0f, 0.0f, 0.0f});
    at::Tensor value = upload({3.0f, 4.0f});
    at::Tensor out = at::add(value, value);
    at::Tensor view = base.slice(0, 2, 4);

    //! What a host writes into the view: the uploaded value.
    void overwrite() const
    {
        view.copy_(value);
    }
};

//! The session closed as a test leaves it, its tensors still alive: the
//! selection cleared, so that none of the test's compilers is held after
//! its end, then the session reset, as one must after a failed compile.
void close_session()
{
    compiler::set_compiler(nullptr);
    torch_nntile::reset_graph_session();
}

//! Whether ``call`` threw the test compiler's refusal, of the kind
//! ``standard``. Another exception goes on to the test.
template<typename Call>
bool refused(bool standard, Call const &call)
{
    try
    {
        call();
    }
    catch(std::runtime_error const &err)
    {
        return standard
            && std::string(err.what()) == "the test compiler refuses the phase";
    }
    catch(int const value)
    {
        return !standard && value == 7;
    }
    return false;
}

} // namespace

TEST_CASE(
    "C++ recorder: an upload and a compilation ask the selected compiler",
    "[recorder][compiler]")
{
    Context context;
    OfTheTest counting;
    compiler::set_compiler(&counting);
    {
        PendingAdd graph;
        // Each upload asks for its staging layout, alone; no phase yet.
        CHECK(counting.choices == 2);
        CHECK(counting.phases == 0);
        REQUIRE(torch_nntile::has_pending_graph());
        torch_nntile::compile_graph();
        // The phase: one choice of a tiling, one compilation.
        CHECK(counting.choices == 3);
        CHECK(counting.phases == 1);
        torch_nntile::run_graph();
        torch_nntile::wait_for_all();
        // The read compiles a phase of its own, the one that gathers.
        at::Tensor const result = torch_nntile::test::to_cpu(graph.out);
        CHECK(counting.choices == 4);
        CHECK(counting.phases == 2);
        REQUIRE(result.numel() == 2);
        CHECK(result[0].item<float>() == 4.0f);
        CHECK(result[1].item<float>() == 6.0f);
        close_session();
    }
}

TEST_CASE(
    "C++ recorder: a compiler's throw reaches compile_graph()'s caller, "
    "from either step",
    "[recorder][compiler]")
{
    Context context;
    for(int step: {OfTheTest::Tiling, OfTheTest::Phase})
    {
        for(bool standard: {true, false})
        {
            INFO("step " << step << ", standard " << standard);
            OfTheTest counting;
            compiler::set_compiler(&counting);
            OfTheTest refusing;
            refusing.refusing = static_cast<OfTheTest::Step>(step);
            refusing.standard = standard;
            {
                PendingAdd graph;
                REQUIRE(counting.phases == 0);
                // Named after the recording: the selection is read at
                // the compilation.
                compiler::set_compiler(&refusing);
                REQUIRE(refused(standard, [] { torch_nntile::compile_graph(); }));
                // The counting one compiled nothing of it.
                CHECK(counting.phases == 0);
                close_session();
            }
        }
    }
}

TEST_CASE(
    "C++ recorder: a compiler's throw at an upload reaches the upload's "
    "caller, and the session needs no reset after it",
    "[recorder][compiler]")
{
    Context context;
    for(bool standard: {true, false})
    {
        INFO("standard " << standard);
        OfTheTest refusing;
        refusing.refusing = OfTheTest::Tiling;
        refusing.standard = standard;
        compiler::set_compiler(&refusing);
        {
            // The upload of a new tensor asks for the staging layout first:
            // the refusal is the upload's, and nothing was compiled.
            REQUIRE(refused(standard, [] { (void)upload({1.0f, 2.0f}); }));
            CHECK(refusing.phases == 0);
            // No reset between: the session takes the next uploads, each
            // asking the compiler selected then, and what is recorded
            // from there runs right.
            OfTheTest counting;
            compiler::set_compiler(&counting);
            PendingAdd graph;
            CHECK(counting.choices == 2);
            torch_nntile::compile_graph();
            torch_nntile::run_graph();
            torch_nntile::wait_for_all();
            at::Tensor const result = torch_nntile::test::to_cpu(graph.out);
            REQUIRE(result.numel() == 2);
            CHECK(result[0].item<float>() == 4.0f);
            CHECK(result[1].item<float>() == 6.0f);
            close_session();
        }
    }
}

TEST_CASE(
    "C++ recorder: with the gate off an upload asks the compiler, and "
    "compile_graph() stops at the gate",
    "[recorder][compiler]")
{
    Context context;
    GateOff gate_off;
    OfTheTest counting;
    compiler::set_compiler(&counting);
    {
        PendingAdd graph;
        // Ahead of the gate: both uploads asked the compiler.
        CHECK(counting.choices == 2);
        CHECK(counting.phases == 0);
        bool threw = false;
        try
        {
            torch_nntile::compile_graph();
        }
        catch(std::runtime_error const &err)
        {
            threw = true;
            CHECK(std::string(err.what()).find("disabled by default")
                  != std::string::npos);
        }
        CHECK(threw);
        // The gate is asked first: no compiler was.
        CHECK(counting.choices == 2);
        CHECK(counting.phases == 0);
        close_session();
    }
}

TEST_CASE(
    "C++ recorder: with the gate off the overwrite of a view stops at the "
    "gate, asking no compiler",
    "[recorder][compiler]")
{
    Context context;
    GateOff gate_off;
    OfTheTest counting;
    compiler::set_compiler(&counting);
    {
        PendingOverwrite graph;
        // Ahead of the gate: both uploads asked the compiler.
        CHECK(counting.choices == 2);
        bool threw = false;
        try
        {
            graph.overwrite();
        }
        catch(std::runtime_error const &err)
        {
            threw = true;
            CHECK(std::string(err.what()).find("disabled by default")
                  != std::string::npos);
        }
        CHECK(threw);
        // The overwrite reads the tensor whole first, and the read compiles
        // the work pending: the gate is asked, no compiler.
        CHECK(counting.choices == 2);
        CHECK(counting.phases == 0);
        close_session();
    }
}

TEST_CASE(
    "C++ recorder: a refusal inside the overwrite of a view is a failed "
    "compile",
    "[recorder][compiler]")
{
    Context context;
    OfTheTest counting;
    compiler::set_compiler(&counting);
    {
        PendingOverwrite graph;
        // Named after the recording: the one ask is the pending phase's
        // tiling, from the compile inside the overwrite.
        OfTheTest refusing;
        refusing.refusing = OfTheTest::Tiling;
        compiler::set_compiler(&refusing);
        REQUIRE(refused(true, [&] { graph.overwrite(); }));
        CHECK(refusing.choices == 1);
        CHECK(refusing.phases == 0);
        CHECK(counting.phases == 0);
        // A failed compile: an upload still passes, asking the compiler
        // selected then, and the session refuses to compile again until it
        // is reset.
        compiler::set_compiler(&counting);
        at::Tensor const more = upload({5.0f, 6.0f});
        CHECK(counting.choices == 3);
        bool threw = false;
        try
        {
            torch_nntile::compile_graph();
        }
        catch(std::runtime_error const &err)
        {
            threw = true;
            CHECK(std::string(err.what()).find(
                      "reset_graph_session() is required")
                  != std::string::npos);
        }
        CHECK(threw);
        CHECK(counting.phases == 0);
        close_session();
    }
}
