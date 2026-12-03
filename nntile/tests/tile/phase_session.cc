/*! @copyright (c) 2022-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *                 2023-2026    Artificial Intelligence Research Institute
 *                              (AIRI), Russia. All rights reserved.
 *
 * NNTile is software framework for fast training of big neural networks on
 * distributed-memory heterogeneous systems with GPU acceleration.
 *
 * @file nntile/tests/tile/phase_session.cc
 * Test the daemon's PhaseSession: replay, residency, gather and
 * invalidation.
 *
 * @version 2.0.0
 * */

#include <nntile/phase_session.hh>

#include <nntile/base_types.hh>

#include <nntile/runtime.hh>
#include <nntile/tensor/graph.hh>
#include <nntile/tensor/ops/add.hh>
#include <nntile/tensor/ops/adam_step.hh>
#include <nntile/tensor/ops/embedding.hh>
#include <nntile/tensor/ops/embedding_backward.hh>
#include <nntile/tensor/ops/fill.hh>
#include <nntile/tensor/ops/gemm.hh>
#include <nntile/tensor/ops/invalidate.hh>
#include <nntile/tensor/ops/mask_scalar.hh>
#include <nntile/tensor/ops/scale.hh>
#include <nntile/tensor/ops/scatter.hh>
#include <nntile/tensor/ops/unregister.hh>
#include <nntile/tensor/phase_codec.hh>
#include <nntile/tensor/tensor_graph_tiling.hh>
#include <nntile/tile/append_tensor_graph_phase.hh>
#include <nntile/tile/graph.hh>
#include <nntile/tile/lowering_context.hh>

#include <catch2/catch_test_macros.hpp>

#include "context_fixture.hh"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

using namespace nntile;

namespace
{

std::vector<float> as_floats(std::vector<std::uint8_t> const &payload)
{
    REQUIRE(payload.size() % sizeof(float) == 0);
    std::vector<float> values(payload.size() / sizeof(float));
    std::memcpy(values.data(), payload.data(), payload.size());
    return values;
}

//! Wire bytes for values of ``dtype``, built the same way the session's
//! gather builds them (FP16/BF16 narrow through float).
std::vector<std::uint8_t> encode_values(
    DataType dtype, std::vector<double> const &values)
{
    std::vector<std::uint8_t> bytes;
    for(double value: values)
    {
        switch(dtype)
        {
            case DataType::FP32:
            {
                float const scalar = static_cast<float>(value);
                auto const *p =
                    reinterpret_cast<std::uint8_t const *>(&scalar);
                bytes.insert(bytes.end(), p, p + sizeof(float));
                break;
            }
            case DataType::FP64:
            {
                auto const *p =
                    reinterpret_cast<std::uint8_t const *>(&value);
                bytes.insert(bytes.end(), p, p + sizeof(double));
                break;
            }
            case DataType::FP16:
            {
                nntile::fp16_t const scalar(static_cast<float>(value));
                auto const *p =
                    reinterpret_cast<std::uint8_t const *>(&scalar.value);
                bytes.insert(bytes.end(), p, p + 2);
                break;
            }
            case DataType::BF16:
            {
                nntile::bf16_t const scalar(static_cast<float>(value));
                auto const *p =
                    reinterpret_cast<std::uint8_t const *>(&scalar.value);
                bytes.insert(bytes.end(), p, p + 2);
                break;
            }
            case DataType::INT64:
            {
                std::int64_t const scalar =
                    static_cast<std::int64_t>(value);
                auto const *p =
                    reinterpret_cast<std::uint8_t const *>(&scalar);
                bytes.insert(bytes.end(), p, p + sizeof(std::int64_t));
                break;
            }
            case DataType::BOOL:
            {
                std::uint8_t const scalar = value != 0.0 ? 1 : 0;
                bytes.push_back(scalar);
                break;
            }
            default:
                FAIL("unsupported test dtype");
        }
    }
    return bytes;
}

//! Decode wire bytes back to the float the session widens them to.
std::vector<float> decode_fp16_bf16(
    DataType dtype, std::vector<std::uint8_t> const &bytes)
{
    REQUIRE(bytes.size() % 2 == 0);
    std::vector<float> values(bytes.size() / 2);
    for(std::size_t i = 0; i < values.size(); ++i)
    {
        if(dtype == DataType::FP16)
        {
            nntile::fp16_t value;
            std::memcpy(&value.value, bytes.data() + 2 * i, 2);
            values[i] = static_cast<float>(value);
        }
        else
        {
            REQUIRE(dtype == DataType::BF16);
            nntile::bf16_t value;
            std::memcpy(&value.value, bytes.data() + 2 * i, 2);
            values[i] = static_cast<float>(value);
        }
    }
    return values;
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

} // namespace

TEST_CASE_METHOD(nntile::test::ContextFixture,
    "PhaseSession keeps a weight resident across two phases",
    "[phase_session]")
{
    TensorGraph client("client");
    nntile::TensorRef w = client.data({4});
    w->set_name("w");
    nntile::TensorRef x = client.data({4});
    x->set_name("x");
    nntile::TensorRef y = client.data({4});
    y->set_name("y");

    tensor::fill(Scalar{2.0}, w);
    tensor::fill(Scalar{3.0}, x);
    tensor::add(Scalar{1.0}, w, Scalar{1.0}, x, y);

    PhaseSession session;
    nlohmann::json const phase1 = tensor::encode_phase(client);
    client.seal_phase();
    std::vector<std::uint8_t> payload =
        session.flush(phase1,
            {static_cast<std::int64_t>(y->id())}, {});
    REQUIRE(as_floats(payload) == std::vector<float>{5, 5, 5, 5});
    REQUIRE(session.resident_nodes() >= 3);

    // The weight stays resident: the second phase reads it without a new
    // ingress.
    nntile::TensorRef z = client.data({4});
    z->set_name("z");
    tensor::add(Scalar{1.0}, w, Scalar{1.0}, y, z);
    nlohmann::json const phase2 = tensor::encode_phase(client);
    client.seal_phase();
    payload = session.flush(phase2,
            {static_cast<std::int64_t>(z->id())}, {});
    REQUIRE(as_floats(payload) == std::vector<float>{7, 7, 7, 7});

    // An empty phase only gathers the resident value.
    nlohmann::json const empty = tensor::encode_phase(client);
    payload = session.flush(empty,
            {static_cast<std::int64_t>(z->id())}, {});
    REQUIRE(as_floats(payload) == std::vector<float>{7, 7, 7, 7});
}

TEST_CASE_METHOD(nntile::test::ContextFixture,
    "PhaseSession drops an invalidated node", "[phase_session]")
{
    TensorGraph client("client");
    nntile::TensorRef a = client.data({4});
    a->set_name("a");
    nntile::TensorRef b = client.data({4});
    b->set_name("b");
    tensor::fill(Scalar{1.0}, a);
    tensor::fill(Scalar{2.0}, b);

    PhaseSession session;
    nlohmann::json const phase = tensor::encode_phase(client);
    client.seal_phase();
    session.flush(phase,
            {static_cast<std::int64_t>(a->id())}, {});
    std::size_t const before = session.resident_nodes();

    // W-12: the id is dropped before the replay, and a later gather of it
    // is Internal.
    session.flush(tensor::encode_phase(client), {},
            {static_cast<std::int64_t>(a->id())});
    REQUIRE(session.resident_nodes() == before - 1);

    bool threw = false;
    try
    {
        session.flush(tensor::encode_phase(client),
            {static_cast<std::int64_t>(a->id())}, {});
    }
    catch(PhaseSessionError const &err)
    {
        threw = true;
        REQUIRE(err.code == "Internal");
    }
    REQUIRE(threw);
}

TEST_CASE_METHOD(nntile::test::ContextFixture,
    "PhaseSession binds staged ingress", "[phase_session]")
{
    TensorGraph client("client");
    nntile::TensorRef staging = client.data({4});
    staging->set_name("staging");
    nntile::TensorRef logical = client.data({4});
    logical->set_name("logical");
    tensor::scatter(staging, logical);
    tensor::unregister(staging);

    PhaseSession session;
    nlohmann::json const phase = tensor::encode_phase(client);
    client.seal_phase();

    std::vector<std::uint8_t> bytes(4 * sizeof(float));
    float const values[4] = {1.5f, -2.0f, 3.25f, 4.0f};
    std::memcpy(bytes.data(), values, bytes.size());
    session.stage_ingress(static_cast<std::int64_t>(staging->id()), bytes);

    std::vector<std::uint8_t> payload = session.flush(phase,
        {static_cast<std::int64_t>(logical->id())}, {});
    REQUIRE(as_floats(payload) == std::vector<float>{1.5f, -2.0f, 3.25f, 4.0f});

    // W-12: a staging id the session no longer holds is skipped, not an
    // error.
    session.flush(tensor::encode_phase(client), {},
        {static_cast<std::int64_t>(staging->id())});

    // S-5 erases the entry: a second ingress for the same logical node
    // through a fresh staging node works, and the first entry is gone.
    nntile::TensorRef staging2 = client.data({4});
    staging2->set_name("staging2");
    nntile::TensorRef logical2 = client.data({4});
    logical2->set_name("logical2");
    tensor::scatter(staging2, logical2);
    tensor::unregister(staging2);
    nlohmann::json const phase2 = tensor::encode_phase(client);
    client.seal_phase();
    float const values2[4] = {5.0f, 6.0f, 7.0f, 8.0f};
    std::memcpy(bytes.data(), values2, bytes.size());
    session.stage_ingress(static_cast<std::int64_t>(staging2->id()), bytes);
    payload = session.flush(phase2,
        {static_cast<std::int64_t>(logical2->id())}, {});
    REQUIRE(as_floats(payload) == std::vector<float>{5, 6, 7, 8});
}

TEST_CASE_METHOD(nntile::test::ContextFixture,
    "PhaseSession executes invalidate and unregister ops", "[phase_session]")
{
    TensorGraph client("client");
    nntile::TensorRef a = client.data({4});
    a->set_name("a");
    nntile::TensorRef b = client.data({4});
    b->set_name("b");
    tensor::fill(Scalar{1.0}, a);
    tensor::fill(Scalar{2.0}, b);
    tensor::invalidate(a);
    tensor::unregister(b);

    PhaseSession session;
    nlohmann::json const phase = tensor::encode_phase(client);
    client.seal_phase();
    session.flush(phase, {}, {});
    // Both ids were dropped by the phase's own ops.
    REQUIRE(session.resident_nodes() == 0);

    bool threw = false;
    try
    {
        session.flush(tensor::encode_phase(client),
            {static_cast<std::int64_t>(a->id())}, {});
    }
    catch(PhaseSessionError const &err)
    {
        threw = true;
        REQUIRE(err.code == "Internal");
        REQUIRE(std::string(err.what()).find(std::to_string(a->id())) !=
            std::string::npos);
    }
    REQUIRE(threw);
}

TEST_CASE_METHOD(nntile::test::ContextFixture,
    "PhaseSession refuses an over-cap gather before lowering",
    "[phase_session]")
{
    TensorGraph client("client");
    std::vector<std::int64_t> gather;
    for(int i = 0; i < 3; ++i)
    {
        nntile::TensorRef big = client.data({200000000});
        big->set_name("big" + std::to_string(i));
        tensor::fill(Scalar{1.0}, big);
        gather.push_back(static_cast<std::int64_t>(big->id()));
    }
    nlohmann::json const phase = tensor::encode_phase(client);
    client.seal_phase();

    PhaseSession session;
    bool threw = false;
    try
    {
        session.flush(phase, gather, {});
    }
    catch(PhaseSessionError const &err)
    {
        threw = true;
        REQUIRE(err.code == "Limit");
    }
    REQUIRE(threw);
}

TEST_CASE_METHOD(nntile::test::ContextFixture,
    "PhaseSession maps unknown and invalid phases", "[phase_session]")
{
    PhaseSession session;

    nlohmann::json const unknown = {
        {"nodes", nlohmann::json::array()},
        {"ops", nlohmann::json::array({{{"op_name", "NOT_AN_OP"}}})},
    };
    bool threw = false;
    try
    {
        session.flush(unknown, {}, {});
    }
    catch(PhaseSessionError const &err)
    {
        threw = true;
        REQUIRE(err.code == "UnknownOp");
        REQUIRE(std::string(err.what()).find("op 0") != std::string::npos);
    }
    REQUIRE(threw);

    // ADD with mismatched input shapes: the replay records the op, the
    // library's own validation throws, and the op index is named. The
    // session is dead after the first throw, so this is a fresh one.
    nlohmann::json const invalid = {
        {"nodes", nlohmann::json::array({
            {{"id", 0}, {"shape", {4}}, {"dtype", "float32"}, {"name", "a"}},
            {{"id", 1}, {"shape", {3}}, {"dtype", "float32"}, {"name", "b"}},
            {{"id", 2}, {"shape", {4}}, {"dtype", "float32"}, {"name", "c"}},
        })},
        {"ops", nlohmann::json::array({
            {{"op_name", "ADD"}, {"inputs", {0, 1}}, {"outputs", {2}}},
        })},
    };
    threw = false;
    PhaseSession second;
    try
    {
        second.flush(invalid, {}, {});
    }
    catch(PhaseSessionError const &err)
    {
        threw = true;
        REQUIRE(err.code == "InvalidPhase");
        REQUIRE(std::string(err.what()).find("op 0 (ADD)") !=
            std::string::npos);
    }
    REQUIRE(threw);

    // The session is poisoned after a throw.
    threw = false;
    try
    {
        second.flush(nlohmann::json::object(), {}, {});
    }
    catch(PhaseSessionError const &err)
    {
        threw = true;
        REQUIRE(err.code == "Internal");
    }
    REQUIRE(threw);
}

TEST_CASE_METHOD(nntile::test::ContextFixture,
    "PhaseSession maps an unknown node dtype to UnknownOp", "[phase_session]")
{
    // The library's dtype parser is the "UnknownOp:" throw; the node-spec
    // catch must classify it like the op loop, not as InvalidPhase.
    PhaseSession session;
    nlohmann::json const bad = {
        {"nodes", nlohmann::json::array({
            {{"id", 0}, {"shape", {4}}, {"dtype", "int32"},
                {"name", "a"}},
        })},
        {"ops", nlohmann::json::array({
            {{"op_name", "FILL"}, {"inputs", nlohmann::json::array()},
                {"outputs", {0}}, {"attrs", {{"val", 1.0}}}},
        })},
    };
    bool threw = false;
    try
    {
        session.flush(bad, {}, {});
    }
    catch(PhaseSessionError const &err)
    {
        threw = true;
        REQUIRE(err.code == "UnknownOp");
        // The message names the offending dtype (and so the node spec).
        REQUIRE(std::string(err.what()).find("int32") != std::string::npos);
    }
    REQUIRE(threw);
}

TEST_CASE_METHOD(nntile::test::ContextFixture,
    "PhaseSession rejects bad scalar attributes as InvalidPhase",
    "[phase_session]")
{
    auto reject = [](nlohmann::json const &value)
    {
        PhaseSession session;
        nlohmann::json const bad = {
            {"nodes", nlohmann::json::array({
                {{"id", 0}, {"shape", {4}}, {"dtype", "float32"},
                    {"name", "a"}},
            })},
            {"ops", nlohmann::json::array({
                {{"op_name", "FILL"}, {"inputs", nlohmann::json::array()},
                    {"outputs", {0}}, {"attrs", {{"val", value}}}},
            })},
        };
        bool threw = false;
        try
        {
            session.flush(bad, {}, {});
        }
        catch(PhaseSessionError const &err)
        {
            threw = true;
            REQUIRE(err.code == "InvalidPhase");
            REQUIRE(std::string(err.what()).find("val") !=
                std::string::npos);
        }
        REQUIRE(threw);
    };

    SECTION("unknown string")
    {
        reject("bogus");
    }
    SECTION("boolean")
    {
        reject(true);
    }
    SECTION("array")
    {
        reject(nlohmann::json::array({1, 2}));
    }
}

TEST_CASE_METHOD(nntile::test::ContextFixture,
    "PhaseSession gather payload is the mixed-dtype gather sum",
    "[phase_session]")
{
    TensorGraph client("client");
    nntile::TensorRef a = client.data({2, 3}, DataType::FP32);
    a->set_name("a");
    nntile::TensorRef b = client.data({4}, DataType::FP64);
    b->set_name("b");
    nntile::TensorRef c = client.data({5}, DataType::FP16);
    c->set_name("c");
    tensor::fill(Scalar{1.0}, a);
    tensor::fill(Scalar{2.0}, b);
    tensor::fill(Scalar{3.0}, c);

    PhaseSession session;
    nlohmann::json const phase = tensor::encode_phase(client);
    client.seal_phase();
    std::vector<std::int64_t> const gather_ids = {
        static_cast<std::int64_t>(a->id()),
        static_cast<std::int64_t>(b->id()),
        static_cast<std::int64_t>(c->id()),
    };
    std::vector<std::uint8_t> const payload =
        session.flush(phase, gather_ids, {});
    std::size_t const expected = 6 * sizeof(float) + 4 * sizeof(double)
        + 5 * sizeof(nntile::fp16_t);
    REQUIRE(expected == 66);
    REQUIRE(payload.size() == expected);
    REQUIRE(session.last_gather_bytes() == expected);
}

TEST_CASE_METHOD(nntile::test::ContextFixture,
    "PhaseSession maps non-array nodes and ops to InvalidPhase",
    "[phase_session]")
{
    SECTION("ops is not an array")
    {
        PhaseSession session;
        nlohmann::json const bad = {
            {"nodes", nlohmann::json::array()},
            {"ops", 7},
        };
        bool threw = false;
        try
        {
            session.flush(bad, {}, {});
        }
        catch(PhaseSessionError const &err)
        {
            threw = true;
            REQUIRE(err.code == "InvalidPhase");
        }
        REQUIRE(threw);
    }
    SECTION("nodes is not an array")
    {
        PhaseSession session;
        // A non-empty op keeps this from being an S-1 gather-only phase,
        // which deliberately skips reading the node list.
        nlohmann::json const bad = {
            {"nodes", 7},
            {"ops", nlohmann::json::array({
                {{"op_name", "FILL"}, {"inputs", nlohmann::json::array()},
                    {"outputs", {0}}, {"attrs", {{"val", 1.0}}}},
            })},
        };
        bool threw = false;
        try
        {
            session.flush(bad, {}, {});
        }
        catch(PhaseSessionError const &err)
        {
            threw = true;
            REQUIRE(err.code == "InvalidPhase");
        }
        REQUIRE(threw);
    }
}

TEST_CASE_METHOD(nntile::test::ContextFixture,
    "PhaseSession rounds an FP16 ingress and gather", "[phase_session]")
{
    TensorGraph client("client");
    nntile::TensorRef staging = client.data({4}, DataType::FP16);
    staging->set_name("staging");
    nntile::TensorRef logical = client.data({4}, DataType::FP16);
    logical->set_name("logical");
    tensor::scatter(staging, logical);
    tensor::unregister(staging);

    PhaseSession session;
    nlohmann::json const phase = tensor::encode_phase(client);
    client.seal_phase();
    std::vector<std::uint8_t> bytes(4 * sizeof(std::uint16_t));
    for(int i = 0; i < 4; ++i)
    {
        nntile::fp16_t const value(static_cast<float>(i) + 0.5f);
        std::memcpy(bytes.data() + 2 * i, &value.value, 2);
    }
    session.stage_ingress(static_cast<std::int64_t>(staging->id()), bytes);
    std::vector<std::uint8_t> const payload = session.flush(phase,
        {static_cast<std::int64_t>(logical->id())}, {});
    REQUIRE(payload.size() == bytes.size());
    for(int i = 0; i < 4; ++i)
    {
        nntile::fp16_t value;
        std::memcpy(&value.value, payload.data() + 2 * i, 2);
        REQUIRE(static_cast<float>(value) ==
            static_cast<float>(i) + 0.5f);
    }
}

TEST_CASE_METHOD(nntile::test::ContextFixture,
    "PhaseSession keeps a phase-1 value resident across ten phases",
    "[phase_session]")
{
    // Pins residency only: the weight changes every phase (a new FILL
    // each time), while ``y`` is produced only in phase 1 and is gathered
    // only at the end. It must survive nine later phases untouched. This
    // does not distinguish compaction from a full-history replay: both
    // are semantically equivalent here, and only an internal counter
    // could tell them apart.
    TensorGraph client("client");
    nntile::TensorRef w = client.data({4});
    w->set_name("w");
    nntile::TensorRef x = client.data({4});
    x->set_name("x");
    nntile::TensorRef y = client.data({4});
    y->set_name("y");
    tensor::fill(Scalar{1.0}, w);
    tensor::fill(Scalar{2.0}, x);
    tensor::add(Scalar{1.0}, w, Scalar{1.0}, x, y);

    PhaseSession session;
    // Phase 1: produce y = w + x = 3, gather nothing.
    nlohmann::json const phase1 = tensor::encode_phase(client);
    client.seal_phase();
    session.flush(phase1, {}, {});

    // Phases 2..9: change the resident weight each time.
    for(int phase = 2; phase <= 9; ++phase)
    {
        tensor::fill(Scalar{static_cast<float>(phase)}, w);
        nlohmann::json const current = tensor::encode_phase(client);
        client.seal_phase();
        session.flush(current, {}, {});
    }

    // Phase 10: change the weight once more and gather both the weight
    // and the value produced in phase 1.
    tensor::fill(Scalar{10.0}, w);
    nlohmann::json const phase10 = tensor::encode_phase(client);
    client.seal_phase();
    std::vector<std::uint8_t> const payload = session.flush(phase10,
        {static_cast<std::int64_t>(y->id()),
            static_cast<std::int64_t>(w->id())}, {});
    REQUIRE(as_floats(payload) ==
        std::vector<float>{3, 3, 3, 3, 10, 10, 10, 10});
}

// Transport-only: this pins the widen-on-ingress / narrow-on-gather byte
// pairing, not arithmetic.
TEST_CASE_METHOD(nntile::test::ContextFixture,
    "PhaseSession transport round trips every wire dtype through staged "
    "ingress", "[phase_session]")
{
    struct Case
    {
        DataType dtype;
        char const *name;
    };
    Case const cases[] = {
        {DataType::FP32, "float32"},
        {DataType::FP64, "float64"},
        {DataType::FP16, "float16"},
        {DataType::BF16, "bfloat16"},
        {DataType::INT64, "int64"},
        {DataType::BOOL, "bool"},
    };
    for(Case const &entry: cases)
    {
        DYNAMIC_SECTION("dtype " << entry.name)
        {
            TensorGraph client("client");
            nntile::TensorRef staging = client.data({4}, entry.dtype);
            staging->set_name("staging");
            nntile::TensorRef logical = client.data({4}, entry.dtype);
            logical->set_name("logical");
            tensor::scatter(staging, logical);
            tensor::unregister(staging);

            PhaseSession session;
            nlohmann::json const phase = tensor::encode_phase(client);
            client.seal_phase();

            std::vector<double> const values = entry.dtype ==
                DataType::BOOL
                ? std::vector<double>{1, 0, 1, 0}
                : std::vector<double>{1.0, -2.0, 3.5, 4.0};
            std::vector<std::uint8_t> const bytes =
                encode_values(entry.dtype, values);
            session.stage_ingress(
                static_cast<std::int64_t>(staging->id()), bytes);
            std::vector<std::uint8_t> const payload = session.flush(phase,
                {static_cast<std::int64_t>(logical->id())}, {});
            REQUIRE(payload == bytes);
        }
    }
}

TEST_CASE_METHOD(nntile::test::ContextFixture,
    "PhaseSession scales FP16 and BF16 values between ingress and gather",
    "[phase_session]")
{
    // The phase stores FP16/BF16 as float internally, runs SCALE in float
    // and narrows on gather. Non-exact values and an asymmetric operation
    // make a widen/narrow swap, a missing scale or a rounding error fail.
    struct Case
    {
        DataType dtype;
        char const *name;
        double large;
    };
    Case const cases[] = {
        {DataType::FP16, "float16", 20000.0},
        {DataType::BF16, "bfloat16", 1.0e30},
    };
    for(Case const &entry: cases)
    {
        DYNAMIC_SECTION("dtype " << entry.name)
        {
            TensorGraph client("client");
            nntile::TensorRef staging = client.data({4}, entry.dtype);
            staging->set_name("staging");
            nntile::TensorRef middle = client.data({4}, entry.dtype);
            middle->set_name("middle");
            nntile::TensorRef logical = client.data({4}, entry.dtype);
            logical->set_name("logical");
            // Staged bytes are bound to the SCATTER input, so pass the
            // ingress through SCATTER before the asymmetric SCALE.
            tensor::scatter(staging, middle);
            tensor::scale(Scalar{3.0}, middle, logical);
            tensor::unregister(staging);

            PhaseSession session;
            nlohmann::json const phase = tensor::encode_phase(client);
            client.seal_phase();

            std::vector<double> const values = {
                0.1, 1.0 / 3.0, entry.large, -0.7};
            std::vector<std::uint8_t> const bytes =
                encode_values(entry.dtype, values);
            session.stage_ingress(
                static_cast<std::int64_t>(staging->id()), bytes);
            std::vector<std::uint8_t> const payload = session.flush(phase,
                {static_cast<std::int64_t>(logical->id())}, {});
            REQUIRE(payload.size() == bytes.size());

            // Expected: widen the stored ingress, scale in float, then
            // narrow exactly as the gather does.
            std::vector<float> const widened =
                decode_fp16_bf16(entry.dtype, bytes);
            std::vector<double> scaled;
            scaled.reserve(widened.size());
            for(float value: widened)
            {
                scaled.push_back(3.0 * static_cast<double>(value));
            }
            REQUIRE(payload == encode_values(entry.dtype, scaled));
        }
    }
}

TEST_CASE_METHOD(nntile::test::ContextFixture,
    "PhaseSession MASK_SCALAR keeps a -inf value across the wire",
    "[phase_session]")
{
    // Regression for the causal-mask P0: -inf used to serialize as JSON
    // null and replay as the default 0, silently disabling the mask.
    std::vector<float> const mask = {
        0, 1, 0,
        0, 0, 1,
    };
    std::vector<float> const A = {
        1, 2, 3,
        4, 5, 6,
    };

    // Local reference: the same tensor graph, compiled and run locally.
    std::vector<float> expected;
    {
        TensorGraph local("local_mask");
        nntile::TensorRef m = local.data({2, 3}, DataType::BOOL);
        m->set_name("mask");
        nntile::TensorRef a = local.data({2, 3});
        a->set_name("a");
        tensor::mask_scalar(
            m, -std::numeric_limits<Scalar>::infinity(), a, 0);
        a->set_name("a_out");

        TensorGraph::PhaseSnapshot const phase = local.seal_phase();
        auto tiling = std::make_shared<TensorGraphTiling>();
        tiling->ensure_phase_layouts(local, phase);
        TileGraph tile("local_mask_tile");
        TileGraphIncrementalState inc;
        TensorNodeToTileMap map;
        append_tensor_graph_phase(local, phase, tiling, tile, inc, map);
        Runtime runtime(tile);
        runtime.compile();
        runtime.bind_data(m, mask);
        runtime.bind_data(a, A);
        runtime.execute_range(0, runtime.execution_op_count());
        runtime.wait();
        expected = runtime.get_output<float>(a);
    }

    // Remote: staged ingress for the mask and operand, then the same op.
    TensorGraph client("client_mask");
    nntile::TensorRef stage_m = client.data({2, 3}, DataType::BOOL);
    nntile::TensorRef m = client.data({2, 3}, DataType::BOOL);
    m->set_name("mask");
    nntile::TensorRef stage_a = client.data({2, 3});
    nntile::TensorRef a = client.data({2, 3});
    a->set_name("a");
    tensor::scatter(stage_m, m);
    tensor::scatter(stage_a, a);
    tensor::mask_scalar(
        m, -std::numeric_limits<Scalar>::infinity(), a, 0);
    tensor::unregister(stage_m);
    tensor::unregister(stage_a);

    nlohmann::json const phase = tensor::encode_phase(client);
    client.seal_phase();
    PhaseSession session;
    session.stage_ingress(static_cast<std::int64_t>(stage_m->id()),
        encode_values(DataType::BOOL,
            std::vector<double>(mask.begin(), mask.end())));
    session.stage_ingress(static_cast<std::int64_t>(stage_a->id()),
        encode_values(DataType::FP32,
            std::vector<double>(A.begin(), A.end())));
    std::vector<std::uint8_t> const payload = session.flush(phase,
        {static_cast<std::int64_t>(a->id())}, {});
    std::vector<float> const remote = as_floats(payload);
    REQUIRE(remote.size() == expected.size());
    for(std::size_t i = 0; i < expected.size(); ++i)
    {
        if(std::isinf(expected[i]))
        {
            REQUIRE(std::isinf(remote[i]));
            REQUIRE(std::signbit(remote[i]) == std::signbit(expected[i]));
        }
        else
        {
            REQUIRE(remote[i] == expected[i]);
        }
    }
    // Masked positions (mask element false) must be -inf, not the old
    // default 0.
    REQUIRE(std::isinf(remote[0]));
    REQUIRE(std::isinf(remote[2]));
}

TEST_CASE_METHOD(nntile::test::ContextFixture,
    "PhaseSession GEMM matches a local Runtime",
    "[phase_session]")
{
    std::vector<float> const A = {
        1, 2, 3, 4,
        5, 6, 7, 8,
        9, 10, 11, 12,
    };
    std::vector<float> const B = {
        1, 0,
        0, 1,
        1, 1,
        2, -1,
    };

    // Local reference: the same tensor graph, compiled and run locally.
    std::vector<float> expected;
    {
        TensorGraph local("local_gemm");
        nntile::TensorRef a = local.data({3, 4});
        a->set_name("a");
        nntile::TensorRef b = local.data({4, 2});
        b->set_name("b");
        nntile::TensorRef c = nntile::TensorRef::adopt(
            tensor::gemm(a, b, Scalar{1.0}, false, false, 1, 0));
        c->set_name("c");

        TensorGraph::PhaseSnapshot const phase = local.seal_phase();
        auto tiling = std::make_shared<TensorGraphTiling>();
        tiling->ensure_phase_layouts(local, phase);
        TileGraph tile("local_gemm_tile");
        TileGraphIncrementalState inc;
        TensorNodeToTileMap map;
        append_tensor_graph_phase(local, phase, tiling, tile, inc, map);
        Runtime runtime(tile);
        runtime.compile();
        runtime.bind_data<float>(a, A);
        runtime.bind_data<float>(b, B);
        runtime.execute_range(0, runtime.execution_op_count());
        runtime.wait();
        expected = runtime.get_output<float>(c);
    }

    // Remote: staged ingress for both operands, then the same GEMM.
    TensorGraph client("client_gemm");
    nntile::TensorRef stage_a = client.data({3, 4});
    nntile::TensorRef a = client.data({3, 4});
    a->set_name("a");
    nntile::TensorRef stage_b = client.data({4, 2});
    nntile::TensorRef b = client.data({4, 2});
    b->set_name("b");
    tensor::scatter(stage_a, a);
    tensor::scatter(stage_b, b);
    nntile::TensorRef c = nntile::TensorRef::adopt(
        tensor::gemm(a, b, Scalar{1.0}, false, false, 1, 0));
    c->set_name("c");
    tensor::unregister(stage_a);
    tensor::unregister(stage_b);

    nlohmann::json const phase = tensor::encode_phase(client);
    client.seal_phase();
    PhaseSession session;
    session.stage_ingress(static_cast<std::int64_t>(stage_a->id()),
        encode_values(DataType::FP32,
            std::vector<double>(A.begin(), A.end())));
    session.stage_ingress(static_cast<std::int64_t>(stage_b->id()),
        encode_values(DataType::FP32,
            std::vector<double>(B.begin(), B.end())));
    std::vector<std::uint8_t> const payload = session.flush(phase,
        {static_cast<std::int64_t>(c->id())}, {});
    REQUIRE(as_floats(payload) == expected);
}

TEST_CASE_METHOD(nntile::test::ContextFixture,
    "PhaseSession ADD matches a local Runtime",
    "[phase_session]")
{
    std::vector<float> const A = {
        1, 2, 3, 4,
        5, 6, 7, 8,
    };
    std::vector<float> const B = {
        10, 20, 30, 40,
        50, 60, 70, 80,
    };

    std::vector<float> expected;
    {
        TensorGraph local("local_add");
        nntile::TensorRef a = local.data({2, 4});
        a->set_name("a");
        nntile::TensorRef b = local.data({2, 4});
        b->set_name("b");
        nntile::TensorRef c = local.data({2, 4});
        c->set_name("c");
        tensor::add(Scalar{2.0}, a, Scalar{3.0}, b, c);

        TensorGraph::PhaseSnapshot const phase = local.seal_phase();
        auto tiling = std::make_shared<TensorGraphTiling>();
        tiling->ensure_phase_layouts(local, phase);
        TileGraph tile("local_add_tile");
        TileGraphIncrementalState inc;
        TensorNodeToTileMap map;
        append_tensor_graph_phase(local, phase, tiling, tile, inc, map);
        Runtime runtime(tile);
        runtime.compile();
        runtime.bind_data<float>(a, A);
        runtime.bind_data<float>(b, B);
        runtime.execute_range(0, runtime.execution_op_count());
        runtime.wait();
        expected = runtime.get_output<float>(c);
    }

    TensorGraph client("client_add");
    nntile::TensorRef stage_a = client.data({2, 4});
    nntile::TensorRef a = client.data({2, 4});
    a->set_name("a");
    nntile::TensorRef stage_b = client.data({2, 4});
    nntile::TensorRef b = client.data({2, 4});
    b->set_name("b");
    nntile::TensorRef c = client.data({2, 4});
    c->set_name("c");
    tensor::scatter(stage_a, a);
    tensor::scatter(stage_b, b);
    tensor::add(Scalar{2.0}, a, Scalar{3.0}, b, c);
    tensor::unregister(stage_a);
    tensor::unregister(stage_b);

    nlohmann::json const phase = tensor::encode_phase(client);
    client.seal_phase();
    PhaseSession session;
    session.stage_ingress(static_cast<std::int64_t>(stage_a->id()),
        encode_values(DataType::FP32,
            std::vector<double>(A.begin(), A.end())));
    session.stage_ingress(static_cast<std::int64_t>(stage_b->id()),
        encode_values(DataType::FP32,
            std::vector<double>(B.begin(), B.end())));
    std::vector<std::uint8_t> const payload = session.flush(phase,
        {static_cast<std::int64_t>(c->id())}, {});
    REQUIRE(as_floats(payload) == expected);
}

TEST_CASE_METHOD(nntile::test::ContextFixture,
    "PhaseSession linear layer (gemm + add) matches a local Runtime",
    "[phase_session]")
{
    // y = x @ W^T + bias. The bias is materialised at full output shape so
    // the phase is exactly gemm followed by add, the pair a linear layer
    // lowers to.
    std::vector<float> const x_values = {
        1, 2, 3, 4,
        5, 6, 7, 8,
        9, 10, 11, 12,
    };
    std::vector<float> const w_values = {
        1, 0, -1, 2,
        0.5, 1, 0, -0.5,
    };
    std::vector<float> const bias_values = {
        0.25, -0.5,
        1, 2,
        -1, 0,
    };

    std::vector<float> expected;
    {
        TensorGraph local("local_linear");
        nntile::TensorRef x = local.data({3, 4});
        x->set_name("x");
        nntile::TensorRef w = local.data({2, 4});
        w->set_name("w");
        nntile::TensorRef bias = local.data({3, 2});
        bias->set_name("bias");
        nntile::TensorRef y = nntile::TensorRef::adopt(
            tensor::gemm(x, w, Scalar{1.0}, false, true, 1, 0));
        y->set_name("y");
        nntile::TensorRef out = nntile::TensorRef::adopt(
            tensor::add(Scalar{1.0}, y, Scalar{1.0}, bias));
        out->set_name("out");

        TensorGraph::PhaseSnapshot const phase = local.seal_phase();
        auto tiling = std::make_shared<TensorGraphTiling>();
        tiling->ensure_phase_layouts(local, phase);
        TileGraph tile("local_linear_tile");
        TileGraphIncrementalState inc;
        TensorNodeToTileMap map;
        append_tensor_graph_phase(local, phase, tiling, tile, inc, map);
        Runtime runtime(tile);
        runtime.compile();
        runtime.bind_data<float>(x, x_values);
        runtime.bind_data<float>(w, w_values);
        runtime.bind_data<float>(bias, bias_values);
        runtime.execute_range(0, runtime.execution_op_count());
        runtime.wait();
        expected = runtime.get_output<float>(out);
    }

    TensorGraph client("client_linear");
    nntile::TensorRef stage_x = client.data({3, 4});
    nntile::TensorRef x = client.data({3, 4});
    x->set_name("x");
    nntile::TensorRef stage_w = client.data({2, 4});
    nntile::TensorRef w = client.data({2, 4});
    w->set_name("w");
    nntile::TensorRef stage_bias = client.data({3, 2});
    nntile::TensorRef bias = client.data({3, 2});
    bias->set_name("bias");
    tensor::scatter(stage_x, x);
    tensor::scatter(stage_w, w);
    tensor::scatter(stage_bias, bias);
    nntile::TensorRef y = nntile::TensorRef::adopt(
        tensor::gemm(x, w, Scalar{1.0}, false, true, 1, 0));
    y->set_name("y");
    nntile::TensorRef out = nntile::TensorRef::adopt(
        tensor::add(Scalar{1.0}, y, Scalar{1.0}, bias));
    out->set_name("out");
    tensor::unregister(stage_x);
    tensor::unregister(stage_w);
    tensor::unregister(stage_bias);

    nlohmann::json const phase = tensor::encode_phase(client);
    client.seal_phase();
    PhaseSession session;
    session.stage_ingress(static_cast<std::int64_t>(stage_x->id()),
        encode_values(DataType::FP32,
            std::vector<double>(x_values.begin(), x_values.end())));
    session.stage_ingress(static_cast<std::int64_t>(stage_w->id()),
        encode_values(DataType::FP32,
            std::vector<double>(w_values.begin(), w_values.end())));
    session.stage_ingress(static_cast<std::int64_t>(stage_bias->id()),
        encode_values(DataType::FP32,
            std::vector<double>(bias_values.begin(), bias_values.end())));
    std::vector<std::uint8_t> const payload = session.flush(phase,
        {static_cast<std::int64_t>(out->id())}, {});
    REQUIRE(as_floats(payload) == expected);
}

TEST_CASE_METHOD(nntile::test::ContextFixture,
    "PhaseSession optimizer step matches a local Runtime",
    "[phase_session]")
{
    std::vector<float> const grad_values = {
        0.1f, -0.2f, 0.3f, -0.4f, 0.5f, -0.6f};
    std::vector<float> const first_values = {
        0.01f, 0.02f, -0.03f, 0.04f, -0.05f, 0.06f};
    std::vector<float> const second_values = {
        0.11f, 0.12f, 0.13f, 0.14f, 0.15f, 0.16f};
    std::vector<float> const p_values = {
        1.0f, -1.0f, 2.0f, -2.0f, 3.0f, -3.0f};

    std::vector<float> expected_p;
    {
        TensorGraph local("local_adam");
        nntile::TensorRef grad = local.data({2, 3});
        grad->set_name("grad");
        nntile::TensorRef first = local.data({2, 3});
        first->set_name("first");
        nntile::TensorRef second = local.data({2, 3});
        second->set_name("second");
        nntile::TensorRef p = local.data({2, 3});
        p->set_name("p");
        tensor::adam_step(Index{1}, Scalar{0.9}, Scalar{0.999},
            Scalar{1e-8}, Scalar{0.001}, Scalar{0.0}, grad, first, second, p);

        TensorGraph::PhaseSnapshot const phase = local.seal_phase();
        auto tiling = std::make_shared<TensorGraphTiling>();
        tiling->ensure_phase_layouts(local, phase);
        TileGraph tile("local_adam_tile");
        TileGraphIncrementalState inc;
        TensorNodeToTileMap map;
        append_tensor_graph_phase(local, phase, tiling, tile, inc, map);
        Runtime runtime(tile);
        runtime.compile();
        runtime.bind_data<float>(grad, grad_values);
        runtime.bind_data<float>(first, first_values);
        runtime.bind_data<float>(second, second_values);
        runtime.bind_data<float>(p, p_values);
        runtime.execute_range(0, runtime.execution_op_count());
        runtime.wait();
        expected_p = runtime.get_output<float>(p);
    }

    TensorGraph client("client_adam");
    nntile::TensorRef stage_grad = client.data({2, 3});
    nntile::TensorRef grad = client.data({2, 3});
    grad->set_name("grad");
    nntile::TensorRef stage_first = client.data({2, 3});
    nntile::TensorRef first = client.data({2, 3});
    first->set_name("first");
    nntile::TensorRef stage_second = client.data({2, 3});
    nntile::TensorRef second = client.data({2, 3});
    second->set_name("second");
    nntile::TensorRef stage_p = client.data({2, 3});
    nntile::TensorRef p = client.data({2, 3});
    p->set_name("p");
    tensor::scatter(stage_grad, grad);
    tensor::scatter(stage_first, first);
    tensor::scatter(stage_second, second);
    tensor::scatter(stage_p, p);
    tensor::adam_step(Index{1}, Scalar{0.9}, Scalar{0.999},
        Scalar{1e-8}, Scalar{0.001}, Scalar{0.0}, grad, first, second, p);
    tensor::unregister(stage_grad);
    tensor::unregister(stage_first);
    tensor::unregister(stage_second);
    tensor::unregister(stage_p);

    nlohmann::json const phase = tensor::encode_phase(client);
    client.seal_phase();
    PhaseSession session;
    auto stage = [&](nntile::TensorRef const &node,
                     std::vector<float> const &values)
    {
        session.stage_ingress(static_cast<std::int64_t>(node->id()),
            encode_values(DataType::FP32,
                std::vector<double>(values.begin(), values.end())));
    };
    stage(stage_grad, grad_values);
    stage(stage_first, first_values);
    stage(stage_second, second_values);
    stage(stage_p, p_values);
    std::vector<std::uint8_t> const payload = session.flush(phase,
        {static_cast<std::int64_t>(p->id())}, {});
    std::vector<float> const got = as_floats(payload);
    REQUIRE(got.size() == expected_p.size());
    for(std::size_t i = 0; i < got.size(); ++i)
    {
        REQUIRE(std::abs(got[i] - expected_p[i]) < 1e-6f);
    }
}

TEST_CASE_METHOD(nntile::test::ContextFixture,
    "PhaseSession embedding forward and backward match a local Runtime",
    "[phase_session]")
{
    std::vector<std::int64_t> const index_values = {0, 1, 2, 3};
    std::vector<float> const vocab_values = {
        1, 2, 3,
        4, 5, 6,
        7, 8, 9,
        10, 11, 12,
    };

    std::vector<float> expected_embed;
    std::vector<float> expected_dvocab;
    {
        TensorGraph local("local_embed");
        nntile::TensorRef index = local.data({2, 2}, DataType::INT64);
        index->set_name("index");
        nntile::TensorRef vocab = local.data({4, 3});
        vocab->set_name("vocab");
        nntile::TensorRef embed = local.data({2, 2, 3});
        embed->set_name("embed");
        nntile::TensorRef dvocab = local.data({4, 3});
        dvocab->set_name("dvocab");
        tensor::embedding(index, vocab, embed, 2);
        tensor::embedding_backward(index, embed, dvocab, 2,
            Scalar{1.0}, Scalar{0.0}, 0);

        TensorGraph::PhaseSnapshot const phase = local.seal_phase();
        auto tiling = std::make_shared<TensorGraphTiling>();
        tiling->ensure_phase_layouts(local, phase);
        TileGraph tile("local_embed_tile");
        TileGraphIncrementalState inc;
        TensorNodeToTileMap map;
        append_tensor_graph_phase(local, phase, tiling, tile, inc, map);
        Runtime runtime(tile);
        runtime.compile();
        runtime.bind_data<std::int64_t>(index, index_values);
        runtime.bind_data<float>(vocab, vocab_values);
        runtime.execute_range(0, runtime.execution_op_count());
        runtime.wait();
        expected_embed = runtime.get_output<float>(embed);
        expected_dvocab = runtime.get_output<float>(dvocab);
    }

    TensorGraph client("client_embed");
    nntile::TensorRef stage_index = client.data({2, 2}, DataType::INT64);
    nntile::TensorRef index = client.data({2, 2}, DataType::INT64);
    index->set_name("index");
    nntile::TensorRef stage_vocab = client.data({4, 3});
    nntile::TensorRef vocab = client.data({4, 3});
    vocab->set_name("vocab");
    nntile::TensorRef embed = client.data({2, 2, 3});
    embed->set_name("embed");
    nntile::TensorRef dvocab = client.data({4, 3});
    dvocab->set_name("dvocab");
    tensor::scatter(stage_index, index);
    tensor::scatter(stage_vocab, vocab);
    tensor::embedding(index, vocab, embed, 2);
    tensor::embedding_backward(index, embed, dvocab, 2,
        Scalar{1.0}, Scalar{0.0}, 0);
    tensor::unregister(stage_index);
    tensor::unregister(stage_vocab);

    nlohmann::json const phase = tensor::encode_phase(client);
    client.seal_phase();
    PhaseSession session;
    session.stage_ingress(static_cast<std::int64_t>(stage_index->id()),
        encode_values(DataType::INT64,
            std::vector<double>(index_values.begin(), index_values.end())));
    session.stage_ingress(static_cast<std::int64_t>(stage_vocab->id()),
        encode_values(DataType::FP32,
            std::vector<double>(vocab_values.begin(), vocab_values.end())));
    std::vector<std::uint8_t> const payload = session.flush(phase,
        {static_cast<std::int64_t>(embed->id()),
         static_cast<std::int64_t>(dvocab->id())}, {});
    std::vector<float> const got = as_floats(payload);
    REQUIRE(got.size() == expected_embed.size() + expected_dvocab.size());
    std::vector<float> got_embed(got.begin(),
        got.begin() + static_cast<std::ptrdiff_t>(expected_embed.size()));
    std::vector<float> got_dvocab(
        got.begin() + static_cast<std::ptrdiff_t>(expected_embed.size()),
        got.end());
    REQUIRE(got_embed == expected_embed);
    REQUIRE(got_dvocab == expected_dvocab);
}

TEST_CASE_METHOD(nntile::test::ContextFixture,
    "PhaseSession keeps a held node's first-declared shape and dtype",
    "[phase_session]")
{
    PhaseSession session;
    nlohmann::json const first = {
        {"nodes", nlohmann::json::array({
            {{"id", 0}, {"shape", {4}}, {"dtype", "float32"},
                {"name", "a"}},
        })},
        {"ops", nlohmann::json::array({
            {{"op_name", "FILL"}, {"inputs", nlohmann::json::array()},
                {"outputs", {0}}, {"attrs", {{"val", 1.0}}}},
        })},
    };
    REQUIRE(session.flush(first, {0}, {}).size() == 4 * sizeof(float));

    // W-10: the same held id with a different shape is InvalidPhase and
    // names the id; it is never silently replaced.
    nlohmann::json const changed = {
        {"nodes", nlohmann::json::array({
            {{"id", 0}, {"shape", {3}}, {"dtype", "float32"},
                {"name", "a"}},
        })},
        {"ops", nlohmann::json::array({
            {{"op_name", "FILL"}, {"inputs", nlohmann::json::array()},
                {"outputs", {0}}, {"attrs", {{"val", 2.0}}}},
        })},
    };
    bool threw = false;
    try
    {
        session.flush(changed, {0}, {});
    }
    catch(PhaseSessionError const &err)
    {
        threw = true;
        REQUIRE(err.code == "InvalidPhase");
        REQUIRE(std::string(err.what()).find("node 0") !=
            std::string::npos);
    }
    REQUIRE(threw);
}

TEST_CASE_METHOD(nntile::test::ContextFixture,
    "PhaseSession reuses an id after INVALIDATE with a new shape",
    "[phase_session]")
{
    PhaseSession session;
    nlohmann::json const first = {
        {"nodes", nlohmann::json::array({
            {{"id", 0}, {"shape", {4}}, {"dtype", "float32"},
                {"name", "a"}},
        })},
        {"ops", nlohmann::json::array({
            {{"op_name", "FILL"}, {"inputs", nlohmann::json::array()},
                {"outputs", {0}}, {"attrs", {{"val", 1.0}}}},
            {{"op_name", "INVALIDATE"}, {"inputs", {0}},
                {"outputs", nlohmann::json::array()}, {"attrs", {}}},
        })},
    };
    session.flush(first, {}, {});
    REQUIRE(session.resident_nodes() == 0);

    // The id is free again, so a new shape is a fresh declaration.
    nlohmann::json const reused = {
        {"nodes", nlohmann::json::array({
            {{"id", 0}, {"shape", {3}}, {"dtype", "float32"},
                {"name", "a"}},
        })},
        {"ops", nlohmann::json::array({
            {{"op_name", "FILL"}, {"inputs", nlohmann::json::array()},
                {"outputs", {0}}, {"attrs", {{"val", 5.0}}}},
        })},
    };
    std::vector<std::uint8_t> const payload =
        session.flush(reused, {0}, {});
    REQUIRE(as_floats(payload) == std::vector<float>{5, 5, 5});
}

TEST_CASE_METHOD(nntile::test::ContextFixture,
    "PhaseSession gather-only phase ignores node specs",
    "[phase_session]")
{
    PhaseSession session;
    nlohmann::json const first = {
        {"nodes", nlohmann::json::array({
            {{"id", 0}, {"shape", {4}}, {"dtype", "float32"},
                {"name", "a"}},
        })},
        {"ops", nlohmann::json::array({
            {{"op_name", "FILL"}, {"inputs", nlohmann::json::array()},
                {"outputs", {0}}, {"attrs", {{"val", 3.0}}}},
        })},
    };
    session.flush(first, {}, {});

    // S-1: no ops -> only gather. A conflicting node spec must be ignored,
    // not used to drop the held node.
    nlohmann::json const empty = {
        {"nodes", nlohmann::json::array({
            {{"id", 0}, {"shape", {3}}, {"dtype", "float64"},
                {"name", "a"}},
        })},
        {"ops", nlohmann::json::array()},
    };
    std::vector<std::uint8_t> const payload =
        session.flush(empty, {0}, {});
    REQUIRE(as_floats(payload) == std::vector<float>{3, 3, 3, 3});
}

// Hidden census probe: only a re-exec'ed child names this case. Its tag
// is intentionally unique so a visible-tag filter never selects it.
TEST_CASE_METHOD(nntile::test::CudaContextFixture,
    "PhaseSession census child", "[.][census-child]")
{
    char const *chunk = std::getenv("NNHAUL_CHUNK_SIZE_MB");
    char const *limit = std::getenv("NNHAUL_LIMIT_CUDA_MEM");
    if(chunk == nullptr || std::string(chunk) != "1" ||
        limit == nullptr || std::string(limit) != "16")
    {
        SKIP("census child requires NNHAUL_CHUNK_SIZE_MB=1 and "
            "NNHAUL_LIMIT_CUDA_MEM=16");
    }
    TensorGraph client("census");
    nntile::TensorRef a = client.data({2000000});
    a->set_name("a");
    nntile::TensorRef b = client.data({2000000});
    b->set_name("b");
    nntile::TensorRef c = client.data({2000000});
    c->set_name("c");
    nntile::TensorRef d = client.data({2000000});
    d->set_name("d");
    nntile::TensorRef e = client.data({2000000});
    e->set_name("e");
    nntile::TensorRef f = client.data({2000000});
    f->set_name("f");
    nntile::TensorRef g = client.data({2000000});
    g->set_name("g");
    tensor::fill(Scalar{1.0}, a);
    tensor::fill(Scalar{2.0}, b);
    tensor::fill(Scalar{3.0}, c);
    tensor::fill(Scalar{4.0}, d);
    tensor::add(Scalar{1.0}, a, Scalar{1.0}, b, e);
    tensor::add(Scalar{1.0}, e, Scalar{1.0}, c, f);
    tensor::add(Scalar{1.0}, f, Scalar{1.0}, d, g);
    nlohmann::json const phase = tensor::encode_phase(client);
    client.seal_phase();
    PhaseSession session;
    bool threw = false;
    try
    {
        session.flush(phase,
            {static_cast<std::int64_t>(g->id())}, {});
    }
    catch(PhaseSessionError const &err)
    {
        threw = true;
        INFO("census code " << err.code << ": " << err.what());
        REQUIRE(err.code == "NoMemory");
    }
    REQUIRE(threw);

    // The fault is latched in the engine (F10): a second PhaseSession on a
    // fresh graph must fail the same way, not succeed or report Internal.
    session.teardown();
    TensorGraph client2("census2");
    nntile::TensorRef a2 = client2.data({2000000});
    nntile::TensorRef b2 = client2.data({2000000});
    nntile::TensorRef c2 = client2.data({2000000});
    nntile::TensorRef d2 = client2.data({2000000});
    nntile::TensorRef e2 = client2.data({2000000});
    nntile::TensorRef f2 = client2.data({2000000});
    nntile::TensorRef g2 = client2.data({2000000});
    tensor::fill(Scalar{1.0}, a2);
    tensor::fill(Scalar{2.0}, b2);
    tensor::fill(Scalar{3.0}, c2);
    tensor::fill(Scalar{4.0}, d2);
    tensor::add(Scalar{1.0}, a2, Scalar{1.0}, b2, e2);
    tensor::add(Scalar{1.0}, e2, Scalar{1.0}, c2, f2);
    tensor::add(Scalar{1.0}, f2, Scalar{1.0}, d2, g2);
    nlohmann::json const phase2 = tensor::encode_phase(client2);
    client2.seal_phase();
    PhaseSession second;
    bool second_threw = false;
    try
    {
        second.flush(phase2,
            {static_cast<std::int64_t>(g2->id())}, {});
    }
    catch(PhaseSessionError const &err)
    {
        second_threw = true;
        INFO("second census code " << err.code << ": " << err.what());
        REQUIRE(err.code == "NoMemory");
    }
    REQUIRE(second_threw);
}

// NoMemory: the engine's plan-time census fires when one execution's tile
// demand exceeds the device pool. The cap and chunk class are read once
// per process, so this runs in a re-exec'ed child under a 16 MiB device
// cap and the 1 MiB class. Four FP32 fill outputs of 2,000,000 elements
// are live at once: each is 8 chunks, so the live set is 32 chunks
// against a 16-chunk pool, which is more than the pool can ever cover,
// so the fault is deterministic.
TEST_CASE("PhaseSession reports a plan-time census as NoMemory",
    "[phase_session]")
{
    char self_buf[4096];
    ssize_t const self_len =
        ::readlink("/proc/self/exe", self_buf, sizeof(self_buf) - 1);
    REQUIRE(self_len > 0);
    self_buf[self_len] = '\0';
    std::string const self(self_buf);
    std::string cmd =
        "NNHAUL_CHUNK_SIZE_MB=1 NNHAUL_LIMIT_CUDA_MEM=16 " +
        shell_quote(self) + " " + shell_quote("PhaseSession census child");
    if(std::getenv("NNHAUL_CENSUS_CHILD_STDERR") == nullptr)
    {
        cmd += " 2>/dev/null";
    }
    int const status = std::system(cmd.c_str());
    INFO("census child wait status " << status);
    REQUIRE(status != -1);
    REQUIRE(WIFEXITED(status));
    REQUIRE(WEXITSTATUS(status) == 0);
}
