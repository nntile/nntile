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

#include <nntile/tensor/graph.hh>
#include <nntile/tensor/ops/add.hh>
#include <nntile/tensor/ops/fill.hh>
#include <nntile/tensor/ops/invalidate.hh>
#include <nntile/tensor/ops/scale.hh>
#include <nntile/tensor/ops/scatter.hh>
#include <nntile/tensor/ops/unregister.hh>
#include <nntile/tensor/phase_codec.hh>

#include <catch2/catch_test_macros.hpp>

#include "context_fixture.hh"

#include <cstdint>
#include <cstdlib>
#include <cstring>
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
        nlohmann::json const bad = {
            {"nodes", 7},
            {"ops", nlohmann::json::array()},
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


