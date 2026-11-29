#include <nntile/tensor/tensor_ref.hh>
/*! @copyright (c) 2022-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *                 2023-present Artificial Intelligence Research Institute
 *                              (AIRI), Russia. All rights reserved.
 *
 * NNTile is software framework for fast training of big neural networks on
 * distributed-memory heterogeneous systems with GPU acceleration.
 *
 * @file nntile/tests/tile_graph/total_sum_accum.cc
 * Test TileGraph total sum accum vs nntile::core (parity).
 *
 * @version 2.0.0
 * */

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include "context_fixture.hh"
#include "test_frobenius.hh"
#include "nntile/tile/ops/total_sum_accum.hh"
#include "nntile/tile.hh"
#include "nntile/tile.hh"
#include "nntile/core/total_sum_accum.hh"
#include "nntile/core/tile.hh"
using namespace nntile; using namespace nntile; namespace tg = nntile::tile;
TEST_CASE_METHOD(nntile::test::ContextFixture, "TileGraph total_sum_accum", "[graph][tile]")
{
    const std::vector<Index> leh = {2,2}, srh = {2,2,3}, clh = {2,2}, vh = std::vector<Index>{};
    const Scalar a = 1.0; const Index ign = -1;
    TileGraph g("g");
    auto *l = g.data(leh, "lse", DataType::FP32);
    auto *s = g.data(srh, "src", DataType::FP32);
    auto *c = g.data(clh, "cl", DataType::INT64);
    auto *v = g.data(vh, "val", DataType::FP32);
    auto *cnt = g.data(vh, "count", DataType::INT64);
    auto *inv = g.data(vh, "inv_count", DataType::FP32);
    tg::total_sum_accum(a, l, s, c, v, cnt, inv, ign, false, false);
    Runtime r(g);
    r.compile();
    std::vector<float> lse(4), src(3*2*2), v0(1,0.f);
    std::vector<std::int64_t> cl(4);
    for(Index i=0;i<4;++i) lse[static_cast<size_t>(i)]=0.1f*static_cast<float>(i+1);
    for(Index i=0;i<2*2*3;++i) src[static_cast<size_t>(i)]=0.05f*static_cast<float>(i+1);
    cl[0]=0; cl[1]=1; cl[2]=2; cl[3]=0;
    r.bind_data(l, lse);
    r.bind_data(s, src);
    r.bind_data(c, cl);
    r.bind_data(v, v0);
    r.bind_data(cnt, std::vector<std::int64_t>{0});
    r.bind_data(inv, std::vector<float>{0.f});
    r.execute();
    r.wait();
    const auto gout = r.get_output<float>(v);
    nntile::core::Tile<fp32_t> L(leh), S(srh), Vref(vh);
    nntile::core::Tile<nntile::int64_t> C(clh);
    nntile::core::Tile<nntile::int64_t> CNT(vh);
    nntile::core::Tile<fp32_t> INV(vh);
    using Y = typename fp32_t::repr_t;
    { auto a1=L.acquire(ACCESS_W),a2=S.acquire(ACCESS_W);
      for(Index i=0;i<4;++i) a1[i]=Y(lse[static_cast<size_t>(i)]);
      for(Index i=0;i<2*2*3;++i) a2[i]=Y(src[static_cast<size_t>(i)]);
      a1.release(); a2.release(); }
    { auto b=C.acquire(ACCESS_W);
      b[0]=0; b[1]=1; b[2]=2; b[3]=0; b.release(); }
    { auto z=Vref.acquire(ACCESS_W); z[0]=Y(0.0f); z.release(); }
    { auto z=CNT.acquire(ACCESS_W); z[0]=0; z.release(); }
    { auto z=INV.acquire(ACCESS_W); z[0]=Y(0.0f); z.release(); }
    nntile::core::total_sum_accum<fp32_t>(-1, a, L, S, C, Vref, CNT, INV,
        ign, false, false);
    task_wait_for_all();
    float tref=0; { auto L2=Vref.acquire(ACCESS_R); tref=static_cast<float>(L2[0]); L2.release(); }
    nntile::test::require_relative_element_error(gout, std::vector<float>{tref});
}

TEST_CASE_METHOD(nntile::test::ContextFixture,
    "TileGraph total_sum_accum mean finalize", "[graph][tile]")
{
    const std::vector<Index> leh = {2, 3}, srh = {2, 3, 4},
        clh = {2, 3}, vh = {};
    const Scalar a = 1.0;
    const Index ign = -100;
    std::vector<float> lse(6), src(24);
    std::vector<std::int64_t> cl = {0, 1, -100, 2, 3, -100};
    for(Index i = 0; i < 6; ++i)
    {
        lse[static_cast<size_t>(i)] = 0.25f * static_cast<float>(i + 1);
    }
    for(Index i = 0; i < 24; ++i)
    {
        src[static_cast<size_t>(i)] = 0.1f * static_cast<float>(i);
    }
    double sum = 0.0;
    Index count = 0;
    for(Index i = 0; i < 6; ++i)
    {
        if(cl[static_cast<size_t>(i)] == ign)
        {
            continue;
        }
        sum += static_cast<double>(lse[static_cast<size_t>(i)])
            - static_cast<double>(src[static_cast<size_t>(
                cl[static_cast<size_t>(i)] + i * 4)]);
        ++count;
    }
    REQUIRE(count == 4);
    float const ref_mean = static_cast<float>(sum / count);

    TileGraph g("mean");
    auto *l = g.data(leh, "lse", DataType::FP32);
    auto *s = g.data(srh, "src", DataType::FP32);
    auto *c = g.data(clh, "cl", DataType::INT64);
    auto *v = g.data(vh, "val", DataType::FP32);
    auto *cnt = g.data(vh, "count", DataType::INT64);
    auto *inv = g.data(vh, "inv_count", DataType::FP32);
    tg::total_sum_accum(a, l, s, c, v, cnt, inv, ign, true, false);
    tg::total_sum_accum(a, nullptr, nullptr, nullptr, v, cnt, inv, ign, true,
        true);
    Runtime r(g);
    r.compile();
    r.bind_data(l, lse);
    r.bind_data(s, src);
    r.bind_data(c, cl);
    r.bind_data(v, std::vector<float>{0.0f});
    r.bind_data(cnt, std::vector<std::int64_t>{0});
    r.bind_data(inv, std::vector<float>{0.0f});
    r.execute();
    r.wait();

    auto got_val = r.get_output<float>(v);
    auto got_count = r.get_output<std::int64_t>(cnt);
    auto got_inv = r.get_output<float>(inv);
    REQUIRE(got_count.size() == 1);
    REQUIRE(got_count[0] == count);
    REQUIRE(got_inv[0] == Catch::Approx(0.25f));
    REQUIRE(got_val[0] == Catch::Approx(ref_mean).epsilon(1e-5));
}
