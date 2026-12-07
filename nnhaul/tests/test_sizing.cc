/*! @copyright (c) 2026-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *
 * NNHaul is a task-based dynamic execution engine over N memory nodes:
 * a virtual planner builds one plan per batch from a drained snapshot,
 * and a literal executor issues exactly the planned operations on the
 * lanes of the node inventory.
 *
 * @file tests/test_sizing.cc
 * The two sizing rules of init (src/sizing.hh) as what they are, pure
 * arithmetic over the knobs: the device arena's soft ceiling — the
 * knob's precedence over the init argument, the unlimited default, the
 * sub-class cap refused from either arm — and the event provision —
 * the knob's override and its refusals, the 1024 floor, the
 * power-of-two ceiling of twice the largest op count. No device and
 * no runtime: the suite runs in every build.
 *
 * @version 2.0.0
 * */

// SPDX-License-Identifier: MIT

#include "../src/sizing.hh"

#include "check.hh"
#include "knobs.hh"

#include <cstdlib>
#include <string>

namespace
{

void check_suggest_limit_bytes()
{
    std::size_t const cls = nnhaul::chunk_class_bytes();

    // No knob, an explicit two-class cap: honored exactly
    // as the SOFT LIMIT (nothing is allocated; growth ends there).
    nnhaul::suggest_device_limit_bytes(0, 2 * cls); // no throw.
    CHECK(nnhaul::suggest_device_limit_bytes(0, 2 * cls) ==
          2 * cls);

    // A non-multiple limit reports the raw value (whole-blocks-only is
    // the pool's own init arithmetic, /chunk_class_bytes() at the caller).
    CHECK(nnhaul::suggest_device_limit_bytes(
              0, 2 * cls + cls / 2) == 2 * cls + cls / 2);

    // The knob wins absolutely over the argument.
    setenv("NNHAUL_LIMIT_CUDA_MEM",
        std::to_string((3 * cls) >> 20).c_str(),
        1);
    CHECK(nnhaul::suggest_device_limit_bytes(0, 8 * cls) ==
          3 * cls);
    unsetenv("NNHAUL_LIMIT_CUDA_MEM");

    // No knob, no argument: UNLIMITED (0) — growth ends at
    // the hard limit only (the old whole-free-VRAM pre-carve path is
    // deleted machinery).
    CHECK(nnhaul::suggest_device_limit_bytes(0, 0) == 0);

    // A sub-class limit backs zero chunks — loud, whichever arm named it.
    bool threw = false;
    try
    {
        (void) nnhaul::suggest_device_limit_bytes(0, cls / 2);
    }
    catch (std::runtime_error const &err)
    {
        threw = true;
        CHECK(std::string(err.what()).find("sub-class limit") !=
              std::string::npos);
    }
    CHECK(threw);

    // An integer-MiB knob can only name a sub-class cap when the class is
    // larger than 1 MiB. At smaller classes the argument arm above already
    // covers the sub-class rule.
    if(cls > (std::size_t{1} << 20))
    {
        setenv("NNHAUL_LIMIT_CUDA_MEM", "1", 1);
        threw = false;
        try
        {
            (void) nnhaul::suggest_device_limit_bytes(0, 8 * cls);
        }
        catch (std::runtime_error const &err)
        {
            threw = true;
            CHECK(std::string(err.what()).find("sub-class limit") !=
                  std::string::npos);
        }
        CHECK(threw);
        unsetenv("NNHAUL_LIMIT_CUDA_MEM");
    }
}

void check_suggest_event_provision()
{
    // The knob belongs to the caller's environment: the case leaves it
    // as it found it.
    char const *old = std::getenv("NNHAUL_EVENT_POOL");
    std::string const saved = old == nullptr ? "" : old;
    bool const had = old != nullptr;
    unsetenv("NNHAUL_EVENT_POOL");

    // No counts, or counts whose doubled largest stays under the
    // floor: the floor (small runs stay off the ceiling).
    CHECK(nnhaul::suggest_event_provision({}) == 1024);
    CHECK(nnhaul::suggest_event_provision({300, 12}) == 1024);

    // The largest count governs: doubled, then the power of two above
    // (an exact power of two is not raised further).
    CHECK(nnhaul::suggest_event_provision({5, 700, 9}) == 2048);
    CHECK(nnhaul::suggest_event_provision({512}) == 1024);
    CHECK(nnhaul::suggest_event_provision({513}) == 2048);
    CHECK(nnhaul::suggest_event_provision({1024}) == 2048);

    // The knob overrides the arithmetic, exactly, whichever side of
    // the arithmetic it is on.
    setenv("NNHAUL_EVENT_POOL", "4096", 1);
    CHECK(nnhaul::suggest_event_provision({}) == 4096);
    CHECK(nnhaul::suggest_event_provision({100000}) == 4096);

    // A count that is not a positive integer is a loud init error:
    // zero, a negative, trailing garbage, empty, out of range.
    for (char const *bad : {"0", "-1", "1024k", "",
             "99999999999999999999"})
    {
        setenv("NNHAUL_EVENT_POOL", bad, 1);
        bool threw = false;
        try
        {
            (void) nnhaul::suggest_event_provision({});
        }
        catch (std::runtime_error const &)
        {
            threw = true;
        }
        CHECK(threw);
    }

    if (had)
    {
        setenv("NNHAUL_EVENT_POOL", saved.c_str(), 1);
    }
}

} // namespace

int main()
{
    // The first cases are the rule with the knobs absent: a developer's
    // shell must not set them for them.
    forget_runtime_knobs();
    check_suggest_limit_bytes();
    check_suggest_event_provision();
    return g_checks_failed == 0 ? 0 : 1;
}
