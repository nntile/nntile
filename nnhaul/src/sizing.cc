/*! @copyright (c) 2026-present Skolkovo Institute of Science and
 *                              Technology (Skoltech), Russia. All rights reserved.
 *
 * NNHaul is a task-based dynamic execution engine over N memory nodes:
 * a virtual planner builds one plan per batch from a drained snapshot,
 * and a literal executor issues exactly the planned operations on the
 * lanes of the node inventory.
 *
 * @file src/sizing.cc
 * The two sizing rules of init (src/sizing.hh): the device arena's
 * soft ceiling and the event provision. Pure arithmetic over the
 * environment knobs; no device is touched.
 *
 * @version 2.0.0
 * */

// SPDX-License-Identifier: MIT

#include "sizing.hh"

#include "engine.hh" // limit_cuda_mem_bytes()

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>

namespace nnhaul
{

namespace
{

// The smallest power of two >= v (pow2ceil(0) == pow2ceil(1) == 1).
// Exact for v <= 2^63; the provision arithmetic's inputs are plan op
// counts, far below any wrap.
std::size_t pow2ceil(std::size_t v)
{
    if (v <= 1)
    {
        return 1;
    }
    --v;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    v |= v >> 32;
    return v + 1;
}

// NNHAUL_EVENT_POOL as a positive handle count, 0 when unset; the
// knob OVERRIDES the sizing arithmetic. Read per
// call, so scenarios can set and unset it around inits.
std::size_t event_pool_override()
{
    char const *e = std::getenv("NNHAUL_EVENT_POOL");
    if (e == nullptr)
    {
        return 0;
    }
    char *end = nullptr;
    errno = 0;
    long const v = std::strtol(e, &end, 10);
    if (end == e || *end != '\0' || errno == ERANGE || v <= 0)
    {
        throw std::runtime_error(
            "NNHAUL_EVENT_POOL must be a positive event-handle count "
            "");
    }
    if (static_cast<unsigned long long>(v) >
        static_cast<unsigned long long>(
            std::numeric_limits<std::size_t>::max()))
    {
        throw std::runtime_error("NNHAUL_EVENT_POOL is impossibly large");
    }
    return static_cast<std::size_t>(v);
}

} // namespace

std::size_t suggest_device_limit_bytes(int device,
    std::size_t api_cap_bytes)
{
    // The cap precedence as the SOFT CEILING on demand growth — no
    // bytes are allocated here, the arena grows per chunk until this
    // limit or the hard limit:
    //   (1) NNHAUL_LIMIT_CUDA_MEM (wins absolutely, throws on bad
    //       values);
    //   (2) else a positive init argument — honored exactly;
    //   (3) else 0 — unlimited: growth ends at the first failed
    //       allocation only. Nothing is pre-carved at init.
    std::size_t cap = 0;
    std::size_t const env_cap = limit_cuda_mem_bytes(); // throws on bad
    if (env_cap != 0)
    {
        cap = env_cap;
    }
    else if (api_cap_bytes != 0)
    {
        cap = api_cap_bytes;
    }
    if (cap != 0 && cap < chunk_class_bytes())
    {
        // A sub-class cap backs zero chunks — every tile costs a
        // whole chunk_class_bytes() chunk.
        throw std::runtime_error(
            "device arena limit of " + std::to_string(cap) +
            " bytes on device " + std::to_string(device) +
            " is below the one chunk class of " +
            std::to_string(chunk_class_bytes()) +
            " bytes — a sub-class limit is a loud init error "
            "");
    }
    return cap;
}

std::size_t suggest_event_provision(std::vector<std::size_t> const &m_p)
{
    std::size_t const override_count = event_pool_override();
    if (override_count != 0)
    {
        return override_count;
    }
    std::size_t max_m = 0;
    for (std::size_t v : m_p)
    {
        max_m = std::max(max_m, v);
    }
    // Depth-2 pipelining's typical outstanding set is
    // mints(p) + mints(p+1) <= 2 * max_p m_p; pow2ceil of it, floored
    // at 1024.
    std::size_t const twice =
        (max_m > std::numeric_limits<std::size_t>::max() / 2u)
            ? std::numeric_limits<std::size_t>::max()
            : 2u * max_m;
    return std::max<std::size_t>(1024u, pow2ceil(twice));
}

} // namespace nnhaul
