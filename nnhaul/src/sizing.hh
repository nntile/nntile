/*! @copyright (c) 2026-present Skolkovo Institute of Science and
 *                              Technology (Skoltech), Russia. All rights reserved.
 *
 * NNHaul is a task-based dynamic execution engine over N memory nodes:
 * a virtual planner builds one plan per batch from a drained snapshot,
 * and a literal executor issues exactly the planned operations on the
 * lanes of the node inventory.
 *
 * @file src/sizing.hh
 * The two sizing rules of init, pure arithmetic over the environment
 * knobs: the soft ceiling of a device arena, and the event provision.
 * They belong to no device kind — a simulated inventory sizes by them
 * exactly as an executed one does — so they live outside the kinds,
 * and nothing here touches a device or a vendor header.
 *
 * @version 2.0.0
 * */

// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <vector>

namespace nnhaul
{

// The SOFT-CEILING precedence for one device arena's growth, in BYTES
// (chunks of the one class; every tile costs a whole chunk):
//   (1) NNHAUL_LIMIT_CUDA_MEM (MiB) — wins when set, throws on a bad
//       value (limit_cuda_mem_bytes());
//   (2) else a positive init argument — honored exactly;
//   (3) else 0 — unlimited.
// A cap below one chunk class backs zero chunks and is a loud init
// error. `device` only names the node in that error. Pure.
std::size_t suggest_device_limit_bytes(int device,
    std::size_t api_cap_bytes);

// The event provision, as init sizes it: `m_p` holds the op counts the
// outstanding set is bounded by (|COPY| + |TILE_OP| ops, at most one
// mint per op); under depth-2 pipelining the typical outstanding set is
// mints(p) + mints(p+1) <= 2 * max_p m_p, so the provision is
// pow2ceil(2 * max_p m_p) FLOORED at 1024 (the floor keeps small runs
// off the ceiling), NNHAUL_EVENT_POOL overriding (a positive count; a
// bad value is a loud init error). The same rule sizes the host node's
// flag array. The displacement ceiling — outstanding <= C_total *
// (1 + L), reachable only by adversarial queues — is the number a
// deployment must plan for: a deployment whose queues can reach it
// MUST raise NNHAUL_EVENT_POOL to it at init. Pure.
std::size_t suggest_event_provision(std::vector<std::size_t> const &m_p);

} // namespace nnhaul
