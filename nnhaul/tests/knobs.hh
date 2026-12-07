/*! @copyright (c) 2026-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *
 * NNHaul is a task-based dynamic execution engine over N memory nodes:
 * a virtual planner builds one plan per batch from a drained snapshot,
 * and a literal executor issues exactly the planned operations on the
 * lanes of the node inventory.
 *
 * @file tests/knobs.hh
 * The engine's knobs that a test suite forgets in its main, so that its
 * cases choose their own runtime.
 *
 * @version 2.0.0
 * */

// SPDX-License-Identifier: MIT

#pragma once

#include <cstdlib>
#include <initializer_list>

//! Forgets the engine's knobs that choose a runtime: the devices, the
//! simulation mode and its peers, the kinds' libraries, the pools' bounds
//! and preallocations. For a suite whose cases choose these for
//! themselves or take the defaults: called in main before the first
//! case, so that a developer's shell cannot choose for them; a case may
//! set a knob for itself afterwards. The chunk class, the profile, the
//! trace and the diagnostics stay the environment's.
inline void forget_runtime_knobs()
{
    for (char const *const name :
         {"NNHAUL_DEVICES", "NNHAUL_SIMULATE", "NNHAUL_SIM_PEERS",
          "NNHAUL_WORKERS", "NNHAUL_LIMIT_CUDA_MEM", "NNHAUL_LIMIT_CPU_MEM",
          "NNHAUL_PREALLOC_CPU_MEM", "NNHAUL_PREALLOC_CUDA_MEM"})
    {
        (void) ::unsetenv(name);
    }
}
