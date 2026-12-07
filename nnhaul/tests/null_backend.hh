/*! @copyright (c) 2026-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *
 * NNHaul is a task-based dynamic execution engine over N memory nodes:
 * a virtual planner builds one plan per batch from a drained snapshot,
 * and a literal executor issues exactly the planned operations on the
 * lanes of the node inventory.
 *
 * @file tests/null_backend.hh
 * The test module's one symbol for the tests that link it directly:
 * the null kind's object (tests/null_backend.cc).
 *
 * @version 2.0.0
 * */

// SPDX-License-Identifier: MIT

#pragma once

#include <nnhaul/worker.hh>

namespace nnhaul
{

//! The null kind, the same object nnhaul_create_worker() hands out.
WorkerBackend &nnhaul_test_null_worker();

} // namespace nnhaul
