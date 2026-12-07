/*! @copyright (c) 2026-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *
 * NNHaul is a task-based dynamic execution engine. This file is the
 * CUDA kind's registration: the registry's first use asks for the kind,
 * and this is the one unit beside the kind that names its factory.
 *
 * @file src/cuda_backend_reg.cc
 * The CUDA kind registers itself when the build has it. The registry
 * (src/worker_api.cc) refers to register_cuda_worker() only under
 * NNHAUL_CUDA_BACKEND, and this unit refers to
 * make_cuda_worker_backend(): a program linking the static archive and
 * calling init() pulls the kind in through exactly this chain.
 *
 * @version 2.0.0
 * */

// SPDX-License-Identifier: MIT

#include "cuda_backend.hh"
#include "worker_api.hh"

namespace nnhaul
{

void register_cuda_worker(WorkerRegistry &registry)
{
    // The kind is stateless: one object serves every runtime of the
    // process, and outlives them all.
    registry.own(make_cuda_worker_backend());
}

} // namespace nnhaul
