/*! @copyright (c) 2026-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *
 * @file src/worker_api.hh
 * Private glue between the engine and the provider interface of a
 * device kind (<nnhaul/worker.hh>): the registry of the process's
 * kinds, and the checks a worker description goes through before any
 * runtime exists.
 *
 * @version 2.0.0
 * */

// SPDX-License-Identifier: MIT

#pragma once

#include <nnhaul/nnhaul.hh>

#include <cstddef>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace nnhaul
{

class WorkerBackend;

//! How a build gets the CUDA kind, for the messages that name it: the
//! switch of the NNTile tree NNHaul is embedded in, and NNHaul's own
//! when it is built on its own.
constexpr char kCudaBuildSwitch[] =
    "NNTILE_ENABLE_CUDA=ON, or NNHAUL_ENABLE_CUDA=ON for NNHaul built "
    "on its own";

//! The process's device kinds, by name. A kind registered here outlives
//! every runtime; the engine borrows it.
class WorkerRegistry
{
  public:
    //! Adds a borrowed kind. A second kind of the same name is an Error.
    void add(WorkerBackend &kind);
    //! Takes ownership of a kind and adds it.
    void own(std::unique_ptr<WorkerBackend> kind);
    //! The kind of that name, or nullptr.
    WorkerBackend *find(std::string const &name) const;
    //! Every name, sorted.
    std::vector<std::string> names() const;

  private:
    mutable std::mutex mu_;
    std::vector<WorkerBackend *> kinds_;
    std::vector<std::unique_ptr<WorkerBackend>> owned_;
};

//! The registry. Its first use registers the in-tree kinds: the CUDA
//! kind, when the build has it.
WorkerRegistry &worker_registry();

#ifdef NNHAUL_CUDA_BACKEND
//! The CUDA kind's registration (src/cuda_backend_reg.cc).
void register_cuda_worker(WorkerRegistry &registry);
#endif

//! Checks a worker description before any runtime exists, for init()
//! and init_simulated() alike: every spec names a kind that is not the
//! host's ("cpu") and describes at least one device node, no kind is
//! named twice, and the nodes obey the inventory's own id rule
//! (NodeInventory::check_device_count — at least one device node, at
//! most 255 beside the host). Throws Error with `where` ("nnhaul::init"
//! or "nnhaul::init_simulated") naming the caller.
void validate_workers(Workers const &workers, char const *where);

//! NNHAUL_WORKERS: the ":"-separated libraries whose kinds a worker
//! description may name. Every one is loaded (once per process) and its
//! kind registered; a library that fails a check throws.
void load_workers_from_env();

//! For execute mode: validate_workers(), the NNHAUL_WORKERS libraries,
//! then the registered kind of every spec in order. A kind that is not
//! registered, device nodes of two real kinds, and a real kind that is
//! not the kind of device node 0 are loud here, before any runtime
//! exists.
std::vector<WorkerBackend *> resolve_workers(Workers const &workers);

} // namespace nnhaul
