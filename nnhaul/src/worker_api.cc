/*! @copyright (c) 2026-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *
 * NNHaul is a task-based dynamic execution engine over N memory nodes:
 * a virtual planner builds one plan per batch from a drained snapshot,
 * and a literal executor issues exactly the planned operations on the
 * lanes of the node inventory.
 *
 * @file src/worker_api.cc
 * The engine side of nnhaul/worker.hh: the registry of the process's
 * device kinds, the NNHAUL_WORKERS loader, and the checks a worker
 * description goes through before any runtime exists.
 *
 * @version 2.0.0
 * */

// SPDX-License-Identifier: MIT

#include "worker_api.hh"

#include "inventory.hh"
#include "plugin_load.hh"

#include <nnhaul/worker.hh>

#include <algorithm>
#include <cstdlib>
#include <dlfcn.h>
#include <map>
#include <set>

namespace nnhaul
{

namespace
{

WorkerBackend *find_in(std::vector<WorkerBackend *> const &kinds,
    std::string const &name)
{
    for (WorkerBackend *kind : kinds)
    {
        if (name == kind->name())
        {
            return kind;
        }
    }
    return nullptr;
}

std::string joined(std::vector<std::string> const &names)
{
    std::string out;
    for (std::string const &name : names)
    {
        if (!out.empty())
        {
            out += ", ";
        }
        out += name;
    }
    return out;
}

//! One dlopen and one create per library per process: the kinds
//! NNHAUL_WORKERS loaded. A kind lives as long as the process, as does
//! the library that made it.
std::mutex &load_mutex()
{
    static std::mutex mu;
    return mu;
}

//! The libraries loaded so far, by their dlopen handle: dlopen hands
//! out one handle per library, whatever path names the file (a
//! relative path, an absolute one, a symlink to it), so two spellings
//! of one file are one entry, and two files are two.
std::map<void *, WorkerBackend *> &loaded_workers()
{
    static std::map<void *, WorkerBackend *> loaded;
    return loaded;
}

//! One library's kind, before it is registered. The checks are the
//! planner loader's: the library shares this engine's build (the entry
//! points are looked up only afterwards), and it reports the worker
//! API version this library expects.
WorkerBackend *load_worker_once(char const *path, void *handle)
{
    auto version_fn = reinterpret_cast<std::uint32_t (*)()>(
        ::dlsym(handle, "nnhaul_worker_api_version"));
    auto create_fn = reinterpret_cast<WorkerBackend *(*)()>(
        ::dlsym(handle, "nnhaul_create_worker"));
    if(version_fn == nullptr || create_fn == nullptr)
    {
        throw Error(std::string("NNHAUL_WORKERS: '") + path +
            "' does not export nnhaul_worker_api_version and "
            "nnhaul_create_worker");
    }
    std::uint32_t version = 0;
    try
    {
        version = version_fn();
    }
    catch(...)
    {
        throw Error(std::string("NNHAUL_WORKERS: '") + path +
            "' threw from nnhaul_worker_api_version");
    }
    if(version != kWorkerApiVersion)
    {
        throw Error(std::string("NNHAUL_WORKERS: '") + path +
            "' implements worker API version " + std::to_string(version) +
            ", this library expects " + std::to_string(kWorkerApiVersion));
    }
    WorkerBackend *kind = nullptr;
    try
    {
        kind = create_fn();
    }
    catch(std::exception const &e)
    {
        throw Error(std::string("NNHAUL_WORKERS: '") + path +
            "' threw from nnhaul_create_worker: " + e.what());
    }
    catch(...)
    {
        throw Error(std::string("NNHAUL_WORKERS: '") + path +
            "' threw a non-standard exception from nnhaul_create_worker");
    }
    if(kind == nullptr)
    {
        throw Error(std::string("NNHAUL_WORKERS: '") + path +
            "' returned no worker");
    }
    char const *name = nullptr;
    try
    {
        name = kind->name();
    }
    catch(std::exception const &e)
    {
        // The kind is this library's to release from here on: a plugin's
        // throw must not leak it.
        delete kind;
        throw Error(std::string("NNHAUL_WORKERS: '") + path +
            "' threw from its kind's name(): " + e.what());
    }
    catch(...)
    {
        delete kind;
        throw Error(std::string("NNHAUL_WORKERS: '") + path +
            "' threw a non-standard exception from its kind's name()");
    }
    if(name == nullptr || *name == '\0')
    {
        delete kind;
        throw Error(std::string("NNHAUL_WORKERS: '") + path +
            "' returned a worker with no name");
    }
    return kind;
}

} // namespace

// ---- the registry ----

void WorkerRegistry::add(WorkerBackend &kind)
{
    std::lock_guard<std::mutex> const lock(mu_);
    std::string const name(kind.name());
    if (find_in(kinds_, name) != nullptr)
    {
        throw Error("nnhaul::register_worker: a kind '" + name +
                    "' is already registered");
    }
    kinds_.push_back(&kind);
}

void WorkerRegistry::own(std::unique_ptr<WorkerBackend> kind)
{
    WorkerBackend &borrowed = *kind;
    add(borrowed);
    std::lock_guard<std::mutex> const lock(mu_);
    owned_.push_back(std::move(kind));
}

WorkerBackend *WorkerRegistry::find(std::string const &name) const
{
    std::lock_guard<std::mutex> const lock(mu_);
    return find_in(kinds_, name);
}

std::vector<std::string> WorkerRegistry::names() const
{
    std::lock_guard<std::mutex> const lock(mu_);
    std::vector<std::string> out;
    out.reserve(kinds_.size());
    for (WorkerBackend *kind : kinds_)
    {
        out.push_back(kind->name());
    }
    std::sort(out.begin(), out.end());
    return out;
}

WorkerRegistry &worker_registry()
{
    static WorkerRegistry *const registry = [] {
        std::unique_ptr<WorkerRegistry> fresh(new WorkerRegistry());
#ifdef NNHAUL_CUDA_BACKEND
        register_cuda_worker(*fresh);
#endif
        return fresh.release();
    }();
    return *registry;
}

// ---- what a worker description must satisfy ----

void validate_workers(Workers const &workers, char const *where)
{
    std::string const prefix = std::string(where) + ": ";
    std::size_t total = 0;
    std::set<std::string> named;
    for (WorkerSpec const &spec : workers.devices)
    {
        if (spec.kind.empty())
        {
            throw Error(prefix + "a WorkerSpec names no kind");
        }
        if (spec.count < 1)
        {
            throw Error(prefix + "WorkerSpec \"" + spec.kind +
                        "\" has count " + std::to_string(spec.count) +
                        " — a spec describes at least one device node");
        }
        // The host node exists exactly once and is no spec's: the CPU
        // worker, when it comes, is its own step.
        if (spec.kind == kind_cpu)
        {
            throw Error(prefix + "WorkerSpec \"cpu\" names the host " +
                        "node's kind — a spec describes device nodes, and " +
                        "the host node exists exactly once");
        }
        // A kind's nodes are its one spec's count. Two specs of a kind
        // would each ask the kind for its first devices: the same
        // device twice under two NodeIds.
        if (!named.insert(spec.kind).second)
        {
            throw Error(prefix + "the kind \"" + spec.kind +
                        "\" is named by two WorkerSpecs — one spec per " +
                        "kind; its nodes are the spec's count");
        }
        total += static_cast<std::size_t>(spec.count);
    }
    // The inventory's own id rule — at least one device node, at most
    // 255 — asked here, so that a broken description is refused before
    // any runtime exists.
    NodeInventory::check_device_count(total, where);
}

std::vector<WorkerBackend *> resolve_workers(Workers const &workers)
{
    char const *const where = "nnhaul::init";
    validate_workers(workers, where);
    // The libraries NNHAUL_WORKERS names, before their kinds are
    // looked up; an empty list loads nothing.
    load_workers_from_env();
    WorkerRegistry const &registry = worker_registry();
    std::vector<std::string> const names = registry.names();
    std::vector<WorkerBackend *> kinds;
    kinds.reserve(workers.devices.size());
    std::set<std::string> distinct;
    WorkerBackend *real = nullptr; // the one real kind, once met
    for (WorkerSpec const &spec : workers.devices)
    {
        WorkerBackend *const kind = registry.find(spec.kind);
        if (kind == nullptr)
        {
            if (names.empty())
            {
                throw Error(std::string(where) +
                            ": no device kind is registered; build with "
                            "the CUDA device kind (" + kCudaBuildSwitch +
                            ") or use a simulated inventory");
            }
            throw Error(std::string(where) + ": no worker kind '" +
                        spec.kind + "' is registered (registered kinds: " +
                        joined(names) +
                        "); build with the CUDA kind (" + kCudaBuildSwitch +
                        "), load one through NNHAUL_WORKERS, or use a "
                        "simulated inventory");
        }
        distinct.insert(spec.kind);
        // At most one real device kind per runtime; a kind flagged
        // test_only may join the real one. Lifted when several real
        // kinds share a runtime.
        if (!kind->test_only())
        {
            if (real != nullptr && real != kind)
            {
                throw Error(std::string(where) +
                            ": device nodes of two real kinds ('" +
                            real->name() + "' and '" + kind->name() +
                            "') — at most one real device kind per "
                            "runtime; a kind flagged test_only may join "
                            "it, until several real kinds share a runtime");
            }
            real = kind;
        }
        kinds.push_back(kind);
    }
    // The host-mint twins are recorded by the kind of device node 0, and
    // a lane waits them natively only within its own kind: the real
    // kind must be that kind, so device node 0 must be its. (A runtime
    // of test-only kinds only has no real kind to place.) Lifted with
    // the one-real-kind rule above.
    if (real != nullptr && (kinds.empty() || kinds.front() != real))
    {
        throw Error(std::string(where) +
                    ": device node 0 is of kind '" + kinds.front()->name() +
                    "', but the runtime's real kind is '" + real->name() +
                    "' — the host-mint twins are recorded by the kind of "
                    "device node 0, and a lane waits them natively only "
                    "within its own kind; name the real kind's spec first");
    }
    // NNHAUL_DEVICES lists the devices of ONE kind: an inventory of
    // several has no single list to apply it to.
    if (distinct.size() > 1 && std::getenv("NNHAUL_DEVICES") != nullptr)
    {
        throw Error(std::string(where) +
                    ": NNHAUL_DEVICES selects the devices of one kind, "
                    "and this inventory names several (" +
                    joined(std::vector<std::string>(distinct.begin(),
                        distinct.end())) +
                    ") — unset it");
    }
    return kinds;
}

// ---- the public surface of nnhaul/worker.hh ----

void register_worker(WorkerBackend &kind)
{
    worker_registry().add(kind);
}

WorkerBackend &load_worker(const char *path)
{
    if(path == nullptr || *path == '\0')
    {
        throw Error("NNHAUL_WORKERS: an empty library path");
    }
    std::lock_guard<std::mutex> const lock(load_mutex());
    // dlopen hands back the handle of a library it loaded before, for
    // any path that names the same file: that handle is the key. The
    // library's checks run first, as for a first load.
    void *const handle = open_plugin("NNHAUL_WORKERS", path);
    auto &loaded = loaded_workers();
    auto const it = loaded.find(handle);
    if(it != loaded.end())
    {
        return *it->second;
    }
    WorkerBackend *const kind = load_worker_once(path, handle);
    try
    {
        worker_registry().add(*kind);
    }
    catch(Error const &err)
    {
        // The registry's refusal names the kind, not the library that
        // brought it; the knob's errors name both. (An Error a kind's
        // name() throws there is echoed the same way: the library and
        // the cause.)
        delete kind; // never registered, never handed out
        throw Error(std::string("NNHAUL_WORKERS: '") + path + "': " +
            err.what());
    }
    catch(std::exception const &e)
    {
        // The registry asks the kind's name() again there, and the names
        // of the kinds already in it: whatever threw is refused in the
        // loader's words, which say where, not whose.
        delete kind;
        throw Error(std::string("NNHAUL_WORKERS: '") + path +
            "' threw at the registry (which asks the kind's name() again): " +
            e.what());
    }
    catch(...)
    {
        delete kind;
        throw Error(std::string("NNHAUL_WORKERS: '") + path +
            "' threw a non-standard exception at the registry");
    }
    loaded.emplace(handle, kind);
    return *kind;
}

void load_workers_from_env()
{
    char const *const list = std::getenv("NNHAUL_WORKERS");
    if(list == nullptr || *list == '\0')
    {
        return;
    }
    std::string const paths(list);
    std::size_t pos = 0;
    for(;;)
    {
        std::size_t const colon = paths.find(':', pos);
        std::string const item = paths.substr(
            pos, colon == std::string::npos ? std::string::npos : colon - pos);
        if(!item.empty())
        {
            (void) load_worker(item.c_str());
        }
        if(colon == std::string::npos)
        {
            break;
        }
        pos = colon + 1;
    }
}

} // namespace nnhaul
