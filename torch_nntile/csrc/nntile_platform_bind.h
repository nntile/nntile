/*! @copyright (c) 2026-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *
 * @file torch_nntile/csrc/nntile_platform_bind.h
 * Pybind wrappers for platform Ingress / Flush host-copy hooks.
 * @version 2.0.0
 */

#pragma once

#include "nntile_graph_recorder.h"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <pthread.h>

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace py = pybind11;

namespace torch_nntile
{

namespace platform_bind_detail
{

//! at-fork child handler (8.5). Runs in the forked child between ``fork()``
//! and the caller's return, so it must not touch Python or any mutex: both
//! may be mid-update on a thread that does not exist in the child. It only
//! arms the recorder's fork guard (an atomic) when a session is still
//! installed (``platform_session_active``, also atomic), so a process that
//! connected and then disconnected can fork and keep using a local engine in
//! the child. Dropping the captured Python hooks and restoring the staging
//! alive switch happens later, in ``remote._fork_child``, under the GIL via
//! ``_C.drop_platform_hooks_at_fork_child()``.
inline void fork_child_handler()
{
    if (platform_session_active())
    {
        set_recorder_forked_child(true);
    }
}

//! Register the child handler once for the whole process. The hooks are
//! armed here, where the session owner installs them.
inline void arm_fork_guard_once()
{
    static std::once_flag once;
    std::call_once(
        once,
        []()
        {
            pthread_atfork(nullptr, nullptr, &fork_child_handler);
        });
}

inline std::string dtype_name(nntile::DataType dtype)
{
    switch(dtype)
    {
    case nntile::DataType::FP32:
        return "float32";
    case nntile::DataType::FP64:
        return "float64";
    case nntile::DataType::FP16:
        return "float16";
    case nntile::DataType::BF16:
        return "bfloat16";
    case nntile::DataType::INT64:
        return "int64";
    case nntile::DataType::BOOL:
        return "bool";
    default:
        return "unknown";
    }
}

inline void require_gil(char const *what)
{
    if (!PyGILState_Check())
    {
        throw std::runtime_error(
            std::string("torch_nntile: ") + what +
            " requires the GIL to be held");
    }
}

} // namespace platform_bind_detail

//! Python-facing ``set_platform_hooks``. The recorder library is built
//! without Python headers, so this wrapper owns the ``py::object`` callables
//! and adapts them to the Python-free ``std::function`` hooks.
//!
//! GIL: the caller must hold it (this is a pybind entry point); the
//! invocation lambdas also acquire it defensively before touching Python.
//! No py::object is destroyed while ``g_recorder_mutex`` is held: the
//! recorder swaps the old hooks out and they die after it unlocks.
inline void set_platform_hooks_py(
    py::object ingress,
    py::object flush,
    std::string ingress_mode = "logical")
{
    platform_bind_detail::require_gil("set_platform_hooks");
    if (ingress_mode != "logical" && ingress_mode != "staging")
    {
        throw py::value_error(
            "torch_nntile: ingress_mode must be 'logical' or 'staging', "
            "got '" + ingress_mode + "'");
    }
    bool const staging = ingress_mode == "staging";
    platform_bind_detail::arm_fork_guard_once();

    PlatformIngressHook ingress_hook =
        [callable = std::move(ingress)](
            std::int64_t staging_id,
            void const *data,
            std::size_t size,
            std::vector<nntile::Index> const &shape,
            nntile::DataType dtype)
        {
            py::gil_scoped_acquire gil;
            platform_bind_detail::require_gil("platform ingress hook");
            // Copy the host buffer into an owned ``bytes`` object. A
            // zero-copy memoryview would dangle: if the ingress hook raises
            // (the client Limit, or a daemon Error), the traceback keeps the
            // payload alive, and it could then outlive the CPU tensor that
            // owns ``data`` (use-after-free when the traceback is walked).
            // An owned copy keeps any retained traceback safe. The adapter
            // copies before the client checks the cap in _send_frame, so an
            // over-cap tensor briefly holds a second full-size copy; the
            // tests pin the cap rule with allocation-free fake payloads
            // rather than a multi-GB tensor.
            // An empty ingress returns empty bytes.
            py::object payload = py::bytes(
                static_cast<char const *>(data),
                static_cast<py::ssize_t>(size));
            py::list shape_list;
            for(nntile::Index dim: shape)
            {
                shape_list.append(py::int_(dim));
            }
            callable(py::int_(staging_id), payload, shape_list,
                platform_bind_detail::dtype_name(dtype));
        };

    PlatformFlushHook flush_hook =
        [callable = std::move(flush), staging](
            std::string const &phase_json,
            std::vector<std::int64_t> const &gather_ids,
            bool wait_only,
            std::vector<std::int64_t> const &invalidate_ids) -> std::string
        {
            py::gil_scoped_acquire gil;
            platform_bind_detail::require_gil("platform flush hook");
            py::object result = staging
                ? callable(
                      py::cast(phase_json),
                      py::cast(gather_ids),
                      py::bool_(wait_only),
                      py::cast(invalidate_ids))
                : callable(
                      py::cast(phase_json),
                      py::cast(gather_ids),
                      py::bool_(wait_only));
            if (wait_only || result.is_none())
            {
                return {};
            }
            return std::string(py::bytes(result));
        };

    // The recorder's Python-free entry point (this wrapper has a distinct
    // name; the Python-visible name is bound below).
    set_platform_hooks(
        std::move(ingress_hook),
        std::move(flush_hook),
        ingress_mode);
}

//! Python-facing ``clear_platform_hooks``. It destroys the captured Python
//! callables (inside the recorder, after that side unlocks), so it must run
//! with the GIL, and it is the only place a captured py::object dies - no
//! static Python object destructor can run after interpreter finalization.
inline void clear_platform_hooks_py()
{
    platform_bind_detail::require_gil("clear_platform_hooks");
    clear_platform_hooks();
}

//! Python-facing at-fork child drop. The C ``pthread_atfork`` handler must
//! not touch Python or a mutex, so ``remote._fork_child`` calls this after
//! ``fork()`` returns, with the GIL held (the forking thread holds it). It
//! takes no recorder mutex, and it destroys the captured callables now so a
//! normally exiting child never does so after ``Py_Finalize``.
inline void drop_platform_hooks_at_fork_child_py()
{
    platform_bind_detail::require_gil(
        "drop_platform_hooks_at_fork_child");
    drop_platform_hooks_at_fork_child();
}

inline void bind_platform_hooks(py::module_ &m)
{
    m.def(
        "set_platform_hooks",
        &set_platform_hooks_py,
        "Install Ingress / Flush hooks (no local NNHaul compile)",
        py::arg("ingress"),
        py::arg("flush"),
        py::arg("ingress_mode") = "logical");
    m.def(
        "clear_platform_hooks",
        &clear_platform_hooks_py,
        "Drop platform Ingress / Flush hooks");
    m.def(
        "drop_platform_hooks_at_fork_child",
        &drop_platform_hooks_at_fork_child_py,
        "Forked child: drop the inherited platform hooks and restore the "
        "staging alive switch (call with the GIL held, after fork)");
    m.def(
        "platform_session_active",
        &platform_session_active,
        "Whether .to() flushes to a platform client");
    m.def(
        "set_platform_session_ended",
        &set_platform_session_ended,
        "Mark the installed platform session as ended",
        py::arg("ended"));
    m.def(
        "set_recorder_forked_child",
        &set_recorder_forked_child,
        "Mark this process as a forked child of a session owner",
        py::arg("forked"));
}

} // namespace torch_nntile
