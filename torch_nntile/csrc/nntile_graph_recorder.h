/*! @copyright (c) 2026-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *
 * @file torch_nntile/csrc/nntile_graph_recorder.h
 * @version 2.0.0
 */

#pragma once

#include "nntile_tensor_gc.h"

#include <nntile/base_types.hh>
#include <nntile/dtype.hh>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

namespace at
{
class Tensor;
}

namespace torch_nntile
{

bool has_pending_graph();

void require_no_pending_graph(const char *op_name);

void execute_pending_graph();

//! Lower and compile the pending TensorGraph (synchronous CPU work).
void compile_graph();

//! Submit the compiled graph to NNHaul (asynchronous; does not wait).
void run_graph();

//! Block until submitted run() tasks finish; then reclaim / release pin holds
//! and compact the incremental session (tile reset + drop sealed ops).
//! Prefer ``torch_nntile.wait()`` / ``wait_for_all()`` which call this.
void wait_graph_session();

/*! Join the OLDER of two in-flight NNHaul batches (the predecessor),
 * leaving the just-issued one running. Returns the joined batch seq, or
 * 0 when there is no predecessor. */
std::uint64_t join_predecessor();

void reset_graph_session();

void shutdown_recorder();

bool has_graph_session();

void set_axis_group_name(
    const at::Tensor &tensor,
    const std::unordered_map<int, std::string> &names);

bool is_tensor_graph_output(const at::Tensor &tensor);

void stage_tensor_for_axis_group_compile(const at::Tensor &tensor);

void set_axis_group_tiling(
    const std::string &name,
    const std::vector<std::int64_t> &tile_sizes);

std::string format_axis_groups();

void print_axis_groups();

std::vector<std::string> pending_op_names();

//! Named TensorGraph data totals (nbytes) for the pending session.
std::string format_pending_data_sizes();

void print_info();

//! Cumulative nntile record seconds (``record(nntile)``). Snapshot
//! around a Python record window; remaining record wall is PyTorch
//! overhead (``record(torch)``).
double record_nntile_seconds();

//! ``TORCH_NNTILE_SKIP_KERNELS=1``: still run PrivateUse1 intercept
//! (output shapes, TensorRefs, pack layout). Do not insert TensorGraph
//! compute ops. Last-drop ``UNREGISTER`` is still recorded and compiled
//! to NNHaul unregister tasks. Payload copies / compute kernels do not
//! run. Results are not numerically meaningful.
bool skip_nntile_kernels();

//! Platform kernel: Ingress / Flush instead of local NNHaul.
//! When hooks are set, ``.to("nntile")`` sends host bytes and
//! ``.to("cpu")`` encodes the pending TensorGraph as PhaseIR.
//!
//! The hooks are type-erased ``std::function`` objects: this header and
//! the recorder library are built without Python headers and must not
//! contain Python object handles. The pybind wrapper in
//! ``nntile_platform_bind.h`` owns the Python callables, adapts them and
//! acquires the GIL; the recorder only invokes these Python-free hooks.
using PlatformIngressHook = std::function<void(
    std::int64_t staging_id,
    void const *data,
    std::size_t size,
    std::vector<nntile::Index> const &shape,
    nntile::DataType dtype)>;

using PlatformFlushHook = std::function<std::string(
    std::string const &phase_json,
    std::vector<std::int64_t> const &gather_ids,
    bool wait_only,
    std::vector<std::int64_t> const &invalidate_ids)>;

//! Install the hooks. ``ingress_mode`` is ``"logical"`` or ``"staging"``;
//! the pybind wrapper validates it before calling this.
void set_platform_hooks(
    PlatformIngressHook ingress,
    PlatformFlushHook flush,
    std::string ingress_mode);

//! Must be called with the GIL held: it destroys the ``std::function``
//! objects, and the binding's captured Python callables with them. It is
//! the only place a captured Python object is destroyed, so no static
//! Python object destructor can run after interpreter finalization.
void clear_platform_hooks();

bool platform_session_active();

//! Mark the installed platform session as ended (C-3). A flush that failed
//! because the session died then leaves the recorder unpoisoned, so the next
//! platform call reaches the hook and reports DriverUnavailable. Cleared by
//! ``set_platform_hooks``/``clear_platform_hooks``.
void set_platform_session_ended(bool ended);

//! Process-global fork guard (8.5): the client's at-fork handler sets this
//! in a forked child so every recorder lock site raises instead of waiting
//! on a mutex a thread of the parent held.
void set_recorder_forked_child(bool forked);

//! Drop the platform hooks in a forked child (8.5). The child has no other
//! threads, so this takes no recorder mutex; the binding calls it with the
//! GIL held, so the captured ``py::object`` callables are destroyed before
//! interpreter finalisation. Also clears the platform session state.
void drop_platform_hooks_at_fork_child();

void copy_nntile_tensor_to_cpu(const at::Tensor &src, at::Tensor &dst);

//! Gather a (possibly strided / offset) nntile view to a contiguous CPU
//! tensor of the view's logical shape. Handles partial covers of a larger
//! TensorNode (select / narrow / chunk views).
at::Tensor gather_nntile_view_to_cpu(const at::Tensor &src);

//! Gather the full ``TensorNode`` backing ``src`` (any view) to a
//! contiguous CPU tensor whose shape matches the logical storage.
at::Tensor gather_full_logical_to_cpu(const at::Tensor &src);

//! Overwrite an already-bound nntile logical with a contiguous CPU buffer
//! matching the logical shape / numel. Used for copy-into-view RMW.
void overwrite_bound_nntile_logical_from_cpu(
    const at::Tensor &cpu_src,
    const at::Tensor &nntile_bound);

} // namespace torch_nntile
