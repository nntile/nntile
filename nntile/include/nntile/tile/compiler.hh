/*! @copyright (c) 2026-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *
 * @file include/nntile/tile/compiler.hh
 * The compiler seam: what turns a phase of a TensorGraph into tiles, and
 * how the engine selects one.
 *
 * @version 2.0.0
 * */

// SPDX-License-Identifier: MIT

#pragma once

// Standard library headers
#include <cstdint>
#include <memory>

// NNTile headers
#include <nntile/tile/append_tensor_graph_phase.hh>
#include <nntile/tile/graph_decl.hh>
#include <nntile/tensor/tensor_graph_tiling.hh>

namespace nntile::compiler
{

//! The version of this interface that a plugin is written against:
//! its ``nntile_compiler_api_version`` returns it.
inline constexpr std::uint32_t kApiVersion = 1;

//! Turns a sealed phase of a TensorGraph into tiles: the tiling of the
//! tensors the phase touches, then the phase's tile nodes and tile ops.
//!
//! Two steps, because the tiling outlives the phase: ``Runtime`` binds and
//! gathers a logical tensor by it, and a tensor's tiling, once chosen, does
//! not change in a later phase. Every tile op a compiler emits executes
//! through ``Runtime`` with tile-level ops that call ``core::*``: that is
//! the only way tasks reach the planner.
//!
//! What a compiler can choose today is bounded by the tree. The one public
//! rule for a layout is the default compiler's, each tensor's layout derived
//! from its axis descriptors (``TensorGraphTiling::ensure_phase_layouts``,
//! and its two ``from_`` builders, which lay out by the same rule): a
//! ``TensorGraphTiling`` has no public way to take a layout of a
//! compiler's own, so a compiler with a tiling of its own needs a layout
//! constructor the tree does not have yet. The one public lowering of a
//! whole phase, which keeps the state and the map in sync, is
//! ``append_tensor_graph_phase``. ``TileGraph::from_tensor_graph`` is no
//! phase and asks no compiler: it lowers a whole graph with the default
//! rule.
//!
//! A compiler throws from either of its steps on a phase it cannot take,
//! whatever it throws. A session reports that as the phase's fault (a
//! ``PhaseSessionError`` of the code ``InvalidPhase``); the recorder's
//! ``compile_graph()`` lets the error through to its caller.
class TensorToTileCompiler
{
  public:
    virtual ~TensorToTileCompiler() = default;

    virtual char const *name() const = 0;

    //! Extend ``tiling`` with layouts for the tensors ``phase`` touches.
    //! A layout already in ``tiling`` stays. Asked too for a tensor the
    //! engine stages alone, a host upload buffer: a phase of no op that
    //! carries that one tensor. The engine stages a tensor in one piece,
    //! so the layout must be one of a single tile: one of several tiles,
    //! or none, is refused, the default's too where an axis of the buffer
    //! is tiled. A host download buffer is laid out as any tensor is, in
    //! the phase that gathers into it.
    virtual void choose_tiling(TensorGraph const &graph,
        TensorGraph::PhaseSnapshot const &phase,
        TensorGraphTiling &tiling) const = 0;

    //! Append the phase's tile nodes and tile ops to ``tile_graph``, set its
    //! tiling scheme to ``tiling``, and keep ``state`` and ``tile_map`` in
    //! sync.
    virtual void compile_phase(TensorGraph const &graph,
        TensorGraph::PhaseSnapshot const &phase,
        std::shared_ptr<TensorGraphTiling const> tiling,
        TileGraph &tile_graph,
        TileGraphIncrementalState &state,
        TensorNodeToTileMap &tile_map) const = 0;
};

//! The selected compiler: the one ``set_compiler`` named, else the plugin
//! ``NNTILE_COMPILER`` names, else the default; an empty ``NNTILE_COMPILER``
//! is no value. The reference is valid for as long as the selection
//! stands: a plugin's object and the default live for the process, an
//! in-process one for as long as its owner keeps it (``set_compiler``).
//! An unreadable or unfit plugin throws, naming ``NNTILE_COMPILER``, its
//! path and the cause. One whose static initializers throw is not refused:
//! the open runs them before the loader asks anything, and catches nothing
//! they throw.
const TensorToTileCompiler &compiler();

//! An in-process compiler for the compilations that follow. The pointer is
//! borrowed and never unloaded; ``nullptr`` returns to ``NNTILE_COMPILER``
//! and the default. Safe to call while another thread compiles, which
//! sets the compiler's lifetime: one that began before the call may still
//! run on another thread, so the object must live as long as the process
//! does, or at least as long as every compilation that may hold it. The
//! environment is another
//! matter: ``compiler()`` reads ``NNTILE_COMPILER`` on every compilation,
//! so a host that changes the variable while another thread compiles has
//! the race POSIX gives ``getenv`` beside ``setenv``.
void set_compiler(TensorToTileCompiler *compiler);

//! The types of a compiler plugin's two entry points, in the order the
//! loader asks for them: the functions the plugin exports as
//! ``nntile_compiler_api_version`` and ``nntile_create_compiler``, which a
//! plugin declares itself.
extern "C"
{
using nntile_compiler_api_version_fn = std::uint32_t (*)();
using nntile_compiler_create_fn = TensorToTileCompiler *(*)();
}

//! Open the plugin at ``path`` and create its compiler. The library must
//! export ``nntile_compiler_api_version``, returning ``kApiVersion``, and
//! ``nntile_create_compiler``, returning a compiler the plugin keeps for
//! the rest of the process. A plugin links the shared ``nntile`` library
//! its host runs, never a copy of its own: the tiles it appends are the
//! host's, by type. A copy of the library exports another token than the
//! host's (``nntile_library_identity``), and a plugin that carries one is
//! refused; a plugin that hides the token is outside that check. Of the
//! plugins that pass, one load and one object per path string: a second
//! call with the same string returns the first one's object. The handle of
//! every library opened stays open for the process, a refused one's too:
//! nothing here closes a library, and nothing of a refusal is kept: the
//! next call goes through the open and the checks again, so a knob that
//! names an unfit plugin is refused anew at every compilation. Never
//! returns nullptr. The plugin is opened, and the two entry points and
//! the token the loader asks of it are called, under the loader's lock:
//! from its static initializers or from one of those functions a call
//! into ``load_compiler`` deadlocks, and so does one into ``compiler()``
//! that comes back to the loader, as it does while ``NNTILE_COMPILER``
//! names a plugin and nothing is set in process.
TensorToTileCompiler *load_compiler(char const *path);

} // namespace nntile::compiler
