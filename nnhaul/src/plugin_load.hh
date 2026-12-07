/*! @copyright (c) 2026-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *
 * @file src/plugin_load.hh
 * What every NNHaul plugin library must satisfy before one of its
 * entry points is called: it opens, and it shares this engine's build.
 *
 * @version 2.0.0
 * */

// SPDX-License-Identifier: MIT

#pragma once

namespace nnhaul
{

//! Opens the plugin library `path` named by the knob `knob`
//! ("NNHAUL_PLANNER" or "NNHAUL_WORKERS"), with the checks every
//! plugin gets before an entry point is called: the library must open,
//! and it must not carry its own nnhaul engine (a plugin built against
//! the static archive, or a pre-identity static build). The handle
//! stays open for the process. Throws Error naming the knob, the path
//! and the cause; never returns nullptr.
void *open_plugin(char const *knob, char const *path);

} // namespace nnhaul
