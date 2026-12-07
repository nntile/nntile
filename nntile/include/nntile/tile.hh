/*! @copyright (c) 2022-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *                 2023-2026    Artificial Intelligence Research Institute
 *                              (AIRI), Russia. All rights reserved.
 *
 * NNTile is software framework for fast training of big neural networks on
 * distributed-memory heterogeneous systems with GPU acceleration.
 *
 * @file include/nntile/tile.hh
 * Convenience header for TileGraph. Includes graph definition, operations
 * and the compiler seam a plugin is written against.
 *
 * @version 2.0.0
 * */

#pragma once

#include <nntile/tile/graph.hh>
#include <nntile/runtime.hh>
#include <nntile/tile/compiler.hh>
#include <nntile/tile/graph_ops.hh>
