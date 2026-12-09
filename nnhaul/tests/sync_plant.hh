/*! @copyright (c) 2026-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *
 * NNHaul is a task-based dynamic execution engine. This file is the
 * engine's suites' plant of device memory.
 *
 * @file tests/sync_plant.hh
 * The two plants of device memory the engine's suites make, joined.
 *
 * @version 2.0.0
 * */

// SPDX-License-Identifier: MIT

#pragma once

// Not self-contained: the including suite brings <cuda_runtime.h> first,
// as both do (the vendor-include allowlist names the files that may).

#include <cstddef>

// A synchronous cudaMemcpy or cudaMemset can return before the device
// holds the bytes. The runtime says so: the synchronous forms issue
// their work through the default stream; a copy from pageable host
// memory "will return once the pageable buffer has been copied to the
// staging memory for DMA transfer to device memory, but the DMA to
// final destination may not have completed"; and "the cudaMemset
// functions are asynchronous with respect to the host". Work issued
// afterwards on the legacy stream or on a blocking stream waits for it,
// which is all the kernel tests need: they launch there. The engine's
// lanes and channels run on NON-BLOCKING streams, which the legacy
// stream does not order against, so a kernel or a copy issued there
// after a plant can execute first and find the bytes from before it.
// On an idle device the plant won that race in 60 runs of 60. On a
// shared one, another process's kernels between, it lost it in three
// sessions of three: the device->host leg of the conformance suite's
// whole-chunk copy read a 1 MiB chunk as it was before the plant, not
// one byte landed (two red GPU gates in a row on main, each run beside
// the remote-engine gate).
//
// The plants here join the legacy stream: the work has landed when they
// return. The join is the current device's legacy stream, so a plant is
// made under the device that owns the memory: a case that switches
// devices sets it around its plants. tools/check_sync_plants.py keeps
// every synchronous plant of device memory in the tree, and every
// asynchronous one on a default stream (the legacy stream or the
// per-thread one), outside the kernel tests, in this file, each plant
// joined after it in its own function (the wrapper tests carry their
// pair in nntile/tests/nnhaul/harness.hh).
//
// A read-back (a copy whose kind is cudaMemcpyDeviceToHost) is
// synchronous for real and stays
// a direct call. It is not ordered after work on a non-blocking stream
// either: a case reads what a lane or a channel wrote after a barrier of
// that stream.

//! Sets ``nbytes`` of device memory to ``byte``. The error is the plant's
//! or the join's; ``planted``, where given, says which (the plant's own
//! error returns before the join is made).
inline cudaError_t plant_device_bytes(
    void *dev, unsigned char byte, std::size_t nbytes, bool *planted = nullptr)
{
    cudaError_t err = cudaMemset(dev, byte, nbytes);
    if (planted != nullptr)
    {
        *planted = err == cudaSuccess;
    }
    if (err != cudaSuccess)
    {
        return err;
    }
    return cudaStreamSynchronize(0);
}

//! Copies ``nbytes`` from host memory into device memory; as above.
inline cudaError_t plant_device_from_host(
    void *dev, void const *host, std::size_t nbytes, bool *planted = nullptr)
{
    cudaError_t err =
        cudaMemcpy(dev, host, nbytes, cudaMemcpyHostToDevice);
    if (planted != nullptr)
    {
        *planted = err == cudaSuccess;
    }
    if (err != cudaSuccess)
    {
        return err;
    }
    return cudaStreamSynchronize(0);
}
