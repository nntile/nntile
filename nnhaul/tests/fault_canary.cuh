/*! @copyright (c) 2026-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *
 * @file tests/fault_canary.cuh
 * The device-fault canary the plan-level suites share: a kernel that
 * runs on for a wall delay, then faults.
 *
 * @version 2.0.0
 * */

// SPDX-License-Identifier: MIT

#pragma once

// Not self-contained: the including suite brings <cuda_runtime.h> first,
// as both do (the vendor-include allowlist names the files that may).

//! Spins until the GPU's global nanosecond timer has advanced by `ns`
//! since the call. A clock64() spin counts SM cycles, and their rate in
//! wall time is not fixed: the same 600M cycles took 0.47 s nominal on
//! one GPU, and in two runs of this suite the host was still waiting
//! for the kernel after 12 s (the 60 s alarm fired in three). The global
//! timer is the host's wall clock whatever the SM clock does: 300 ms
//! took 325 to 523 ms in 130 runs beside other processes' spinning
//! kernels.
__device__ __forceinline__ void wall_delay_ns(long long ns)
{
    long long now = 0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    long long const until = now + ns;
    do
    {
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    } while (now < until);
}

// The device-fault canary: runs on for 300 ms of wall time, then
// commits an illegal access — every enqueue of the plan (and the close
// join's round one) happens while the kernel still RUNS, healthy; the
// sync then delivers the fault deterministically instead of racing the
// sticky error against the issue loop's enqueue calls.
__global__ void k_fault_delayed(int *p)
{
    wall_delay_ns(300000000LL);
    *p = 1; // p == nullptr: the illegal-address fault
}
