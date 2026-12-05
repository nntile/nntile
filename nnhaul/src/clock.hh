/*! @copyright (c) 2026-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *
 * @file src/clock.hh
 * @version 2.0.0
 * */

// SPDX-License-Identifier: MIT

#pragma once

#include <chrono>

namespace nnhaul
{

//! Process-wide steady clock in double microseconds. A fixed process
//! origin keeps the magnitude small so the double retains sub-nanosecond
//! resolution (an epoch-sized value would quantise to ~0.25 µs).
inline double steady_microsec()
{
    static const auto origin = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::micro>(
        std::chrono::steady_clock::now() - origin).count();
}

} // namespace nnhaul
