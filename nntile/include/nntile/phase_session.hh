/*! @copyright (c) 2022-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *                 2023-2026    Artificial Intelligence Research Institute
 *                              (AIRI), Russia. All rights reserved.
 *
 * NNTile is software framework for fast training of big neural networks on
 * distributed-memory heterogeneous systems with GPU acceleration.
 *
 * @file include/nntile/phase_session.hh
 * One remote session: replay PhaseIR, lower, compile, execute and gather,
 * with the library's own per-session TensorGraph/TileGraph/Runtime.
 *
 * @version 2.0.0
 * */

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

namespace nntile
{

//! Error raised by ``PhaseSession``. ``code`` is one of the wire v2 codes
//! this layer can produce: ``Limit``, ``UnknownOp``, ``InvalidPhase``,
//! ``NoMemory`` or ``Internal``.
struct PhaseSessionError: std::runtime_error
{
    std::string code;

    PhaseSessionError(std::string code_, std::string message):
        std::runtime_error(std::move(message)),
        code(std::move(code_))
    {
    }
};

//! State of one client session (S-1..S-10). It owns a ``TensorGraph``, a
//! ``TileGraph``, a ``Runtime`` and the ``TensorRef`` map that keeps the
//! client's held nodes alive between phases. The daemon owns the engine;
//! nothing here outlives the session.
class PhaseSession
{
  public:
    PhaseSession();

    ~PhaseSession();

    PhaseSession(PhaseSession const &) = delete;
    PhaseSession &operator=(PhaseSession const &) = delete;

    //! Staged host bytes for a node declared by a later ``flush`` (D6).
    //! A second entry for the same id replaces the first.
    void stage_ingress(
        std::int64_t node_id, std::vector<std::uint8_t> bytes);

    //! Replay one ``Flush`` and return the gathered payload. Throws
    //! ``PhaseSessionError``; after any throw the session must be torn
    //! down.
    std::vector<std::uint8_t> flush(
        nlohmann::json const &phase_ir,
        std::vector<std::int64_t> const &gather_ids,
        std::vector<std::int64_t> const &invalidate_ids);

    //! Number of nodes the map holds (the trace's ``resident_nodes``).
    std::size_t resident_nodes() const;

    //! Op count of the last non-empty flush, all gathered bytes, and the
    //! compile / run times in milliseconds (the trace line of 6.2).
    std::size_t last_phase_ops() const;
    std::size_t last_gather_bytes() const;
    double last_compile_ms() const;
    double last_run_ms() const;

    //! Release every ``TensorRef``, drain the engine and drop the graphs.
    //! Idempotent; never throws.
    void teardown() noexcept;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace nntile
