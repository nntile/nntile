/*! @copyright (c) 2026-present Skolkovo Institute of Science and
 *                              Technology (Skoltech), Russia. All rights reserved.
 *
 * NNHaul is a task-based dynamic execution engine. This file declares the
 * process-global cost profile: the ONLY source of durations and channel
 * rates for plan simulation.
 *
 * @file include/nnhaul/profile.hh
 * Executed plans feed per-task and per-channel measurements into the
 * global Profile; the user may read, edit, save and load it. Simulate-only
 * mode and PlanSimulator look up every cost here; a missing entry uses
 * only the explicit constant fallback.
 *
 * @version 2.0.0
 * */

// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <limits>
#include <mutex>
#include <optional>
#include <string>
#include <vector>
#include <unordered_map>

namespace nnhaul
{

/*! One task cost entry: running statistics over measured durations in
 * MICROSECONDS (double). `sum`, `hypot` and `n_evals` are private
 * accumulation state; `mean` and `rmse` are the public values. An empty
 * entry has mean 0 and rmse infinity. */
class TaskCost
{
  public:
    double mean() const { return mean_; }
    double rmse() const { return rmse_; }

  private:
    friend class Profile;
    double sum_ = 0.0;
    double hypot_ = 0.0;
    std::int64_t n_evals_ = 0;
    double mean_ = 0.0;
    double rmse_ = std::numeric_limits<double>::infinity();
};

/*! One channel cost entry: the same statistics over measured rates in
 * BYTES PER MICROSECOND. `mean_rate()` and `rmse_rate()` are public. */
class ChannelCost
{
  public:
    double mean_rate() const { return mean_; }
    double rmse_rate() const { return rmse_; }

  private:
    friend class Profile;
    double sum_ = 0.0;
    double hypot_ = 0.0;
    std::int64_t n_evals_ = 0;
    double mean_ = 0.0;
    double rmse_ = std::numeric_limits<double>::infinity();
};

/*! The process-global profile.
 *
 * Task keys are `base@node=<n>`, where `base` identifies the codelet and
 * its input shape set (`codelet=<name>;shapes=...`) and `n`
 * is the execution node. The wildcard
 * `codelet=<name>@node=<n>` is written by set_duration(); an
 * executor-measured exact key wins over the wildcard. Channel keys are the inventory's lane names
 * (`chan(a,b)`).
 *
 * Collection is enabled unless NNHAUL_PROFILE_PATH is set to exactly "0";
 * when it names a path the profile is loaded at init and saved at shutdown
 * (a simulate-only run saves only if the user changed it).
 */
class Profile
{
  public:
    static Profile &global();

    // ---- reading (the ONLY simulator inputs) ----
    std::optional<TaskCost> task(std::string const &key) const;
    std::optional<ChannelCost> channel(std::string const &lane_name) const;

    // ---- user / measurement updates ----
    //! Durations are microseconds (double); rates are bytes per
    //! microsecond.
    void set_task(std::string const &key, double microsec,
        std::uint64_t samples = 1);
    void set_channel(std::string const &lane_name,
        double bytes_per_microsec, std::uint64_t samples = 1);
    void add_task_sample(std::string const &key, double microsec);
    void add_channel_sample(std::string const &lane_name,
        std::uint64_t bytes, double microsec);
    void clear();

    // ---- persistence (a plain, editable text format) ----
    void save(std::string const &path) const;
    void load(std::string const &path);
    std::string text() const;
    void load_text(std::string const &text);

    std::size_t task_count() const;
    std::size_t channel_count() const;
    //! Monotone revision, bumped by every mutation/load. Simulate-only
    //! shutdown saves NNHAUL_PROFILE_PATH only if this changed after init.
    std::uint64_t generation() const;
    //! True after an explicit user edit/load/clear. The environment
    //! loader never overwrites an explicitly edited profile.
    bool user_edited() const;
    //! Mark the just-finished load as the environment default.
    void mark_env_loaded();
    //! Release explicit ownership at the end of a runtime, so a later
    //! init can load NNHAUL_PROFILE_PATH again (edits before the new init
    //! set the flag anew and still win).
    void release_user_edit();
    //! Enumerate keys (for a compiler mapping its TaskIds to profile
    //! keys; sorted, deterministic).
    std::vector<std::string> task_keys() const;
    std::vector<std::string> channel_keys() const;

  private:
    Profile() = default;
    mutable std::mutex mu_;
    std::unordered_map<std::string, TaskCost> tasks_;
    std::unordered_map<std::string, ChannelCost> channels_;
    std::uint64_t generation_ = 0;
    bool user_edited_ = false;
};

/*! Save/load the global profile on demand. */
void clear_profile();
void save_profile(std::string const &path);
void load_profile(std::string const &path);
//! Profiling is on unless NNHAUL_PROFILE_PATH=0.
bool profile_enabled();
//! $HOME/.nnhaul by default; NNHAUL_PROFILE_PATH=<path> overrides it.
//! Empty when HOME is unset and no explicit path is given.
std::string profile_path();
//! True when NNHAUL_PROFILE_PATH names an explicit file (not 0/1/default).
bool profile_path_is_explicit();
//! Load NNHAUL_PROFILE_PATH once, before the first PlanSimulator use, unless
//! the user already edited/loaded/cleared the Profile.
void load_profile_from_env_once();
//! (Re)load NNHAUL_PROFILE_PATH at an engine init, unless the user edited
//! the Profile; a second runtime re-reads the file.
void reload_profile_from_env();
/*! The editable text form of the global profile. */
std::string profile_text();
/*! Enumerated keys of the global profile. */
std::vector<std::string> profile_task_keys();
std::vector<std::string> profile_channel_keys();
/*! Set one task/channel cost (user edit). */
void set_profile_task(std::string const &key, double microsec);
void set_profile_channel(std::string const &lane_name,
    double bytes_per_microsec);

} // namespace nnhaul
