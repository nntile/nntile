/*! @copyright (c) 2026-present Skolkovo Institute of Science and
 *                              Technology (Skoltech), Russia. All rights reserved.
 *
 * NNHaul is a task-based dynamic execution engine. This file implements the
 * process-global cost profile: the single source of simulator durations.
 *
 * @file src/profile.cc
 * @version 2.0.0
 * */

// SPDX-License-Identifier: MIT

#include <nnhaul/profile.hh>

#include <nnhaul/nnhaul.hh>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <vector>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <limits>
#include <fstream>
#include <iomanip>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unistd.h>

namespace nnhaul
{

namespace
{
void check_key(std::string const &key)
{
    if (key.empty() || key.find('\t') != std::string::npos ||
        key.find('\n') != std::string::npos)
    {
        throw Error("profile key must be non-empty and tab/newline free");
    }
}

void observe(double &sum, double &hypot, std::int64_t &n,
    double &mean, double &rmse, double value)
{
    sum += value;
    hypot = std::hypot(hypot, value);
    ++n;
    mean = sum / static_cast<double>(n);
    long double const h = static_cast<long double>(hypot);
    long double const m = static_cast<long double>(mean);
    long double const variance =
        h * h / static_cast<long double>(n) - m * m;
    if (!std::isfinite(static_cast<double>(variance)))
    {
        rmse = std::numeric_limits<double>::infinity();
    }
    else
    {
        rmse = std::sqrt(static_cast<double>(
            variance > 0.0L ? variance : 0.0L));
    }
}
} // namespace

Profile &Profile::global()
{
    // Intentionally never destroyed: execution workers and their
    // profiling consumers can publish during static destruction after
    // this singleton's would-be destructor.
    static Profile *p = new Profile;
    return *p;
}

std::optional<TaskCost> Profile::task(std::string const &key) const
{
    std::lock_guard<std::mutex> lock(mu_);
    auto it = tasks_.find(key);
    if (it == tasks_.end() || it->second.n_evals_ == 0)
    {
        return std::nullopt;
    }
    return it->second;
}

std::optional<ChannelCost> Profile::channel(
    std::string const &lane_name) const
{
    std::lock_guard<std::mutex> lock(mu_);
    auto it = channels_.find(lane_name);
    if (it == channels_.end() || it->second.n_evals_ == 0)
    {
        return std::nullopt;
    }
    return it->second;
}

void Profile::set_task(std::string const &key, double microsec,
    std::uint64_t samples)
{
    check_key(key);
    if (!std::isfinite(microsec) || microsec < 0.0)
    {
        throw Error("profile: task duration must be finite and non-negative");
    }
    std::lock_guard<std::mutex> lock(mu_);
    TaskCost c;
    std::uint64_t const n = samples == 0 ? 1 : samples;
    if (n > static_cast<std::uint64_t>(
            std::numeric_limits<std::int64_t>::max()))
    {
        throw Error("profile: task sample count is too large");
    }
    c.sum_ = microsec * static_cast<double>(n);
    c.hypot_ = microsec * std::sqrt(static_cast<double>(n));
    if (!std::isfinite(c.sum_) || !std::isfinite(c.hypot_))
    {
        throw Error("profile: task stat accumulator overflows");
    }
    c.n_evals_ = static_cast<std::int64_t>(n);
    c.mean_ = microsec;
    c.rmse_ = 0.0;
    tasks_[key] = c;
    user_edited_ = true;
    ++generation_;
}

void Profile::set_channel(std::string const &lane_name,
    double bytes_per_microsec, std::uint64_t samples)
{
    check_key(lane_name);
    std::lock_guard<std::mutex> lock(mu_);
    if (!std::isfinite(bytes_per_microsec) || bytes_per_microsec <= 0.0)
    {
        throw Error("profile: channel rate must be finite and positive");
    }
    ChannelCost c;
    std::uint64_t const n = samples == 0 ? 1 : samples;
    if (n > static_cast<std::uint64_t>(
            std::numeric_limits<std::int64_t>::max()))
    {
        throw Error("profile: channel sample count is too large");
    }
    c.sum_ = bytes_per_microsec * static_cast<double>(n);
    c.hypot_ = bytes_per_microsec * std::sqrt(static_cast<double>(n));
    if (!std::isfinite(c.sum_) || !std::isfinite(c.hypot_))
    {
        throw Error("profile: channel stat accumulator overflows");
    }
    c.n_evals_ = static_cast<std::int64_t>(n);
    c.mean_ = bytes_per_microsec;
    c.rmse_ = 0.0;
    channels_[lane_name] = c;
    user_edited_ = true;
    ++generation_;
}

void Profile::add_task_sample(std::string const &key, double microsec)
{
    check_key(key);
    if (!std::isfinite(microsec) || microsec < 0.0)
    {
        throw Error("profile: task duration must be finite and non-negative");
    }
    std::lock_guard<std::mutex> lock(mu_);
    TaskCost &c = tasks_[key];
    observe(c.sum_, c.hypot_, c.n_evals_, c.mean_, c.rmse_, microsec);
    user_edited_ = true;
    ++generation_;
}

void Profile::add_channel_sample(std::string const &lane_name,
    std::uint64_t bytes, double microsec)
{
    check_key(lane_name);
    if (bytes == 0 || !std::isfinite(microsec) || microsec <= 0.0)
    {
        return;
    }
    std::lock_guard<std::mutex> lock(mu_);
    ChannelCost &c = channels_[lane_name];
    observe(c.sum_, c.hypot_, c.n_evals_, c.mean_, c.rmse_,
        static_cast<double>(bytes) / microsec);
    user_edited_ = true;
    ++generation_;
}

void Profile::clear()
{
    std::lock_guard<std::mutex> lock(mu_);
    tasks_.clear();
    channels_.clear();
    user_edited_ = true;
    ++generation_;
}

void Profile::save(std::string const &path) const
{
    // Write beside the target and rename: a crash or short write must
    // not truncate the previous good profile. The temp name is unique
    // per process and call so concurrent writers sharing a home
    // directory cannot clobber each other's in-flight file.
    static std::atomic<unsigned long> serial{0};
    std::string const tmp = path + ".tmp." +
        std::to_string(static_cast<unsigned long>(::getpid())) + "." +
        std::to_string(serial.fetch_add(1));
    {
        std::ofstream out(tmp, std::ios::trunc);
        if (!out)
        {
            throw Error("profile: cannot write '" + tmp + "'");
        }
        out << text();
        out.flush();
        if (!out)
        {
            std::remove(tmp.c_str());
            throw Error("profile: write failed for '" + tmp + "'");
        }
    }
    // Make the write durable before the rename.
    int const fd = ::open(tmp.c_str(), O_RDWR);
    if (fd < 0 || ::fsync(fd) != 0)
    {
        if (fd >= 0)
        {
            (void) ::close(fd);
        }
        std::remove(tmp.c_str());
        throw Error("profile: cannot sync '" + tmp + "'");
    }
    (void) ::close(fd);
    if (std::rename(tmp.c_str(), path.c_str()) != 0)
    {
        std::remove(tmp.c_str());
        throw Error("profile: cannot replace '" + path + "'");
    }
    // Make the rename durable too (a crash after return must not lose
    // the new file). Failure here is a warning, not a data error.
    std::string dir = path;
    std::size_t const slash = dir.rfind('/');
    dir = slash == std::string::npos ? std::string(".")
        : (slash == 0 ? std::string("/") : dir.substr(0, slash));
    int const dfd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY);
    if (dfd >= 0)
    {
        (void) ::fsync(dfd);
        (void) ::close(dfd);
    }
}

std::string Profile::text() const
{
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<std::string> tk;
    tk.reserve(tasks_.size());
    for (auto const &kv : tasks_)
    {
        tk.push_back(kv.first);
    }
    std::vector<std::string> ck;
    ck.reserve(channels_.size());
    for (auto const &kv : channels_)
    {
        ck.push_back(kv.first);
    }
    std::sort(tk.begin(), tk.end());
    std::sort(ck.begin(), ck.end());
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setprecision(17);
    out << "# nnhaul profile 3\n";
    out << "# task\t<key>\t<mean_microsec>\t<rmse_microsec>\t<n>"
        << "\t<sum>\t<hypot>\n";
    for (std::string const &k : tk)
    {
        TaskCost const &c = tasks_.at(k);
        out << "task\t" << k << '\t' << c.mean_ << '\t' << c.rmse_ << '\t'
            << c.n_evals_ << '\t' << c.sum_ << '\t' << c.hypot_ << '\n';
    }
    out << "# channel\t<lane>\t<mean_rate_bpus>\t<rmse_rate_bpus>\t<n>"
        << "\t<sum>\t<hypot>\n";
    for (std::string const &k : ck)
    {
        ChannelCost const &c = channels_.at(k);
        out << "channel\t" << k << '\t' << c.mean_ << '\t' << c.rmse_
            << '\t' << c.n_evals_ << '\t' << c.sum_ << '\t'
            << c.hypot_ << '\n';
    }
    return out.str();
}

void Profile::load(std::string const &path)
{
    std::ifstream in(path);
    if (!in)
    {
        throw Error("profile: cannot read '" + path + "'");
    }
    std::ostringstream buf;
    buf << in.rdbuf();
    if (in.bad())
    {
        throw Error("profile: read failed for '" + path + "'");
    }
    load_text(buf.str());
}

void Profile::load_text(std::string const &text)
{
    std::unordered_map<std::string, TaskCost> tasks;
    std::unordered_map<std::string, ChannelCost> channels;
    std::istringstream in(text);
    std::string line;
    std::size_t lineno = 0;
    bool version_ok = false;
    auto parse_u64 = [&](std::string const &s, char const *what,
                         std::uint64_t &out) {
        if (!s.empty() && (s[0] == '-' || s[0] == '+'))
        {
            throw Error("profile: line " + std::to_string(lineno) +
                        " has a malformed " + what);
        }
        char *end = nullptr;
        errno = 0;
        unsigned long long const v = std::strtoull(s.c_str(), &end, 10);
        if (end == s.c_str() || *end != '\0' || errno == ERANGE)
        {
            throw Error("profile: line " + std::to_string(lineno) +
                        " has a malformed " + what);
        }
        out = static_cast<std::uint64_t>(v);
    };
    auto parse_double = [&](std::string const &s, char const *what,
                            bool positive) {
        double v = 0.0;
        auto const r = std::from_chars(s.data(), s.data() + s.size(), v);
        if (r.ec != std::errc() || r.ptr != s.data() + s.size() ||
            !std::isfinite(v) || (positive ? v <= 0.0 : v < 0.0))
        {
            throw Error("profile: line " + std::to_string(lineno) +
                        " has a malformed " + what);
        }
        return v;
    };
    int version = 0;
    while (std::getline(in, line))
    {
        ++lineno;
        if (lineno == 1 && line.size() >= 3 &&
            static_cast<unsigned char>(line[0]) == 0xEF &&
            static_cast<unsigned char>(line[1]) == 0xBB &&
            static_cast<unsigned char>(line[2]) == 0xBF)
        {
            line.erase(0, 3); // UTF-8 BOM
        }
        if (!line.empty() && line.back() == '\r')
        {
            line.pop_back(); // CRLF, so a Windows edit still loads
        }
        if (line == "# nnhaul profile 1" || line == "# nnhaul profile 2" ||
            line == "# nnhaul profile 3")
        {
            int const v = line.back() - '0';
            if (version != 0 && version != v)
            {
                throw Error("profile: line " + std::to_string(lineno) +
                            " mixes profile versions");
            }
            version = v;
            version_ok = true;
            continue;
        }
        if (line.empty() || line[0] == '#')
        {
            continue;
        }
        if (version == 0)
        {
            throw Error("profile: line " + std::to_string(lineno) +
                        " appears before the version header");
        }
        std::vector<std::string> fields;
        std::size_t at = 0;
        while (true)
        {
            std::size_t const tab = line.find('\t', at);
            fields.push_back(line.substr(at, tab == std::string::npos
                ? std::string::npos : tab - at));
            if (tab == std::string::npos)
            {
                break;
            }
            at = tab + 1;
        }
        // Version 2 rows are the full statistic form. The legacy 4-column
        // task and 4/6-column channel rows belong to version 1 only, so a
        // truncated version-2 row cannot be silently reinterpreted.
        bool const stat_form = version >= 2;
        if (fields.size() < 2 || fields[1].empty() ||
            (stat_form ? fields.size() != 7
                       : (fields.size() != 4 && fields.size() != 6)))
        {
            throw Error("profile: line " + std::to_string(lineno) +
                        (stat_form
                         ? " is not '<kind>\t<key>\t<mean>\t<rmse>\t<n>"
                           "\t<sum>\t<hypot>'"
                         : " is not a legacy 4- or 6-column row"));
        }
        std::uint64_t n = 0;
        double mean = 0.0;
        double rmse = 0.0;
        double sum = 0.0;
        double hypot = 0.0;
        if (stat_form)
        {
            parse_u64(fields[4], "n", n);
            if (n == 0)
            {
                throw Error("profile: line " + std::to_string(lineno) +
                            " has a zero evaluation count");
            }
            if (n > static_cast<std::uint64_t>(
                    std::numeric_limits<std::int64_t>::max()))
            {
                throw Error("profile: line " + std::to_string(lineno) +
                            " has a too-large evaluation count");
            }
            mean = parse_double(fields[2], "mean", false);
            rmse = parse_double(fields[3], "rmse", false);
            if (version < 3)
            {
                // Versions 1-2 stored task durations in nanoseconds and
                // channel rates in bytes per nanosecond; this format
                // stores microseconds and bytes per microsecond.
                if (fields[0] == "channel")
                {
                    mean *= 1000.0;
                    rmse *= 1000.0;
                }
                else
                {
                    mean /= 1000.0;
                    rmse /= 1000.0;
                }
            }
            sum = mean * static_cast<double>(n);
            double const ms = mean * mean + rmse * rmse;
            hypot = std::isfinite(ms)
                ? std::sqrt(ms * static_cast<double>(n))
                : std::numeric_limits<double>::infinity();
            if (!std::isfinite(sum) || !std::isfinite(hypot))
            {
                throw Error("profile: line " + std::to_string(lineno) +
                            " has overflowing statistics");
            }
        }
        else if (fields.size() == 6)
        {
            if (fields[0] != "channel")
            {
                throw Error("profile: line " + std::to_string(lineno) +
                            " has extra fields on a task line");
            }
            parse_u64(fields[3], "samples", n);
            if (n == 0 ||
                n > static_cast<std::uint64_t>(
                    std::numeric_limits<std::int64_t>::max()))
            {
                throw Error("profile: line " + std::to_string(lineno) +
                            " has an invalid sample count");
            }
            mean = parse_double(fields[2], "channel rate", true);
            if (version < 3)
            {
                // Versions 1-2 stored bytes per nanosecond.
                mean *= 1000.0;
            }
            (void)parse_double(fields[4], "total bytes", true);
            (void)parse_double(fields[5], "total microseconds", true);
            rmse = 0.0;
            sum = mean * static_cast<double>(n);
            hypot = mean * std::sqrt(static_cast<double>(n));
        }
        else
        {
            parse_u64(fields[3], "samples", n);
            if (n == 0 ||
                n > static_cast<std::uint64_t>(
                    std::numeric_limits<std::int64_t>::max()))
            {
                throw Error("profile: line " + std::to_string(lineno) +
                            " has an invalid sample count");
            }
            mean = parse_double(fields[2], "value", false);
            if (fields[0] == "channel")
            {
                mean = parse_double(fields[2], "channel rate", true);
            }
            if (version < 3)
            {
                // Version 1 stored task durations in nanoseconds and
                // channel rates in bytes per nanosecond.
                if (fields[0] == "channel")
                {
                    mean *= 1000.0;
                }
                else
                {
                    mean /= 1000.0;
                }
            }
            rmse = 0.0;
            sum = mean * static_cast<double>(n);
            hypot = mean * std::sqrt(static_cast<double>(n));
        }
        if (!stat_form && (!std::isfinite(sum) || !std::isfinite(hypot)))
        {
            throw Error("profile: line " + std::to_string(lineno) +
                        " has overflowing legacy statistics");
        }
        if (fields[0] == "task")
        {
            if (mean < 0.0)
            {
                throw Error("profile: line " + std::to_string(lineno) +
                            " has a negative task duration");
            }
            TaskCost c;
            c.mean_ = mean;
            c.rmse_ = rmse;
            c.n_evals_ = static_cast<std::int64_t>(n);
            c.sum_ = sum;
            c.hypot_ = hypot;
            if (!tasks.emplace(fields[1], c).second)
            {
                throw Error("profile: line " + std::to_string(lineno) +
                            " repeats task key '" + fields[1] + "'");
            }
        }
        else if (fields[0] == "channel")
        {
            if (mean <= 0.0)
            {
                throw Error("profile: line " + std::to_string(lineno) +
                            " has a non-positive channel rate");
            }
            ChannelCost c;
            c.mean_ = mean;
            c.rmse_ = rmse;
            c.n_evals_ = static_cast<std::int64_t>(n);
            c.sum_ = sum;
            c.hypot_ = hypot;
            if (!channels.emplace(fields[1], c).second)
            {
                throw Error("profile: line " + std::to_string(lineno) +
                            " repeats channel key '" + fields[1] + "'");
            }
        }
        else
        {
            throw Error("profile: line " + std::to_string(lineno) +
                        " names unknown kind '" + fields[0] + "'");
        }
    }
    if (!version_ok)
    {
        throw Error("profile: missing '# nnhaul profile 1', "
                    "'# nnhaul profile 2', or '# nnhaul profile 3' header");
    }
    std::lock_guard<std::mutex> lock(mu_);
    tasks_.swap(tasks);
    channels_.swap(channels);
    user_edited_ = true;
    ++generation_;
}

std::uint64_t Profile::generation() const
{
    std::lock_guard<std::mutex> lock(mu_);
    return generation_;
}

bool Profile::user_edited() const
{
    std::lock_guard<std::mutex> lock(mu_);
    return user_edited_;
}

void Profile::mark_env_loaded()
{
    std::lock_guard<std::mutex> lock(mu_);
    user_edited_ = false;
}

void Profile::release_user_edit()
{
    std::lock_guard<std::mutex> lock(mu_);
    user_edited_ = false;
}

std::size_t Profile::task_count() const
{
    std::lock_guard<std::mutex> lock(mu_);
    return tasks_.size();
}

std::vector<std::string> Profile::task_keys() const
{
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<std::string> out;
    out.reserve(tasks_.size());
    for (auto const &kv : tasks_)
    {
        out.push_back(kv.first);
    }
    std::sort(out.begin(), out.end());
    return out;
}

std::vector<std::string> Profile::channel_keys() const
{
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<std::string> out;
    out.reserve(channels_.size());
    for (auto const &kv : channels_)
    {
        out.push_back(kv.first);
    }
    std::sort(out.begin(), out.end());
    return out;
}

std::size_t Profile::channel_count() const
{
    std::lock_guard<std::mutex> lock(mu_);
    return channels_.size();
}

void clear_profile()
{
    Profile::global().clear();
}

void save_profile(std::string const &path)
{
    Profile::global().save(path);
}

void load_profile(std::string const &path)
{
    Profile::global().load(path);
}

namespace
{
bool g_env_once_done = false;
std::mutex g_env_mutex;

char const *profile_env_value()
{
    char const *path = std::getenv("NNHAUL_PROFILE_PATH");
    if (path != nullptr)
    {
        return path;
    }
    return std::getenv("NNHAUL_PROFILE"); // deprecated alias
}

char const *explicit_env_profile_path()
{
    char const *path = profile_env_value();
    if (path == nullptr || *path == '\0' || std::string(path) == "0" ||
        std::string(path) == "1")
    {
        return nullptr;
    }
    return path;
}

// Load (or clear for a missing file) the configured profile. Returns
// false when an explicit user edit owns the Profile.
bool env_profile_apply(std::string const &path, bool warn_missing)
{
    if (Profile::global().user_edited())
    {
        return false; // the explicit profile wins
    }
    std::ifstream probe(path);
    if (!probe.good())
    {
        if (warn_missing)
        {
            std::fprintf(stderr,
                "[nnhaul] profile '%s' does not exist; "
                "starting an empty profile\n", path.c_str());
        }
        Profile::global().clear();
    }
    else
    {
        probe.close();
        // Malformed content is loud, like load_profile().
        Profile::global().load(path);
    }
    Profile::global().mark_env_loaded();
    return true;
}
} // namespace

bool profile_enabled()
{
    char const *path = profile_env_value();
    return path == nullptr || *path == '\0' || std::string(path) != "0";
}

bool profile_path_is_explicit()
{
    return explicit_env_profile_path() != nullptr;
}

std::string profile_path()
{
    if (char const *path = explicit_env_profile_path())
    {
        return path;
    }
    char const *home = std::getenv("HOME");
    if (home == nullptr || *home == '\0')
    {
        return {};
    }
    return std::string(home) + "/.nnhaul";
}

void load_profile_from_env_once()
{
    std::lock_guard<std::mutex> lock(g_env_mutex);
    if (g_env_once_done || !profile_enabled())
    {
        return;
    }
    std::string const path = profile_path();
    if (path.empty())
    {
        return;
    }
    (void) env_profile_apply(path, profile_path_is_explicit());
    g_env_once_done = true;
}

void reload_profile_from_env()
{
    std::lock_guard<std::mutex> lock(g_env_mutex);
    if (!profile_enabled())
    {
        return;
    }
    std::string const path = profile_path();
    if (path.empty())
    {
        return;
    }
    (void) env_profile_apply(path, profile_path_is_explicit());
    // An engine init already consumed the env default; a later
    // PlanSimulator must not load it again (which would bump the
    // generation and make simulate shutdown save an untouched file).
    g_env_once_done = true;
}

std::string profile_text()
{
    load_profile_from_env_once();
    return Profile::global().text();
}

std::vector<std::string> profile_task_keys()
{
    load_profile_from_env_once();
    return Profile::global().task_keys();
}

std::vector<std::string> profile_channel_keys()
{
    load_profile_from_env_once();
    return Profile::global().channel_keys();
}

void set_profile_task(std::string const &key, double microsec)
{
    Profile::global().set_task(key, microsec);
}

void set_profile_channel(std::string const &lane_name,
    double bytes_per_microsec)
{
    Profile::global().set_channel(lane_name, bytes_per_microsec);
}

} // namespace nnhaul
