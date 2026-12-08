#!/bin/sh
# SPDX-License-Identifier: MIT
# @copyright (c) 2022-present Skolkovo Institute of Science and Technology
#                              (Skoltech), Russia. All rights reserved.
# @file tools/test_cmake_options.sh
# Run the scenarios of the build options (cmake/NNTileOptions.cmake): the
# switches and the parameters. cmake/tests/options under facts of its own
# (the CUDA toolkit among them, a tree of each scenario's), cmake/tests/
# pip-cuda, then the real tree for what only the real tree shows (the
# switches of the embedded nnhaul, nnhaul configured on its own and as a
# subproject of another project). One line per scenario; a failing scenario
# prints the configure's output.
#
# Usage: tools/test_cmake_options.sh [work-dir]
# A work-dir given must not exist. NNTILE_OPTIONS_TEST_CMAKE_ARGS holds
# extra -D arguments for the configures of the real tree (offline, point
# FETCHCONTENT_SOURCE_DIR_NLOHMANN_JSON and FETCHCONTENT_SOURCE_DIR_CATCH2
# at the sources; without them the tree fetches both, and Catch2 once
# more at the tag a scenario gives), and
# NNTILE_OPTIONS_TEST_CUDA_CMAKE_ARGS the same for the four that enable
# the CUDA language with the machine's compiler (on a machine whose
# toolkit has no cuBLAS, the NVIDIA_* paths of the pip nvidia-*
# packages). The scenarios of the pip option give the environment they
# need. Run the suite in one that sets no NVIDIA_* path and no
# NNTILE_CUDA_FROM_PIP, and that has no LibTorch where CMake finds one
# by default.
# @version 2.0.0
set -eu

root=$(cd "$(dirname "$0")/.." && pwd)
facts="${root}/cmake/tests/options"
pip="${root}/cmake/tests/pip-cuda"
extra=${NNTILE_OPTIONS_TEST_CMAKE_ARGS:-}
cuda_extra=${NNTILE_OPTIONS_TEST_CUDA_CMAKE_ARGS:-}
created=
if [ "$#" -ge 1 ]; then
    work=$1
    mkdir "${work}"
else
    work=$(mktemp -d "${TMPDIR:-/tmp}/nntile-options-test.XXXXXX")
    created=yes
fi
cleanup() {
    if [ -n "${created}" ]; then
        rm -rf "${work}"
    fi
}
trap cleanup EXIT
trap 'exit 1' HUP INT TERM

source=${facts}
failed=0
count=0
# CHECK_ENV: words put before cmake for one scenario (env VAR=value ...).
CHECK_ENV=

# check <status-wanted> <name> <text>... -- [cmake args...]
#   Configures ${source} with the arguments after --; a configure that
#   succeeds is run once more without them. The exit status must be
#   <status-wanted> and the output of each run must hold every <text>.
check() {
    want=$1
    name=$2
    shift 2
    texts=
    while [ "${1:-}" != "--" ]; do
        texts="${texts}${1}
"
        shift
    done
    shift
    dir="${work}/${name}"
    log="${work}/${name}.log"
    status=0
    # The projects under cmake/tests name their scenario; the real tree
    # has no such entry.
    if [ "${source}" = "${facts}" ] || [ "${source}" = "${pip}" ]; then
        set -- -DSCENARIO="${name}" "$@"
    fi
    ${CHECK_ENV} cmake -S "${source}" -B "${dir}" "$@" \
        > "${log}" 2>&1 || status=$?
    # The output as one line per paragraph: CMake wraps its messages.
    joined="${log}.joined"
    tr '\n' ' ' < "${log}" | tr -s ' ' > "${joined}"
    second="${log}.second"
    cp "${joined}" "${second}"
    if [ "${status}" -eq 0 ]; then
        # A configure succeeds twice or not at all: the second run has no
        # arguments, as a re-run by the build has none, and prints the
        # same lines.
        mark=$(wc -l < "${log}")
        ${CHECK_ENV} cmake -S "${source}" -B "${dir}" >> "${log}" 2>&1 \
            || status=$?
        tail -n +"$((mark + 1))" "${log}" | tr '\n' ' ' | tr -s ' ' \
            > "${second}"
    fi
    count=$((count + 1))
    if [ "${status}" -ne "${want}" ]; then
        echo "FAILED: ${name}: the configure exited ${status}, expected ${want}" >&2
        cat "${log}" >&2
        failed=$((failed + 1))
        return 0
    fi
    missing=
    while [ -n "${texts}" ]; do
        text=${texts%%
*}
        texts=${texts#*
}
        if ! grep -F -- "${text}" "${joined}" > /dev/null \
                || ! grep -F -- "${text}" "${second}" > /dev/null; then
            missing="${missing} '${text}'"
        fi
    done
    if [ -n "${missing}" ]; then
        echo "FAILED: ${name}: the output does not hold:${missing}" >&2
        cat "${log}" >&2
        failed=$((failed + 1))
        return 0
    fi
    echo "ok: ${name}"
}

ok() {
    check 0 "$@"
}

fail() {
    check 1 "$@"
}

# recheck <name> <text>... -- [cmake args...]: configures ${source} once
#   more in the directory of the configure <name>, with the arguments; the
#   exit status must be 0 and the output of that run must hold every <text>.
recheck() {
    _recheck 0 "$@"
}

# refail <name> <text>... -- [cmake args...]: as recheck, and the exit
#   status must be 1.
refail() {
    _recheck 1 "$@"
}

_recheck() {
    want=$1
    name=$2
    shift 2
    texts=
    while [ "${1:-}" != "--" ]; do
        texts="${texts}${1}
"
        shift
    done
    shift
    count=$((count + 1))
    log="${work}/${name}.log"
    mark=$(wc -l < "${log}")
    status=0
    cmake -S "${source}" -B "${work}/${name}" "$@" >> "${log}" 2>&1 || status=$?
    tail -n +"$((mark + 1))" "${log}" | tr '\n' ' ' | tr -s ' ' > "${log}.again"
    missing=
    while [ -n "${texts}" ]; do
        text=${texts%%
*}
        texts=${texts#*
}
        if ! grep -F -- "${text}" "${log}.again" > /dev/null; then
            missing="${missing} '${text}'"
        fi
    done
    if [ "${status}" -eq "${want}" ] && [ -z "${missing}" ]; then
        echo "ok: ${name}, configured again"
    else
        echo "FAILED: ${name}, configured again: exit ${status}, the output does not hold:${missing}" >&2
        cat "${log}.again" >&2
        echo >&2
        failed=$((failed + 1))
    fi
}

# again <name> <text>...: as recheck, without arguments.
again() {
    recheck "$@" --
}

# lacks <name> <text>: the whole output of the configure <name> holds no
#   <text> (read as one line per paragraph: CMake wraps its messages).
lacks() {
    count=$((count + 1))
    if tr '\n' ' ' < "${work}/$1.log" | tr -s ' ' \
            | grep -F -- "$2" > /dev/null; then
        echo "FAILED: $1: the output holds '$2'" >&2
        failed=$((failed + 1))
    else
        echo "ok: $1: the output holds no '$2'"
    fi
}

# has_target <name> <target> <yes|no>: whether the configure <name> built
# the target <target> (the generator's help target lists them).
has_target() {
    count=$((count + 1))
    if cmake --build "${work}/$1" --target help 2> /dev/null \
            | grep -F -- "$2" > /dev/null; then
        got=yes
    else
        got=no
    fi
    if [ "${got}" = "$3" ]; then
        echo "ok: $1 builds $2: $3"
    else
        echo "FAILED: $1 builds $2: ${got}, expected $3" >&2
        failed=$((failed + 1))
    fi
}

# compiles_only_for <name> <sm> <yes|no>: whether the configure <name>, which
#   was given CMAKE_EXPORT_COMPILE_COMMANDS=ON, compiles its CUDA sources
#   for the architecture <sm> and no other.
compiles_only_for() {
    count=$((count + 1))
    found=$(grep -o 'arch=compute_[0-9a-z]*' "${work}/$1/compile_commands.json" \
        2> /dev/null | sort -u | tr '\n' ' ')
    if [ "${found}" = "arch=compute_$2 " ]; then
        got=yes
    else
        got=no
    fi
    if [ "${got}" = "$3" ]; then
        echo "ok: $1 compiles for compute_$2 only: $3"
    else
        echo "FAILED: $1 compiles for '${found}', expected compute_$2 only" >&2
        failed=$((failed + 1))
    fi
}

# file_has <name> <file> <text> <yes|no>: whether the file, under the
#   configure <name>'s directory, holds the text.
file_has() {
    count=$((count + 1))
    got=no
    if [ -f "${work}/$1/$2" ] \
            && grep -F -- "$3" "${work}/$1/$2" > /dev/null; then
        got=yes
    fi
    if [ "${got}" = "$4" ]; then
        echo "ok: $1: $2 holds the text: $4"
    else
        echo "FAILED: $1: $2 holds the text: ${got}, expected $4" >&2
        failed=$((failed + 1))
    fi
}

# cache_has <name> <cache line> <yes|no>: whether the cache of the configure
#   <name> holds a line starting with <cache line>: "ENTRY" for the entry
#   whatever its value, "ENTRY:TYPE=value" for one of that value.
cache_has() {
    count=$((count + 1))
    got=no
    if [ -f "${work}/$1/CMakeCache.txt" ] \
            && grep -q "^$2" "${work}/$1/CMakeCache.txt"; then
        got=yes
    fi
    if [ "${got}" = "$3" ]; then
        echo "ok: $1 caches $2: $3"
    else
        echo "FAILED: $1 caches $2: ${got}, expected $3" >&2
        failed=$((failed + 1))
    fi
}

# toolkit <dir> <version> <libcublas:yes|no>: a CUDA toolkit for the
#   scenarios of the option logic, as FindCUDAToolkit reads one with no
#   compiler of its own: the version file, the header and libcudart it asks
#   for, and libcublas where wanted. cmake/tests/options enables no CUDA
#   language and runs the tree's check of the toolkit over it.
toolkit() {
    mkdir -p "$1/bin" "$1/include" "$1/lib64"
    printf 'CUDA Version %s\n' "$2" > "$1/version.txt"
    printf '{"cuda":{"name":"CUDA SDK","version":"%s"}}\n' "$2" \
        > "$1/version.json"
    : > "$1/include/cuda_runtime.h"
    : > "$1/lib64/libcudart.so"
    if [ "$3" = yes ]; then
        : > "$1/lib64/libcublas.so"
    fi
}

# ---- the facts -------------------------------------------------------------
f_cuda=-DFACT_CUDA_COMPILER=ON
f_torch=-DFACT_TORCH=ON
f_python=-DFACT_PYTHON=ON
f_install=-DFACT_INSTALLED_NNTILE=ON
f_install_cuda_free="-DFACT_INSTALLED_NNTILE=ON -DFACT_INSTALLED_NNTILE_CUDA=OFF"
f_install_bridge=-DFACT_INSTALLED_TORCH_NNTILE=ON
prefix_built='NNTile option NNTILE_PREFIX: "" (AUTO: none: libnntile is built in this tree)'
prefix_not_found='NNTile option NNTILE_PREFIX: "" (AUTO: none: no installed libnntile was found)'
prefix_found="NNTile option NNTILE_PREFIX: /fact/nntile (AUTO: the prefix of the installed libnntile that was found)"
prefix_follows="NNTile option BUILD_LIBNNTILE: OFF (AUTO: an installed libnntile is linked instead (NNTILE_PREFIX))"
# The bridge's line at AUTO over its prefix asked for says what is true
# where no installed bridge is looked for too (the wheel OFF, no LibTorch).
bridge_prefix_why="a prefix is asked for (TORCH_NNTILE_PREFIX), so no libtorch_nntile is built here; the wheel links the installed one where it links a bridge"
bridge_prefix_follows="NNTile option BUILD_LIBTORCH_NNTILE: OFF (AUTO: ${bridge_prefix_why})"
prefix_unfit="NNTile option NNTILE_PREFIX is given as '/nowhere' and cannot be used: no nntile package config (nntileConfig.cmake) is under it."
bridge_prefix_built='NNTile option TORCH_NNTILE_PREFIX: "" (AUTO: none: libtorch_nntile is built in this tree)'
# A prefix asked for is on CMAKE_PREFIX_PATH before the installed package is
# looked for: the probe checks (FACT_PREFIX_ON_PATH, FACT_BRIDGE_PREFIX_ON_PATH),
# and the configure prints the path at its end. The scenarios give the path
# empty to see one entry, and none of the machine's.
prefix_wanted="-DCMAKE_PREFIX_PATH= -DFACT_PREFIX_ON_PATH=/fact/nntile"
bridge_prefix_wanted="-DCMAKE_PREFIX_PATH= -DFACT_BRIDGE_PREFIX_ON_PATH=/fact/torch_nntile"
path_nntile="options test: CMAKE_PREFIX_PATH is '/fact/nntile'"
path_bridge="options test: CMAKE_PREFIX_PATH is '/fact/torch_nntile'"
path_nowhere="options test: CMAKE_PREFIX_PATH is '/nowhere'"
path_empty="options test: CMAKE_PREFIX_PATH is ''"

lib_on=-DEXPECT_BUILD_LIBNNTILE=ON
tests_on="-DEXPECT_BUILD_TESTING=ON -DEXPECT_BUILD_COVERAGE=OFF"
tests_off="-DEXPECT_BUILD_TESTING=OFF -DEXPECT_BUILD_COVERAGE=OFF"
coverage_on="-DEXPECT_BUILD_TESTING=ON -DEXPECT_BUILD_COVERAGE=ON"
repair_off=-DEXPECT_TORCH_NNTILE_WHEEL_REPAIR=OFF
toolkit="${work}/toolkit"
toolkit "${toolkit}" 12.4.131 yes
toolkit "${toolkit}-old" 11.4.48 yes
toolkit "${toolkit}-no-cublas" 12.4.131 no
cuda_on="-DEXPECT_NNTILE_ENABLE_CUDA=ON -DEXPECT_CUDA_LANGUAGE=ON -DCUDAToolkit_ROOT=${toolkit}"
cuda_off="-DEXPECT_NNTILE_ENABLE_CUDA=OFF -DEXPECT_CUDA_LANGUAGE="
bridge_on=-DEXPECT_BUILD_LIBTORCH_NNTILE=ON
bridge_off=-DEXPECT_BUILD_LIBTORCH_NNTILE=OFF
wheel_on=-DEXPECT_BUILD_TORCH_NNTILE=ON
wheel_off=-DEXPECT_BUILD_TORCH_NNTILE=OFF
lib_given_off=-DBUILD_LIBNNTILE=OFF
tests_given_off=-DBUILD_TESTING=OFF
bridge_given_off=-DBUILD_LIBTORCH_NNTILE=OFF
wheel_given_on=-DBUILD_TORCH_NNTILE=ON
wheel_given_off=-DBUILD_TORCH_NNTILE=OFF

# ---- the option logic under facts ------------------------------------------
# What was looked for is read too: a probe runs only while an option that
# reads its fact can still be built.
probe_torch="the probe ran: torch"
probe_cuda="the probe ran: cuda"
probe_python="the probe ran: python"
probe_bridge="the probe ran: installed torch_nntile"
probe_nntile="the probe ran: installed nntile"
language="the CUDA language was enabled"
ok everything-there "${probe_torch}" "${probe_cuda}" "${probe_python}" \
    "options test: the wheel version is 2.0.0" \
    "NNTile option CMAKE_CUDA_ARCHITECTURES: 70;75;80;86;89;90 (AUTO: the list the tree builds for)" \
    "NNTile option TORCH_NNTILE_WHEEL_VERSION: 2.0.0 (AUTO: 2.0.0 with the CUDA device kind, 2.0.0+sim without it)" \
    "NNTile option TORCH_NNTILE_WHEELHOUSE: ${work}/everything-there/wheelhouse (AUTO: the build directory's wheelhouse/)" \
    "${prefix_built}" "${bridge_prefix_built}" -- \
    ${f_cuda} ${f_torch} ${f_python} \
    ${lib_on} ${tests_on} ${repair_off} ${cuda_on} ${bridge_on} ${wheel_on}
lacks everything-there "${probe_nntile}"
lacks everything-there "the wheel version is 2.0.0+sim"
lacks everything-there "${probe_bridge}"
ok no-torch-probe "${probe_cuda}" -- ${f_cuda} ${bridge_given_off} ${wheel_given_off} \
    ${lib_on} ${tests_on} ${repair_off} ${cuda_on}
lacks no-torch-probe "${probe_torch}"
lacks no-torch-probe "${probe_python}"
lacks no-torch-probe "${probe_bridge}"
ok cuda-given-off "${probe_torch}" "${probe_python}" -- ${f_torch} ${f_python} \
    -DNNTILE_ENABLE_CUDA=OFF ${lib_on} ${tests_on} ${repair_off} ${cuda_off} \
    ${bridge_on} ${wheel_on}
lacks cuda-given-off "${probe_cuda}"
lacks cuda-given-off "${language}"
ok no-cuda-compiler -- ${f_torch} ${f_python} \
    ${lib_on} ${tests_on} ${repair_off} ${cuda_off} ${bridge_on} ${wheel_on}
ok no-libtorch "NNTile option BUILD_LIBTORCH_NNTILE: OFF (AUTO: needs LibTorch)" \
    "NNTile option BUILD_TORCH_NNTILE: OFF (AUTO: needs a libtorch_nntile" -- \
    ${f_cuda} ${lib_on} ${tests_on} ${repair_off} ${cuda_on} ${bridge_off} ${wheel_off}
ok no-python -- ${f_cuda} ${f_torch} \
    ${lib_on} ${tests_on} ${repair_off} ${cuda_on} ${bridge_on} ${wheel_off}
# The bridge given OFF, the wheel from an installed bridge: over an
# installed library. Over one built here the configure stops: the
# installed bridge was built against the library installed beside it.
ok bridge-given-off-wheel-from-an-install "${probe_bridge}" \
    "NNTile option BUILD_LIBTORCH_NNTILE: OFF (given)" \
    "NNTile option BUILD_TORCH_NNTILE: ON (AUTO)" -- \
    ${f_torch} ${f_python} ${f_install} ${f_install_bridge} \
    ${bridge_given_off} ${lib_given_off} ${tests_on} ${repair_off} ${cuda_off} ${wheel_on}
fail bridge-from-an-install-over-the-library-built-here \
    "BUILD_TORCH_NNTILE would link an installed libtorch_nntile" \
    "over a libnntile built in this tree" \
    "Pass -DNNTILE_PREFIX=/fact/torch_nntile to link the library from there too" \
    "or pass -DBUILD_LIBTORCH_NNTILE=ON to build the bridge here, or pass -DBUILD_TORCH_NNTILE=OFF to build no wheel" -- \
    ${f_torch} ${f_python} ${f_install_bridge} ${bridge_given_off} \
    ${lib_on} ${tests_on} ${repair_off} ${cuda_off} ${wheel_on}
# The third remedy of that stop: the wheel given OFF builds no wheel, and
# the installed bridge is not looked for (docs/build/README.md, "Libnntile
# only").
ok bridge-installed-wheel-given-off \
    "NNTile option BUILD_LIBTORCH_NNTILE: OFF (given)" \
    "NNTile option BUILD_TORCH_NNTILE: OFF (given)" -- \
    ${f_torch} ${f_python} ${f_install_bridge} ${bridge_given_off} ${wheel_given_off} \
    ${lib_on} ${tests_on} ${repair_off} ${cuda_off}
lacks bridge-installed-wheel-given-off "${probe_bridge}"
ok bridge-given-off-nothing-installed "NNTile option BUILD_TORCH_NNTILE: OFF (AUTO: needs a libtorch_nntile" -- \
    ${f_torch} ${f_python} ${bridge_given_off} ${lib_on} ${tests_on} ${repair_off} ${cuda_off} ${wheel_off}
# The same over a bridge prefix given empty (an older tree wrote the empty
# entry into every build directory): none is looked for under it, and the
# bridge installed anywhere is linked or the wheel is OFF for want of one.
ok bridge-prefix-given-empty-nothing-installed \
    'NNTile option TORCH_NNTILE_PREFIX: "" (given)' \
    "NNTile option BUILD_TORCH_NNTILE: OFF (AUTO: needs a libtorch_nntile" -- \
    ${f_torch} ${f_python} -DTORCH_NNTILE_PREFIX= ${bridge_given_off} ${lib_on} ${tests_on} ${repair_off} ${cuda_off} ${wheel_off}
ok bridge-prefix-given-empty-bridge-installed \
    'NNTile option TORCH_NNTILE_PREFIX: "" (given)' \
    "NNTile option BUILD_LIBTORCH_NNTILE: OFF (given)" \
    "NNTile option BUILD_TORCH_NNTILE: ON (AUTO)" -- \
    ${f_torch} ${f_python} ${f_install} ${f_install_bridge} -DTORCH_NNTILE_PREFIX= \
    ${bridge_given_off} ${lib_given_off} ${tests_on} ${repair_off} ${cuda_off} ${wheel_on}
ok tests-given-off -- ${f_cuda} ${f_torch} ${f_python} ${tests_given_off} \
    ${lib_on} ${tests_off} ${repair_off} ${cuda_on} ${bridge_on} ${wheel_on}
ok coverage-given-on -- ${f_cuda} ${f_torch} ${f_python} -DBUILD_COVERAGE=ON \
    ${lib_on} ${coverage_on} ${repair_off} ${cuda_on} ${bridge_on} ${wheel_on}
ok repair-given-on -- ${f_torch} ${f_python} ${lib_on} ${tests_on} \
    -DTORCH_NNTILE_WHEEL_REPAIR=ON -DEXPECT_TORCH_NNTILE_WHEEL_REPAIR=ON ${cuda_off} ${bridge_on} ${wheel_on}
ok spellings -- -DBUILD_TESTING=1 -DBUILD_COVERAGE=NO -DNNTILE_ENABLE_CUDA=off \
    -DBUILD_LIBTORCH_NNTILE=off -DBUILD_TORCH_NNTILE=n \
    ${lib_on} ${tests_on} ${repair_off} ${cuda_off} ${bridge_off} ${wheel_off}
# A switch given empty is OFF, as CMake reads an empty value, and its line
# says "given".
ok switch-given-empty "NNTile option BUILD_TESTING: OFF (given)" \
    "NNTile option BUILD_LIBTORCH_NNTILE: OFF (given)" \
    "NNTile option BUILD_TORCH_NNTILE: OFF (given)" -- \
    -DBUILD_TESTING= -DBUILD_LIBTORCH_NNTILE= -DBUILD_TORCH_NNTILE= \
    ${lib_on} ${tests_off} ${repair_off} ${cuda_off}
ok layered-over-a-cuda-install "${probe_nntile}" -- \
    ${f_install} -DFACT_INSTALLED_NNTILE_CUDA=ON ${f_cuda} \
    ${lib_given_off} -DEXPECT_BUILD_LIBNNTILE=OFF ${tests_on} ${repair_off} ${cuda_on} ${bridge_off} ${wheel_off}
ok layered-over-a-cuda-free-install "NNTile option NNTILE_ENABLE_CUDA: OFF (AUTO: needs an installed libnntile built with CUDA" -- \
    ${f_install_cuda_free} ${f_cuda} ${f_torch} ${f_python} \
    ${lib_given_off} -DEXPECT_BUILD_LIBNNTILE=OFF ${tests_on} ${repair_off} ${cuda_off} ${bridge_on} ${wheel_on}
ok enclosing-project "the cache entry BUILD_COVERAGE='OFF' is not read" \
    "BUILD_COVERAGE=ON; the cache entry" \
    "NNTile option BUILD_COVERAGE: ON (given by the enclosing project)" -- \
    ${f_cuda} -DTEST_ENCLOSING=ON -DBUILD_COVERAGE=OFF \
    ${lib_on} -DEXPECT_BUILD_TESTING=ON -DEXPECT_BUILD_COVERAGE=ON ${repair_off} ${cuda_on}
ok enclosing-variable "NNTile option BUILD_LIBTORCH_NNTILE: OFF (given by the enclosing project)" \
    "NNTile option BUILD_TORCH_NNTILE: OFF (AUTO: needs a libtorch_nntile" \
    "the cache entry BUILD_LIBTORCH_NNTILE='ON' is not read" -- \
    ${f_cuda} -DTEST_ENCLOSING_VARIABLE=ON -DBUILD_LIBTORCH_NNTILE=ON \
    ${lib_on} ${tests_on} ${repair_off} ${cuda_on} ${bridge_off} ${wheel_off}

fail wheel-on-nothing-installed "BUILD_TORCH_NNTILE is ON and cannot be built" \
    "BUILD_TORCH_NNTILE needs a libtorch_nntile" "BUILD_LIBTORCH_NNTILE: OFF (given)" \
    "An option it needs is OFF: BUILD_LIBTORCH_NNTILE: OFF (given)" -- \
    ${f_torch} ${f_python} ${bridge_given_off} ${wheel_given_on}
fail wheel-on-no-libtorch "BUILD_TORCH_NNTILE is ON and cannot be built" \
    "An option it needs is OFF: BUILD_LIBTORCH_NNTILE: OFF (AUTO: needs LibTorch)" -- \
    -DBUILD_TORCH_NNTILE=ON
fail cuda-on-no-compiler "NNTILE_ENABLE_CUDA is ON and cannot be built" \
    "NNTILE_ENABLE_CUDA needs a CUDA compiler" \
    "use the core preset, cmake --preset core, or pass -DNNTILE_ENABLE_CUDA=OFF" -- \
    -DNNTILE_ENABLE_CUDA=ON
fail cuda-on-over-a-cuda-free-install "NNTILE_ENABLE_CUDA is ON and cannot be built" \
    "needs an installed libnntile built with CUDA" -- \
    ${f_install_cuda_free} ${f_cuda} ${lib_given_off} -DNNTILE_ENABLE_CUDA=ON
# What the kind needs of the toolkit is no option's: it is checked where the
# CUDA language is enabled, and stops the configure at AUTO as well as given
# ON. A compiler can come with an older toolkit; a thin one has no cuBLAS.
fail cuda-on-old-toolkit \
    "Could NOT find CUDAToolkit: Found unsuitable version \"11.4.48\", but required is at least \"12.0\"" -- \
    ${f_cuda} -DNNTILE_ENABLE_CUDA=ON "-DCUDAToolkit_ROOT=${toolkit}-old"
fail cuda-auto-old-toolkit \
    "NNTile option NNTILE_ENABLE_CUDA: ON (AUTO)" \
    "Found unsuitable version \"11.4.48\", but required is at least \"12.0\"" -- \
    ${f_cuda} "-DCUDAToolkit_ROOT=${toolkit}-old"
# By the toolkit's age, and by nothing else that would stop it there.
lacks cuda-on-old-toolkit "The CUDA device kind needs cuBLAS"
lacks cuda-auto-old-toolkit "The CUDA device kind needs cuBLAS"
fail cuda-auto-no-cublas \
    "The CUDA device kind needs cuBLAS, and none was found" \
    "Pass -DNNTILE_ENABLE_CUDA=OFF for a build without the kind." -- \
    ${f_cuda} "-DCUDAToolkit_ROOT=${toolkit}-no-cublas"
fail coverage-without-tests "BUILD_COVERAGE is ON and cannot be built" \
    "BUILD_TESTING: OFF (given)" -- -DBUILD_COVERAGE=ON -DBUILD_TESTING=OFF
fail repair-without-wheel "TORCH_NNTILE_WHEEL_REPAIR is ON and cannot be built" \
    "BUILD_TORCH_NNTILE: OFF (AUTO: needs a Python 3 interpreter" -- \
    ${f_torch} -DTORCH_NNTILE_WHEEL_REPAIR=ON
fail bad-value "BUILD_TESTING='MAYBE' is not one of AUTO, ON, OFF" -- \
    -DBUILD_TESTING=MAYBE
fail bad-number "BUILD_TESTING='2' is not one of AUTO, ON, OFF" -- \
    -DBUILD_TESTING=2
fail nothing-to-build "nothing would be built" "${prefix_not_found}" \
    "pass -DBUILD_LIBNNTILE=ON to build the library" -- \
    ${lib_given_off} ${tests_given_off}
fail tests-over-nothing "nothing would be built" "${prefix_not_found}" \
    "BUILD_TESTING: OFF (AUTO: needs a libnntile" -- ${lib_given_off}
fail shared-libs-off "BUILD_SHARED_LIBS=OFF cannot be honoured" \
    "Pass -DBUILD_SHARED_LIBS=ON to build with shared libraries." -- \
    -DBUILD_SHARED_LIBS=OFF
# The device kind asked for, and nothing that would carry it (the kind is
# looked for first: over the scenario's toolkit, with its cuBLAS).
fail cuda-on-with-nothing-built \
    "NNTILE_ENABLE_CUDA is ON and nothing would be built with the device kind" \
    "Pass -DBUILD_LIBNNTILE=ON, or pass -DNNTILE_ENABLE_CUDA=OFF" -- \
    ${f_cuda} "-DCUDAToolkit_ROOT=${toolkit}" -DNNTILE_ENABLE_CUDA=ON \
    ${lib_given_off} ${tests_given_off} ${bridge_given_off} ${wheel_given_off}
# An enclosing project's variable with a value that is none of the three.
fail enclosing-bad-value "BUILD_TESTING='MAYBE' is not one of AUTO, ON, OFF" -- \
    -DTEST_ENCLOSING_BAD=ON
# An option that reads one declared with it, not before it.
fail wrong-order \
    "NNTile option NNTILE_TEST_FIRST reads NNTILE_TEST_SECOND before it is resolved: declare an option after the options it reads" -- \
    -DTEST_WRONG_ORDER=ON
# The wheel's version is the tree's where none is given, and names a build
# without the device kind; one given is the user's, and one that names the
# other build is warned of at the configure, both ways (the wheel's build
# refuses it).
ok wheel-without-the-kind "NNTile option BUILD_TORCH_NNTILE: ON (AUTO)" \
    "NNTile option NNTILE_ENABLE_CUDA: OFF (AUTO: needs a CUDA compiler" \
    "options test: the wheel version is 2.0.0+sim" \
    "NNTile option TORCH_NNTILE_WHEEL_VERSION: 2.0.0+sim (AUTO: 2.0.0 with the CUDA device kind, 2.0.0+sim without it)" \
    "NNTile option TORCH_NNTILE_WHEELHOUSE: ${work}/wheel-without-the-kind/wheelhouse (AUTO: the build directory's wheelhouse/)" -- \
    ${f_torch} ${f_python} ${lib_on} ${tests_on} ${repair_off} ${cuda_off} \
    -DEXPECT_BUILD_LIBTORCH_NNTILE=ON -DEXPECT_BUILD_TORCH_NNTILE=ON
lacks wheel-without-the-kind "CMake Warning"
ok wheel-version-given "options test: the wheel version is 9.9" \
    "NNTile option TORCH_NNTILE_WHEEL_VERSION: 9.9 (given)" "CMake Warning" \
    "torch_nntile wheel version 9.9 is the CUDA wheel's, and this build has no CUDA device kind" \
    "-DTORCH_NNTILE_WHEEL_VERSION=AUTO to take the tree's default, 2.0.0+sim." -- \
    ${f_torch} ${f_python} ${lib_on} ${tests_on} ${repair_off} ${cuda_off} \
    ${bridge_on} ${wheel_on} -DTORCH_NNTILE_WHEEL_VERSION=9.9
# AUTO returns the version to the tree's.
recheck wheel-version-given \
    "NNTile option TORCH_NNTILE_WHEEL_VERSION: 2.0.0+sim (AUTO:" -- \
    -DTORCH_NNTILE_WHEEL_VERSION=AUTO
cache_has wheel-version-given "TORCH_NNTILE_WHEEL_VERSION:STRING=AUTO" yes
ok wheel-version-sim-with-the-kind \
    "NNTile option TORCH_NNTILE_WHEEL_VERSION: 9.9+sim (given)" "CMake Warning" \
    "torch_nntile wheel version 9.9+sim is the simulation wheel's, and this build has the CUDA device kind" \
    "-DTORCH_NNTILE_WHEEL_VERSION=9.9, or pass -DTORCH_NNTILE_WHEEL_VERSION=AUTO" -- \
    ${f_cuda} ${f_torch} ${f_python} ${lib_on} ${tests_on} ${repair_off} \
    ${cuda_on} ${bridge_on} ${wheel_on} -DTORCH_NNTILE_WHEEL_VERSION=9.9+sim
# Nothing is no version.
fail wheel-version-given-empty \
    "NNTile option TORCH_NNTILE_WHEEL_VERSION is given as '' and cannot be used: it is no version." -- \
    ${f_torch} ${f_python} ${lib_on} ${tests_on} ${repair_off} ${cuda_off} \
    ${bridge_on} ${wheel_on} -DTORCH_NNTILE_WHEEL_VERSION=
lacks everything-there "CMake Warning"
# The directory is the build directory's wheelhouse/, or the one given.
ok wheelhouse-given "NNTile option TORCH_NNTILE_WHEELHOUSE: /elsewhere/wheels (given)" -- \
    ${f_torch} ${f_python} ${lib_on} ${tests_on} ${repair_off} ${cuda_off} \
    ${bridge_on} ${wheel_on} "-DTORCH_NNTILE_WHEELHOUSE=/elsewhere/wheels"
# Nothing is no directory (left to the wheel's own CMake, it would make
# one under the filesystem's root).
fail wheelhouse-given-empty \
    "NNTile option TORCH_NNTILE_WHEELHOUSE is given as '' and cannot be used: it is no directory." -- \
    ${f_torch} ${f_python} ${lib_on} ${tests_on} ${repair_off} ${cuda_off} \
    ${bridge_on} ${wheel_on} -DTORCH_NNTILE_WHEELHOUSE=

# ---- the parameters ---------------------------------------------------------
# A parameter is AUTO by default, and the tree deduces its value: from what
# is installed and from the options resolved before it. A value given is
# the user's, and one the configure cannot use stops it; so does one that
# AUTO took and cannot.
# The architecture list: the tree's at AUTO, resolved before the language
# is enabled, and reaching the scope that enables it.
architecture="NNTile option CMAKE_CUDA_ARCHITECTURES: 70;75;80;86;89;90 (AUTO: the list the tree builds for)"
ok architecture-auto "${architecture}" -- ${f_cuda} "-DCUDAToolkit_ROOT=${toolkit}"
cache_has architecture-auto "CMAKE_CUDA_ARCHITECTURES:STRING=AUTO" yes
ok architecture-given "NNTile option CMAKE_CUDA_ARCHITECTURES: 89 (given)" -- \
    ${f_cuda} "-DCUDAToolkit_ROOT=${toolkit}" "-DCMAKE_CUDA_ARCHITECTURES=89"
cache_has architecture-given "CMAKE_CUDA_ARCHITECTURES:STRING=89" yes
recheck architecture-given "${architecture}" -- \
    "-DCMAKE_CUDA_ARCHITECTURES=AUTO"
cache_has architecture-given "CMAKE_CUDA_ARCHITECTURES:STRING=AUTO" yes
# Nothing is no architecture list (CMake would stop at the language, naming
# no option).
fail architecture-given-empty \
    "NNTile option CMAKE_CUDA_ARCHITECTURES is given as '' and cannot be used: it is no architecture list." \
    "Pass -DCMAKE_CUDA_ARCHITECTURES=<list>, or -DCMAKE_CUDA_ARCHITECTURES=AUTO for the default." -- \
    ${f_cuda} "-DCUDAToolkit_ROOT=${toolkit}" -DCMAKE_CUDA_ARCHITECTURES=
ok engine-architectures \
    "NNTile option CMAKE_CUDA_ARCHITECTURES: 75 (AUTO: the one the engine's suites are built for)" \
    "options test: the architectures are 75" -- -DTEST_ENGINE_ARCHITECTURES=ON
ok engine-architectures-given \
    "NNTile option CMAKE_CUDA_ARCHITECTURES: 80;86 (given)" \
    "options test: the architectures are 80;86" -- \
    -DTEST_ENGINE_ARCHITECTURES=ON "-DCMAKE_CUDA_ARCHITECTURES=80;86"
# An installed libnntile: where it comes from is an option. With the library
# built in this tree, none is looked for; with the library OFF, the prefix
# is the one of the library found; a prefix asked for is on
# CMAKE_PREFIX_PATH before the installed library is looked for under it,
# alone, and the library is not built here; nothing under it stops the
# configure. The library given ON, none is looked for, a prefix asked for
# or not: the prefix is a hint for what else is installed under it.
ok prefix-not-looked-for "${prefix_built}" -- ${f_cuda} ${lib_on} ${tests_on} ${cuda_on}
lacks prefix-not-looked-for "${probe_nntile}"
ok prefix-found "${prefix_found}" -- ${f_install} ${lib_given_off} ${tests_on}
fail prefix-given-unfit "${prefix_unfit}" "or -DNNTILE_PREFIX=AUTO." -- \
    -DNNTILE_PREFIX=/nowhere ${tests_on}
ok prefix-given "NNTile option NNTILE_PREFIX: /fact/nntile (given)" \
    "${prefix_follows}" "${path_nntile}" -- ${f_install} -DNNTILE_PREFIX=/fact/nntile \
    ${prefix_wanted} ${tests_on}
ok prefix-given-library-on "NNTile option NNTILE_PREFIX: /fact/nntile (given)" \
    "NNTile option BUILD_LIBNNTILE: ON (given)" "${path_nntile}" -- \
    ${f_install} -DNNTILE_PREFIX=/fact/nntile -DBUILD_LIBNNTILE=ON ${tests_on}
lacks prefix-given-library-on "${probe_nntile}"
# A prefix that holds nothing, with the library given ON: built here, and
# the prefix is on the path like any asked for.
ok prefix-given-unfit-library-on "NNTile option NNTILE_PREFIX: /nowhere (given)" \
    "NNTile option BUILD_LIBNNTILE: ON (given)" "${path_nowhere}" -- \
    -DCMAKE_PREFIX_PATH= -DNNTILE_PREFIX=/nowhere -DBUILD_LIBNNTILE=ON ${lib_on} ${tests_on}
lacks prefix-given-unfit-library-on "${probe_nntile}"
# A prefix given empty asks for none: the library is built in this tree,
# nothing is put on the path, and an environment that names one is not
# read over it (an older tree wrote the empty entry into every build
# directory).
ok prefix-given-empty 'NNTile option NNTILE_PREFIX: "" (given)' \
    "NNTile option BUILD_LIBNNTILE: ON (AUTO)" "${path_empty}" -- \
    -DCMAKE_PREFIX_PATH= -DNNTILE_PREFIX= ${lib_on} ${tests_on}
CHECK_ENV="env NNTILE_PREFIX=/fact/nntile"
ok prefix-given-empty-over-the-environment \
    'NNTile option NNTILE_PREFIX: "" (given)' \
    "NNTile option BUILD_LIBNNTILE: ON (AUTO)" "${path_empty}" -- \
    -DCMAKE_PREFIX_PATH= -DTEST_ENVIRONMENT_PREFIXES=ON -DNNTILE_PREFIX= ${lib_on} ${tests_on}
# A prefix given empty, with the library given OFF: none is looked for
# under it; the library is looked for wherever. Found, it is linked; not
# found, the switches that need one say so themselves.
ok prefix-given-empty-library-off-installed \
    'NNTile option NNTILE_PREFIX: "" (given)' "BUILD_LIBNNTILE: OFF (given)" -- \
    -DNNTILE_PREFIX= ${lib_given_off} ${f_install} ${tests_on}
fail prefix-given-empty-library-off-nothing-installed "nothing would be built" \
    'NNTile option NNTILE_PREFIX: "" (given)' \
    "BUILD_TESTING: OFF (AUTO: needs a libnntile" -- \
    -DNNTILE_PREFIX= ${lib_given_off}
# The environment names a prefix as well, and it is examined the same way;
# one given on the command line is read before it.
CHECK_ENV="env NNTILE_PREFIX=/fact/nntile"
ok prefix-environment \
    "NNTile option NNTILE_PREFIX: /fact/nntile (AUTO: the environment's)" \
    "${prefix_follows}" "${path_nntile}" -- -DTEST_ENVIRONMENT_PREFIXES=ON ${f_install} \
    ${prefix_wanted} ${tests_on}
CHECK_ENV="env NNTILE_PREFIX=/nowhere"
fail prefix-environment-unfit "NNTile option NNTILE_PREFIX is '/nowhere' (AUTO: the environment's) and cannot be used: no nntile package config (nntileConfig.cmake) is under it." -- \
    -DTEST_ENVIRONMENT_PREFIXES=ON
ok prefix-command-line-wins "NNTile option NNTILE_PREFIX: /fact/nntile (given)" \
    "${path_nntile}" -- -DTEST_ENVIRONMENT_PREFIXES=ON ${f_install} \
    ${prefix_wanted} -DNNTILE_PREFIX=/fact/nntile ${tests_on}
CHECK_ENV=
# A prefix that holds the package, and the package stopped at a dependency
# it did not find: said so, not that no config is there.
fail prefix-given-library-stopped \
    "NNTile option NNTILE_PREFIX is given as '/fact/nntile' and cannot be used: its package configuration stopped: stopped by the test" -- \
    -DFACT_INSTALLED_NNTILE_STOPPED=ON -DCMAKE_PREFIX_PATH= \
    -DNNTILE_PREFIX=/fact/nntile ${lib_on} ${tests_on}
# The engine's root asked for is on CMAKE_PREFIX_PATH too, before the
# installed library is looked for: given, or the environment's.
ok engine-root-given-on-path \
    "NNTile option NNHAUL_ROOT: ${work} (given)" \
    "options test: CMAKE_PREFIX_PATH is '${work}'" -- \
    -DCMAKE_PREFIX_PATH= "-DNNHAUL_ROOT=${work}" ${f_install} ${lib_given_off} ${tests_on}
CHECK_ENV="env NNHAUL_ROOT=${work}"
ok engine-root-environment-on-path \
    "NNTile option NNHAUL_ROOT: ${work} (AUTO: the environment's)" \
    "options test: CMAKE_PREFIX_PATH is '${work}'" -- \
    -DTEST_ENVIRONMENT_PREFIXES=ON -DCMAKE_PREFIX_PATH= ${f_install} ${lib_given_off} ${tests_on}
CHECK_ENV=
# A variable set in the environment and empty is no value, and the line
# says that, not that the variable is not in the environment.
CHECK_ENV="env NNHAUL_ROOT="
ok nnhaul-root-environment-empty \
    'NNTile option NNHAUL_ROOT: "" (AUTO: empty in the environment: the in-tree engine)' -- \
    -DTEST_ENVIRONMENT_PREFIXES=ON -DCMAKE_PREFIX_PATH= ${lib_on} ${tests_on}
lacks nnhaul-root-environment-empty "not in the environment"
CHECK_ENV=
# The installed bridge, as the library above. It is looked for only where
# LibTorch was found and the wheel may be built: its package config demands
# LibTorch, and the wheel alone links it. Over a library built here the
# configure stops, naming both, and its three remedies are each shown to
# mend from the configure that stopped.
fail bridge-installed-over-the-library-built-here \
    "NNTile option TORCH_NNTILE_PREFIX: /fact/torch_nntile (AUTO: the prefix of the installed libtorch_nntile that was found)" \
    "BUILD_TORCH_NNTILE would link an installed libtorch_nntile, installed under /fact/torch_nntile, over a libnntile built in this tree" \
    "Pass -DNNTILE_PREFIX=/fact/torch_nntile to link the library from there too (BUILD_LIBNNTILE follows it to OFF at AUTO, or pass -DBUILD_LIBNNTILE=AUTO), or pass -DBUILD_LIBTORCH_NNTILE=ON to build the bridge here, or pass -DBUILD_TORCH_NNTILE=OFF to build no wheel." -- \
    ${f_torch} ${f_python} ${f_install_bridge} ${bridge_given_off} \
    ${lib_on} ${tests_on} ${wheel_on}
recheck bridge-installed-over-the-library-built-here \
    "NNTile option BUILD_LIBTORCH_NNTILE: ON (given)" \
    "NNTile option BUILD_TORCH_NNTILE: ON (AUTO)" -- \
    -DBUILD_LIBTORCH_NNTILE=ON -DEXPECT_BUILD_LIBTORCH_NNTILE=ON
# The wheel given OFF: no installed bridge is looked for, asked for or not.
ok bridge-not-looked-for-wheel-off \
    'NNTile option TORCH_NNTILE_PREFIX: "" (AUTO: none: the wheel is OFF (BUILD_TORCH_NNTILE), so none is linked)' -- \
    ${f_torch} ${f_python} ${bridge_given_off} ${f_install_bridge} \
    ${lib_on} ${tests_on} -DBUILD_TORCH_NNTILE=OFF
lacks bridge-not-looked-for-wheel-off "${probe_bridge}"
# The installed bridge found at AUTO: over the installed library, with the
# bridge given OFF and the wheel ON.
ok bridge-prefix-found \
    "NNTile option TORCH_NNTILE_PREFIX: /fact/torch_nntile (AUTO: the prefix of the installed libtorch_nntile that was found)" \
    "NNTile option BUILD_LIBTORCH_NNTILE: OFF (given)" -- \
    ${f_install} ${f_install_bridge} ${f_torch} ${f_python} ${lib_given_off} \
    -DEXPECT_BUILD_LIBNNTILE=OFF ${tests_on} ${repair_off} ${cuda_off} \
    ${bridge_given_off} ${wheel_on}
# A package directory a configure before left in the cache (the real
# find_package writes one) is no prefix where nothing looked for one in
# this configure: the wheel OFF, LibTorch not found, or the bridge built
# here. (The library's is the real tree's: real-layered-then-library-on.)
stale="-DFACT_BRIDGE_PACKAGE_DIRECTORY_IN_CACHE=ON"
ok bridge-prefix-stale-wheel-off \
    'NNTile option TORCH_NNTILE_PREFIX: "" (AUTO: none: the wheel is OFF (BUILD_TORCH_NNTILE), so none is linked)' -- \
    ${stale} ${f_torch} ${f_python} ${bridge_given_off} ${f_install_bridge} \
    ${lib_on} ${tests_on} -DBUILD_TORCH_NNTILE=OFF
ok bridge-prefix-stale-no-libtorch \
    'NNTile option TORCH_NNTILE_PREFIX: "" (AUTO: none: LibTorch was not found, so none was looked for)' -- \
    ${stale} ${bridge_given_off} ${lib_on} ${tests_on} ${wheel_off}
ok bridge-prefix-stale-bridge-built \
    'NNTile option TORCH_NNTILE_PREFIX: "" (AUTO: none: libtorch_nntile is built in this tree)' -- \
    ${stale} ${f_torch} ${f_python} -DBUILD_LIBTORCH_NNTILE=ON \
    -DEXPECT_BUILD_LIBTORCH_NNTILE=ON ${lib_on} ${tests_on} ${wheel_on}
ok bridge-prefix-not-found \
    'NNTile option TORCH_NNTILE_PREFIX: "" (AUTO: none: no installed libtorch_nntile was found)' -- \
    ${f_torch} ${f_python} ${bridge_given_off} ${lib_on} ${tests_on} ${wheel_off}
ok bridge-prefix-no-libtorch \
    'NNTile option TORCH_NNTILE_PREFIX: "" (AUTO: none: LibTorch was not found, so none was looked for)' -- \
    ${bridge_given_off} ${lib_on} ${tests_on}
fail bridge-prefix-given-unfit "NNTile option TORCH_NNTILE_PREFIX is given as '/nowhere' and cannot be used: no torch_nntile package config (torch_nntileConfig.cmake) is under it." -- \
    ${f_torch} -DTORCH_NNTILE_PREFIX=/nowhere
# The bridge's package that stopped at a dependency it did not find
# (LibTorch, the nntile it was built with): said so, as the library's is.
# (LibTorch is a fact here: where none is found, no bridge is looked for.)
fail bridge-prefix-given-stopped \
    "NNTile option TORCH_NNTILE_PREFIX is given as '/fact/torch_nntile' and cannot be used: its package configuration stopped: stopped by the test" -- \
    -DFACT_INSTALLED_TORCH_NNTILE_STOPPED=ON -DCMAKE_PREFIX_PATH= \
    -DTORCH_NNTILE_PREFIX=/fact/torch_nntile ${f_torch} ${lib_on} ${tests_on}
# Asked for, with the library linked from an install too: the bridge
# follows to OFF, and the prefix is on the path before the probe.
ok bridge-prefix-given \
    "NNTile option BUILD_LIBNNTILE: OFF (given)" \
    "${bridge_prefix_follows}" \
    "${path_bridge}" -- \
    ${f_torch} ${f_python} ${f_install} ${f_install_bridge} ${bridge_prefix_wanted} \
    -DTORCH_NNTILE_PREFIX=/fact/torch_nntile ${lib_given_off} ${tests_on} ${wheel_on}
# Asked for, with the library built here: the prefix is on the path for the
# probe, and the configure stops where the wheel would link the installed
# bridge. The third remedy of the stop, taken: no wheel, no stop (the
# bridge at AUTO follows its prefix to OFF, as everywhere).
fail bridge-prefix-given-library-built \
    "NNTile option TORCH_NNTILE_PREFIX: /fact/torch_nntile (given)" \
    "BUILD_TORCH_NNTILE would link an installed libtorch_nntile, installed under /fact/torch_nntile, over a libnntile built in this tree" -- \
    ${f_torch} ${f_python} ${f_install_bridge} ${bridge_prefix_wanted} \
    -DTORCH_NNTILE_PREFIX=/fact/torch_nntile ${lib_on} ${tests_on} ${wheel_on}
recheck bridge-prefix-given-library-built \
    "NNTile option BUILD_TORCH_NNTILE: OFF (given)" \
    "${bridge_prefix_follows}" \
    "NNTile option BUILD_LIBNNTILE: ON (AUTO)" -- \
    -DBUILD_TORCH_NNTILE=OFF -DEXPECT_BUILD_TORCH_NNTILE=OFF
# Asked for and given empty (an older tree wrote the entry into every
# build directory): no prefix is asked for, the bridge is looked for
# wherever, and the stop names the prefix the one found is installed
# under, not the empty one: its first remedy, taken, passes that as the
# library's prefix, and the library and the bridge come from it.
fail bridge-prefix-given-empty-over-the-library-built-here \
    'NNTile option TORCH_NNTILE_PREFIX: "" (given)' \
    "BUILD_TORCH_NNTILE would link an installed libtorch_nntile, installed under /fact/torch_nntile, over a libnntile built in this tree" \
    "Pass -DNNTILE_PREFIX=/fact/torch_nntile to link the library from there too" -- \
    ${f_torch} ${f_python} ${f_install} ${f_install_bridge} ${bridge_given_off} \
    -DTORCH_NNTILE_PREFIX= ${lib_on} ${tests_on} ${wheel_on}
recheck bridge-prefix-given-empty-over-the-library-built-here \
    'NNTile option TORCH_NNTILE_PREFIX: "" (given)' \
    "NNTile option NNTILE_PREFIX: /fact/torch_nntile (given)" \
    "NNTile option BUILD_LIBNNTILE: OFF (AUTO: an installed libnntile is linked instead (NNTILE_PREFIX))" \
    "NNTile option BUILD_TORCH_NNTILE: ON (AUTO)" -- \
    -DNNTILE_PREFIX=/fact/torch_nntile -DEXPECT_BUILD_LIBNNTILE=OFF
# The same with the library given ON: the remedy names the flag that
# returns it to AUTO. Taken, the library and the bridge come from the one
# prefix.
fail bridge-prefix-given-library-given-on \
    "BUILD_TORCH_NNTILE would link an installed libtorch_nntile, installed under /fact/torch_nntile, over a libnntile built in this tree" \
    "or pass -DBUILD_LIBNNTILE=AUTO" -- \
    ${f_torch} ${f_python} ${f_install} ${f_install_bridge} ${bridge_prefix_wanted} \
    -DTORCH_NNTILE_PREFIX=/fact/torch_nntile -DBUILD_LIBNNTILE=ON ${tests_on} ${wheel_on}
recheck bridge-prefix-given-library-given-on \
    "NNTile option NNTILE_PREFIX: /fact/torch_nntile (given)" \
    "NNTile option BUILD_LIBNNTILE: OFF (AUTO: an installed libnntile is linked instead (NNTILE_PREFIX))" -- \
    -DNNTILE_PREFIX=/fact/torch_nntile -DBUILD_LIBNNTILE=AUTO -DEXPECT_BUILD_LIBNNTILE=OFF
ok bridge-prefix-given-bridge-on \
    "NNTile option BUILD_LIBTORCH_NNTILE: ON (given)" "${path_bridge}" -- \
    ${f_torch} ${f_python} ${f_install_bridge} \
    -DTORCH_NNTILE_PREFIX=/fact/torch_nntile -DBUILD_LIBTORCH_NNTILE=ON \
    ${lib_on} ${tests_on}
lacks bridge-prefix-given-bridge-on "${probe_bridge}"
# The environment's, where nothing is asked for on the command line.
CHECK_ENV="env TORCH_NNTILE_PREFIX=/fact/torch_nntile"
ok bridge-prefix-environment \
    "NNTile option TORCH_NNTILE_PREFIX: /fact/torch_nntile (AUTO: the environment's)" \
    "NNTile option BUILD_LIBNNTILE: OFF (given)" \
    "${bridge_prefix_follows}" \
    "${path_bridge}" -- \
    -DTEST_ENVIRONMENT_PREFIXES=ON ${f_torch} ${f_python} ${f_install} ${f_install_bridge} \
    ${bridge_prefix_wanted} ${lib_given_off} ${tests_on} ${wheel_on}
CHECK_ENV=
# A prefix asked for where no installed bridge is looked for: the wheel
# given OFF, or LibTorch not found. The bridge is OFF at AUTO all the
# same, and its line says so, none being linked.
ok bridge-prefix-asked-wheel-given-off \
    "NNTile option TORCH_NNTILE_PREFIX: /fact/torch_nntile (given)" \
    "${bridge_prefix_follows}" \
    "NNTile option BUILD_TORCH_NNTILE: OFF (given)" "${path_bridge}" -- \
    ${f_torch} ${f_python} ${f_install_bridge} ${bridge_prefix_wanted} \
    -DTORCH_NNTILE_PREFIX=/fact/torch_nntile ${lib_on} ${tests_on} -DBUILD_TORCH_NNTILE=OFF
lacks bridge-prefix-asked-wheel-given-off "${probe_bridge}"
ok bridge-prefix-asked-no-libtorch \
    "NNTile option TORCH_NNTILE_PREFIX: /fact/torch_nntile (given)" \
    "NNTile option BUILD_LIBTORCH_NNTILE: OFF (AUTO: ${bridge_prefix_why}; needs LibTorch)" \
    "NNTile option BUILD_TORCH_NNTILE: OFF (AUTO: needs a libtorch_nntile" "${path_bridge}" -- \
    ${bridge_prefix_wanted} -DTORCH_NNTILE_PREFIX=/fact/torch_nntile ${lib_on} ${tests_on}
lacks bridge-prefix-asked-no-libtorch "${probe_bridge}"
# What a declaration refuses.
fail declared-twice "NNTile option BUILD_LIBNNTILE is declared twice" -- \
    -DTEST_TWICE=ON
fail parameter-without-code \
    "NNTile option NNTILE_TEST_VALUE: a parameter wants RESOLVE <code>" -- \
    -DTEST_NO_RESOLVE=ON
fail not-one-of "NNTile option NNTILE_TEST_CHOICE='THIRD' is not one of AUTO, FIRST, SECOND" -- \
    -DTEST_NOT_ONE_OF=ON -DNOT_ONE_OF=THIRD
# An option reads the options resolved before it: declared after the one it
# reads, it resolves; declared before, the resolution refuses it, for a need
# and for AUTO_IF alike.
ok right-order "NNTile option NNTILE_TEST_SECOND: ON (AUTO)" \
    "NNTile option NNTILE_TEST_FIRST: ON (AUTO)" -- -DTEST_RIGHT_ORDER=ON
fail wrong-order-auto-if \
    "NNTile option NNTILE_TEST_AUTO reads NNTILE_TEST_LATE before it is resolved: declare an option after the options it reads" -- \
    -DTEST_WRONG_AUTO_IF=ON
fail wrong-order-parameter-code \
    "NNTile option NNTILE_TEST_EARLY reads BUILD_TESTING before it is resolved: declare an option after the options it reads" -- \
    -DTEST_PARAMETER_ORDER=ON
fail wrong-order-parameter-check \
    "NNTile option NNTILE_TEST_EARLY_CHECK reads BUILD_TESTING before it is resolved: declare an option after the options it reads" -- \
    -DTEST_PARAMETER_CHECK_ORDER=ON
ok one-of "NNTile option NNTILE_TEST_CHOICE: SECOND (given by the enclosing project)" -- \
    -DTEST_NOT_ONE_OF=ON -DNOT_ONE_OF=SECOND

# ---- the pip nvidia-* libraries ---------------------------------------------
# cmake/NNTilePreferPipCuda.cmake over package trees of its own. Each
# scenario's trees are under its build directory, which the script names.
# The option needs cuBLAS under its path: at AUTO it follows what is
# there; given ON, it stops without it; and the environment's ask stops
# where the paths do not answer it.
pip_need="NNTILE_CUDA_FROM_PIP needs libcublas.so.12 under NVIDIA_CUBLAS_LIBRARY_PATH"
pip_off="NNTile option NNTILE_CUDA_FROM_PIP: OFF (AUTO: needs libcublas.so.12 under NVIDIA_CUBLAS_LIBRARY_PATH"
pip_no_cublas="pip-cuda test: CUDA::cublas is no target"
source=${pip}
ok pip-cuda-auto-nothing "${pip_off}" "${pip_no_cublas}" \
    'NNTile option NVIDIA_CUBLAS_LIBRARY_PATH: "" (AUTO: not in the environment)' --
lacks pip-cuda-auto-nothing "CMake Warning"
b="${work}/pip-cuda-auto-by-cache-entry/nvidia"
ok pip-cuda-auto-by-cache-entry "NNTile option NNTILE_CUDA_FROM_PIP: ON (AUTO)" \
    "CUDA::cublas -> ${b}/cublas/lib/libcublas.so.12 (pip nvidia)" \
    "CUDA::cublasLt -> ${b}/cublas/lib/libcublasLt.so.12 (pip nvidia)" \
    "pip-cuda test: CUDA::cudart is no target" \
    "NNTile option NVIDIA_CUBLAS_LIBRARY_PATH: ${b}/cublas/lib (given)" \
    'NNTile option NVIDIA_CUDA_RUNTIME_LIBRARY_PATH: "" (AUTO: not in the environment)' -- \
    "-DNVIDIA_CUBLAS_LIBRARY_PATH=${b}/cublas/lib" \
    "-DNVIDIA_CUBLAS_INCLUDE_PATH=${b}/cublas/include"
lacks pip-cuda-auto-by-cache-entry "CMake Warning"
cache_has pip-cuda-auto-by-cache-entry \
    "NVIDIA_CUBLAS_LIBRARY_PATH:STRING=${b}/cublas/lib" yes
b="${work}/pip-cuda-auto-by-environment/nvidia"
CHECK_ENV="env NVIDIA_CUBLAS_LIBRARY_PATH=${b}/cublas/lib NVIDIA_CUBLAS_INCLUDE_PATH=${b}/cublas/include NVIDIA_CUDA_RUNTIME_LIBRARY_PATH=${b}/cuda_runtime/lib NVIDIA_CUDA_RUNTIME_INCLUDE_PATH=${b}/cuda_runtime/include"
ok pip-cuda-auto-by-environment "NNTile option NNTILE_CUDA_FROM_PIP: ON (AUTO)" \
    "CUDA::cublas -> ${b}/cublas/lib/libcublas.so.12 (pip nvidia)" \
    "CUDA::cudart -> ${b}/cuda_runtime/lib/libcudart.so.12 (pip nvidia)" \
    "NNTile option NVIDIA_CUBLAS_LIBRARY_PATH: ${b}/cublas/lib (AUTO: the environment's)" --
CHECK_ENV=
cache_has pip-cuda-auto-by-environment "NVIDIA_CUBLAS_LIBRARY_PATH:STRING=AUTO" yes
cache_has pip-cuda-auto-by-environment "NNTILE_CUDA_FROM_PIP:STRING=AUTO" yes
b="${work}/pip-cuda-given-path-wins/nvidia"
CHECK_ENV="env NVIDIA_CUBLAS_LIBRARY_PATH=${work}/pip-cuda-given-path-wins/nowhere"
ok pip-cuda-given-path-wins "CUDA::cublas -> ${b}/cublas/lib/libcublas.so.12 (pip nvidia)" \
    "NNTile option NVIDIA_CUBLAS_LIBRARY_PATH: ${b}/cublas/lib (given)" -- \
    "-DNVIDIA_CUBLAS_LIBRARY_PATH=${b}/cublas/lib"
CHECK_ENV=
cache_has pip-cuda-given-path-wins \
    "NVIDIA_CUBLAS_LIBRARY_PATH:STRING=${b}/cublas/lib" yes
# A path given empty is nothing, over the environment's: no cuBLAS is
# found, and the option is OFF at AUTO.
b="${work}/pip-cuda-path-given-empty/nvidia"
CHECK_ENV="env NVIDIA_CUBLAS_LIBRARY_PATH=${b}/cublas/lib"
ok pip-cuda-path-given-empty "${pip_off}" "${pip_no_cublas}" \
    'NNTile option NVIDIA_CUBLAS_LIBRARY_PATH: "" (given)' -- \
    -DNVIDIA_CUBLAS_LIBRARY_PATH=
lacks pip-cuda-path-given-empty "CMake Warning"
CHECK_ENV=
b="${work}/pip-cuda-given-off-with-paths/nvidia"
ok pip-cuda-given-off-with-paths \
    "NNTile option NNTILE_CUDA_FROM_PIP: OFF (given)" "${pip_no_cublas}" \
    "NNTile option NVIDIA_CUBLAS_LIBRARY_PATH: ${b}/cublas/lib (given)" -- \
    -DNNTILE_CUDA_FROM_PIP=OFF "-DNVIDIA_CUBLAS_LIBRARY_PATH=${b}/cublas/lib"
cache_has pip-cuda-given-off-with-paths "NNTILE_CUDA_FROM_PIP:STRING=OFF" yes
# The option ON, and a path that holds no copy of one of its libraries: a
# warning names it, and the toolkit's copy is linked where there is one.
b="${work}/pip-cuda-cudart-missing-under-its-path/nvidia"
mkdir -p "${b}/empty/lib"
ok pip-cuda-cudart-missing-under-its-path "CMake Warning" \
    "pip CUDA lib 'cudart' not found under ${b}/empty/lib: the toolkit's copy is linked where there is one" \
    "CUDA::cublas -> ${b}/cublas/lib/libcublas.so.12 (pip nvidia)" \
    "pip-cuda test: CUDA::cudart is no target" -- \
    "-DNVIDIA_CUBLAS_LIBRARY_PATH=${b}/cublas/lib" \
    "-DNVIDIA_CUDA_RUNTIME_LIBRARY_PATH=${b}/empty/lib"
b="${work}/pip-cuda-cublasLt-missing-under-its-path"
mkdir -p "${b}/cublas/lib" "${b}/nvidia"
: > "${b}/cublas/lib/libcublas.so.12"
ok pip-cuda-cublasLt-missing-under-its-path "CMake Warning" \
    "pip CUDA lib 'cublasLt' not found under ${b}/cublas/lib: the toolkit's copy is linked where there is one" \
    "CUDA::cublas -> ${b}/cublas/lib/libcublas.so.12 (pip nvidia)" \
    "pip-cuda test: CUDA::cublasLt is no target" -- \
    "-DNVIDIA_CUBLAS_LIBRARY_PATH=${b}/cublas/lib"
fail pip-cuda-given-on-no-paths \
    "NNTILE_CUDA_FROM_PIP is ON and cannot be built" "${pip_need}" \
    "pass -DNNTILE_CUDA_FROM_PIP=OFF." -- -DNNTILE_CUDA_FROM_PIP=ON
# A path that holds no cuBLAS: at AUTO the option is OFF and its line says
# why, given ON the configure stops.
b="${work}/pip-cuda-path-without-cublas/nvidia"
mkdir -p "${b}/empty/lib"
ok pip-cuda-path-without-cublas "${pip_off}" "${pip_no_cublas}" -- \
    "-DNVIDIA_CUBLAS_LIBRARY_PATH=${b}/empty/lib"
lacks pip-cuda-path-without-cublas "CMake Warning"
fail pip-cuda-given-on-path-without-cublas \
    "NNTILE_CUDA_FROM_PIP is ON and cannot be built" "${pip_need}" -- \
    -DNNTILE_CUDA_FROM_PIP=ON "-DNVIDIA_CUBLAS_LIBRARY_PATH=${b}/empty/lib"
# Nothing outside the path is looked at: a library elsewhere, on one of
# the machine's search paths, is not taken for the pip one.
b="${work}/pip-cuda-nothing-outside-the-path"
mkdir -p "${b}/elsewhere/lib" "${b}/nvidia/empty/lib"
: > "${b}/elsewhere/lib/libcublas.so.12"
ok pip-cuda-nothing-outside-the-path "${pip_off}" "${pip_no_cublas}" -- \
    "-DNVIDIA_CUBLAS_LIBRARY_PATH=${b}/nvidia/empty/lib" \
    "-DCMAKE_LIBRARY_PATH=${b}/elsewhere/lib"
b="${work}/pip-cuda-env-asks-with-path/nvidia"
CHECK_ENV="env NNTILE_CUDA_FROM_PIP=1 NVIDIA_CUBLAS_LIBRARY_PATH=${b}/cublas/lib"
ok pip-cuda-env-asks-with-path "NNTile option NNTILE_CUDA_FROM_PIP: ON (AUTO)" \
    "CUDA::cublas -> ${b}/cublas/lib/libcublas.so.12 (pip nvidia)" --
CHECK_ENV=
cache_has pip-cuda-env-asks-with-path "NNTILE_CUDA_FROM_PIP:STRING=AUTO" yes
CHECK_ENV="env NNTILE_CUDA_FROM_PIP=1"
fail pip-cuda-env-asks-without-paths \
    "NNTILE_CUDA_FROM_PIP=1 is in the environment and cannot be honoured" \
    "${pip_need}" "pass -DNNTILE_CUDA_FROM_PIP=OFF." --
CHECK_ENV="env NNTILE_CUDA_FROM_PIP=1 NVIDIA_CUBLAS_LIBRARY_PATH=${work}/pip-cuda-path-without-cublas/nvidia/empty/lib"
fail pip-cuda-env-asks-path-without-cublas \
    "NNTILE_CUDA_FROM_PIP=1 is in the environment and cannot be honoured" --
ok pip-cuda-env-given-off-wins \
    "NNTile option NNTILE_CUDA_FROM_PIP: OFF (given)" -- -DNNTILE_CUDA_FROM_PIP=OFF
# The environment's ask is read in every spelling a switch takes for true,
# as a switch given is (Y and TRUE among them, in any case); a value that
# is none is no ask. Each spelling stands where the paths do not answer
# it, which only the ask makes the configure stop on.
CHECK_ENV="env NNTILE_CUDA_FROM_PIP=yes"
fail pip-cuda-env-asks-in-another-spelling \
    "NNTILE_CUDA_FROM_PIP=yes is in the environment and cannot be honoured" \
    "${pip_need}" "pass -DNNTILE_CUDA_FROM_PIP=OFF." --
CHECK_ENV="env NNTILE_CUDA_FROM_PIP=y"
fail pip-cuda-env-asks-as-y \
    "NNTILE_CUDA_FROM_PIP=y is in the environment and cannot be honoured" \
    "${pip_need}" "pass -DNNTILE_CUDA_FROM_PIP=OFF." --
CHECK_ENV="env NNTILE_CUDA_FROM_PIP=y NVIDIA_CUBLAS_LIBRARY_PATH=${work}/pip-cuda-env-asks-with-path/nvidia/cublas/lib"
ok pip-cuda-env-asks-as-y-with-path "NNTile option NNTILE_CUDA_FROM_PIP: ON (AUTO)" --
CHECK_ENV="env NNTILE_CUDA_FROM_PIP=TRUE"
fail pip-cuda-env-asks-as-true \
    "NNTILE_CUDA_FROM_PIP=TRUE is in the environment and cannot be honoured" \
    "${pip_need}" "pass -DNNTILE_CUDA_FROM_PIP=OFF." --
CHECK_ENV="env NNTILE_CUDA_FROM_PIP=True"
fail pip-cuda-env-asks-as-true-in-another-case \
    "NNTILE_CUDA_FROM_PIP=True is in the environment and cannot be honoured" \
    "${pip_need}" "pass -DNNTILE_CUDA_FROM_PIP=OFF." --
CHECK_ENV="env NNTILE_CUDA_FROM_PIP=maybe"
ok pip-cuda-env-value-that-is-no-ask "${pip_off}" "${pip_no_cublas}" --
CHECK_ENV=
# The pip rule is read once in a configure: by the tree where it enables
# the language, and again by the engine's directory where the tree has.
# A second reading of it is nothing.
source=${facts}
ok pip-rule-read-twice "${pip_off}" -- \
    -DTEST_PIP_TWICE=ON ${f_cuda} ${bridge_given_off} ${wheel_given_off} \
    ${lib_on} ${tests_on} ${repair_off} ${cuda_on}
lacks pip-rule-read-twice "declared twice"
cache_has pip-rule-read-twice "NVIDIA_CUBLAS_LIBRARY_PATH:STRING=AUTO" yes

# ---- the real tree: the embedded nnhaul ------------------------------------
# With no torch product asked for, nothing here looks for LibTorch or a
# CUDA toolkit. The tree fetches its two test-only dependencies into the
# first configure; the others take them from there.
source=${root}
ok real-torchless-without-off-flags "NNTile option BUILD_LIBNNTILE: ON (AUTO)" \
    "NNTile option BUILD_LIBTORCH_NNTILE: OFF (AUTO: needs LibTorch)" \
    "NNTile option BUILD_TORCH_NNTILE: OFF (AUTO: needs a libtorch_nntile" \
    'NNTile option NNHAUL_ROOT: "" (AUTO: not in the environment: the in-tree engine)' \
    "NNTile option NNHAUL_LIBRARY_TYPE: SHARED (given by the enclosing project)" \
    "NNTile option NNHAUL_DEFAULT_CHUNK_SIZE_MB: 4 (AUTO: the engine's own default)" \
    "NNTile option NNTILE_CATCH2_GIT_TAG: v3.11.0 (AUTO: the tree's pin)" \
    "NNTile option JSON_Install: ON (AUTO)" -- \
    -DNNTILE_ENABLE_CUDA=OFF -DCMAKE_PREFIX_PATH= ${extra}
deps="${work}/real-torchless-without-off-flags/_deps"
if [ -z "${extra}" ] && [ -d "${deps}/nlohmann_json-src" ] \
        && [ -d "${deps}/catch2-src" ]; then
    extra="-DFETCHCONTENT_SOURCE_DIR_NLOHMANN_JSON=${deps}/nlohmann_json-src"
    extra="${extra} -DFETCHCONTENT_SOURCE_DIR_CATCH2=${deps}/catch2-src"
fi
no_torch="-DNNTILE_ENABLE_CUDA=OFF -DBUILD_LIBTORCH_NNTILE=OFF -DBUILD_TORCH_NNTILE=OFF ${extra}"
ok real-embedded-switch-follows-testing "NNTile option NNHAUL_BUILD_TESTS: OFF (given by the enclosing project)" \
    -- ${no_torch} -DBUILD_TESTING=OFF
ok real-embedded-switch-not-read "the cache entry NNHAUL_BUILD_TESTS='OFF' is not read" \
    "NNTile option NNHAUL_BUILD_TESTS: ON (given by the enclosing project)" \
    -- ${no_torch} -DNNHAUL_BUILD_TESTS=OFF
# A build directory of an older tree holds what that tree wrote: BOOL
# entries for the options, its own values in the entries of the embedded
# nnhaul's switches, and empty entries for the engine's root and the two
# install prefixes. Configured again, the values agree, so nothing is
# warned, the tree's INTERNAL entries go, and the empty prefixes ask for
# no installed library: this tree's is built.
cat >> "${work}/real-embedded-switch-follows-testing/CMakeCache.txt" <<'EOF'
BUILD_SHARED_LIBS:BOOL=ON
BUILD_TESTING:BOOL=OFF
NNHAUL_ROOT:PATH=
NNTILE_PREFIX:PATH=
TORCH_NNTILE_PREFIX:PATH=
NNHAUL_BUILD_TESTS:INTERNAL=OFF
NNHAUL_BUILD_EXAMPLES:INTERNAL=OFF
NNHAUL_ENABLE_CUDA:INTERNAL=OFF
NNHAUL_INSTALL:BOOL=ON
NNHAUL_LIBRARY_TYPE:STRING=SHARED
EOF
again real-embedded-switch-follows-testing \
    "NNTile option BUILD_SHARED_LIBS: ON (given)" \
    "NNTile option BUILD_TESTING: OFF (given)" \
    "NNTile option BUILD_LIBNNTILE: ON (AUTO)" \
    'NNTile option NNHAUL_ROOT: "" (given)' \
    'NNTile option NNTILE_PREFIX: "" (given)' \
    'NNTile option TORCH_NNTILE_PREFIX: "" (given)' \
    "NNTile option NNHAUL_BUILD_TESTS: OFF (given by the enclosing project)"
lacks real-embedded-switch-follows-testing "is not read"
cache_has real-embedded-switch-follows-testing "NNHAUL_BUILD_TESTS:" no
# The same build directory, the library given OFF over its empty prefix:
# the refusal is the switches' own, not the prefix's.
refail real-embedded-switch-follows-testing "nothing would be built" \
    'NNTile option NNTILE_PREFIX: "" (given)' \
    "NNTile option BUILD_LIBNNTILE: OFF (given)" -- ${no_torch} -DBUILD_LIBNNTILE=OFF
fail real-static-engine "NNHAUL_LIBRARY_TYPE=STATIC cannot be honoured" \
    "the embedded nntile builds its engine shared" -- \
    ${no_torch} -DNNHAUL_LIBRARY_TYPE=STATIC
# Any other value is refused with the same words, an empty one and one
# misspelled among them: the engine built here is the shared one, and
# the refusal says that whatever the value is.
fail real-library-type-given-empty "NNHAUL_LIBRARY_TYPE= cannot be honoured" \
    "the embedded nntile builds its engine shared" -- \
    ${no_torch} -DNNHAUL_LIBRARY_TYPE=
fail real-library-type-misspelled "NNHAUL_LIBRARY_TYPE=shared cannot be honoured" \
    "the embedded nntile builds its engine shared" -- \
    ${no_torch} -DNNHAUL_LIBRARY_TYPE=shared
# The two values an older tree wrote into every build directory, given: both
# are honoured. AUTO, the default of the switch, is honoured as well.
ok real-older-values-given "nnhaul: using the in-tree subproject" \
    "NNTile option NNHAUL_INSTALL: ON (given by the enclosing project)" -- \
    ${no_torch} -DNNHAUL_LIBRARY_TYPE=SHARED -DNNHAUL_INSTALL=ON
lacks real-older-values-given "is not read"
ok real-engine-install-auto "nnhaul: using the in-tree subproject" \
    "NNTile option NNHAUL_INSTALL: ON (given by the enclosing project)" -- \
    ${no_torch} -DNNHAUL_INSTALL=AUTO
lacks real-engine-install-auto "is not read"
fail real-no-engine-install "cannot be honoured" -- ${no_torch} -DNNHAUL_INSTALL=OFF
# A BOOL entry an older tree's option() wrote is read as given; -D=AUTO
# returns it to the default.
ok real-older-entry-as-given "NNTile option BUILD_TESTING: OFF (given)" -- \
    -DNNTILE_ENABLE_CUDA=OFF -DBUILD_LIBTORCH_NNTILE=OFF \
    -DBUILD_TORCH_NNTILE=OFF -DBUILD_TESTING:BOOL=OFF ${extra}
recheck real-older-entry-as-given "NNTile option BUILD_TESTING: ON (AUTO)" -- \
    -DBUILD_TESTING=AUTO
cache_has real-older-entry-as-given "BUILD_TESTING:STRING=AUTO" yes
has_target real-older-entry-as-given tests_nntile_constants yes
fail real-wheel-on-no-libtorch "BUILD_TORCH_NNTILE is ON and cannot be built" \
    "BUILD_LIBTORCH_NNTILE: OFF (AUTO: needs LibTorch)" -- \
    -DNNTILE_ENABLE_CUDA=OFF -DCMAKE_PREFIX_PATH= -DBUILD_TORCH_NNTILE=ON ${extra}
# nlohmann_json is fetched here, and is installed with nntile: the
# installed package does find_dependency(nlohmann_json).
fail real-json-install-off "JSON_Install=OFF cannot be honoured" -- \
    -DNNTILE_ENABLE_CUDA=OFF -DCMAKE_PREFIX_PATH= -DJSON_Install=OFF ${extra}
# Where an installed nlohmann_json and an installed Catch2 are taken, the
# fetched copies' options are not declared: a value given for one is said
# so, not silently dropped. (The fake packages set what a configuration
# file sets: found and version.)
deps="${work}/installed-deps"
mkdir -p "${deps}/share/cmake/nlohmann_json" "${deps}/lib/cmake/Catch2"
printf 'set(nlohmann_json_VERSION 3.11.3)\nset(nlohmann_json_FOUND TRUE)\nadd_library(nlohmann_json::nlohmann_json INTERFACE IMPORTED GLOBAL)\n' \
    > "${deps}/share/cmake/nlohmann_json/nlohmann_jsonConfig.cmake"
printf 'set(PACKAGE_VERSION 3.11.3)\nset(PACKAGE_VERSION_COMPATIBLE TRUE)\nset(PACKAGE_VERSION_EXACT FALSE)\n' \
    > "${deps}/share/cmake/nlohmann_json/nlohmann_jsonConfigVersion.cmake"
cat > "${deps}/lib/cmake/Catch2/Catch2Config.cmake" <<EOF
set(Catch2_VERSION 3.11.3)
set(Catch2_FOUND TRUE)
include("${deps}/lib/cmake/Catch2/Catch.cmake")
add_library(Catch2::Catch2 INTERFACE IMPORTED GLOBAL)
add_library(Catch2::Catch2WithMain INTERFACE IMPORTED GLOBAL)
EOF
printf 'set(PACKAGE_VERSION 3.11.3)\nset(PACKAGE_VERSION_COMPATIBLE TRUE)\nset(PACKAGE_VERSION_EXACT FALSE)\n' \
    > "${deps}/lib/cmake/Catch2/Catch2ConfigVersion.cmake"
printf 'function(catch_discover_tests)\nendfunction()\n' \
    > "${deps}/lib/cmake/Catch2/Catch.cmake"
ok real-values-given-not-read-over-installed \
    "NNTile option NNTILE_CATCH2_GIT_TAG: v3.9.0 (given)" \
    "NNTile option NNTILE_CATCH2_GIT_TAG is given as 'v3.9.0' and is not used: an installed Catch2 is taken" \
    "NNTile option JSON_Install is given as 'OFF' and is not read: nlohmann_json is installed, and none is fetched to install" -- \
    -DCMAKE_PREFIX_PATH="${deps}" -DNNTILE_ENABLE_CUDA=OFF -DBUILD_LIBTORCH_NNTILE=OFF \
    -DBUILD_TORCH_NNTILE=OFF -DJSON_Install=OFF -DNNTILE_CATCH2_GIT_TAG=v3.9.0
lacks real-values-given-not-read-over-installed "FetchContent"
lacks real-values-given-not-read-over-installed "NNTile option JSON_Install: OFF (given)"
# The engine's root: the environment's at AUTO, else the in-tree engine; a
# directory named that is not there stops the configure, given or not.
CHECK_ENV="env NNHAUL_ROOT=${work}/nowhere"
fail real-engine-root-environment-missing \
    "NNTile option NNHAUL_ROOT is '${work}/nowhere' (AUTO: the environment's) and cannot be used: there is no such directory." -- \
    ${no_torch}
CHECK_ENV=
fail real-engine-root-given-missing \
    "NNTile option NNHAUL_ROOT is given as '${work}/nowhere' and cannot be used: there is no such directory." -- \
    ${no_torch} "-DNNHAUL_ROOT=${work}/nowhere"
ok real-engine-root-given-empty 'NNTile option NNHAUL_ROOT: "" (given)' -- \
    ${no_torch} -DNNHAUL_ROOT=
# A prefix of an installed libnntile that holds none: the real find_package,
# given and in the environment.
fail real-prefix-given-unfit "${prefix_unfit}" -- ${no_torch} -DNNTILE_PREFIX=/nowhere
CHECK_ENV="env NNTILE_PREFIX=/nowhere"
fail real-prefix-environment-unfit \
    "NNTile option NNTILE_PREFIX is '/nowhere' (AUTO: the environment's) and cannot be used: no nntile package config (nntileConfig.cmake) is under it." -- \
    ${no_torch}
CHECK_ENV=
# The Catch2 pin is the tree's at AUTO, and the one given.
ok real-catch2-tag-given "NNTile option NNTILE_CATCH2_GIT_TAG: v3.9.0 (given)" -- \
    ${no_torch} -DNNTILE_CATCH2_GIT_TAG=v3.9.0
# Nothing is no tag (left to the fetch, it would be read as master).
fail real-catch2-tag-given-empty \
    "NNTile option NNTILE_CATCH2_GIT_TAG is given as '' and cannot be used: it is no tag." -- \
    ${no_torch} -DNNTILE_CATCH2_GIT_TAG=
# The tag given is the one fetched, where Catch2 is not installed (the
# tree fetches it from its repository).
json_only=
for arg in ${extra}; do
    case "${arg}" in
        -DFETCHCONTENT_SOURCE_DIR_CATCH2=*) ;;
        *) json_only="${json_only} ${arg}" ;;
    esac
done
ok real-catch2-tag-fetched "NNTile option NNTILE_CATCH2_GIT_TAG: v3.9.0 (given)" \
    "FetchContent v3.9.0" -- -DNNTILE_ENABLE_CUDA=OFF -DBUILD_LIBTORCH_NNTILE=OFF \
    -DBUILD_TORCH_NNTILE=OFF -DNNTILE_CATCH2_GIT_TAG=v3.9.0 ${json_only}
file_has real-catch2-tag-fetched _deps/catch2-src/CMakeLists.txt \
    "VERSION 3.9.0" yes
# A prefix given is looked under alone: an nntile package installed
# elsewhere, here on CMAKE_PREFIX_PATH, is not taken for the one under it.
# The fake package is as the real one in what matters here: its config
# finds what it depends on (find_dependency(nnhaul)) under its own prefix,
# and imports targets the test tree links.
fake="${work}/fake-nntile-install"
mkdir -p "${fake}/lib/cmake/nntile" "${fake}/lib/cmake/nnhaul"
cat > "${fake}/lib/cmake/nntile/nntileConfig.cmake" <<EOF
set(NNTILE_BUILT_WITH_CUDA OFF)
include(CMakeFindDependencyMacro)
find_dependency(nnhaul CONFIG)
add_library(nntile::nntile SHARED IMPORTED)
set_target_properties(nntile::nntile PROPERTIES
    IMPORTED_LOCATION "${fake}/libnntile.so"
    INTERFACE_INCLUDE_DIRECTORIES "${fake}")
set(nntile_FOUND TRUE)
EOF
cat > "${fake}/lib/cmake/nnhaul/nnhaulConfig.cmake" <<EOF
set(nnhaul_FOUND TRUE)
add_library(nnhaul::nnhaul SHARED IMPORTED)
set_target_properties(nnhaul::nnhaul PROPERTIES
    IMPORTED_LOCATION "${fake}/libnnhaul.so"
    INTERFACE_INCLUDE_DIRECTORIES "${fake}")
EOF
fail real-prefix-given-looks-nowhere-else "${prefix_unfit}" -- \
    -DNNTILE_PREFIX=/nowhere "-DCMAKE_PREFIX_PATH=${fake}" -DBUILD_TESTING=ON ${extra}
# The prefix is on CMAKE_PREFIX_PATH before the installed library is looked
# for under it: the package's own dependency is found there, as the real
# one's nnhaul and nlohmann_json are.
ok real-prefix-given-dependency-under-it \
    "NNTile option NNTILE_PREFIX: ${fake} (given)" \
    "NNTile option BUILD_LIBNNTILE: OFF (AUTO: an installed libnntile is linked instead (NNTILE_PREFIX))" -- \
    -DCMAKE_PREFIX_PATH= -DNNTILE_PREFIX="${fake}" -DBUILD_TESTING=ON ${no_torch}
lacks real-prefix-given-dependency-under-it "CMake Warning"
# The directory of a configure that linked an installed library, configured
# again with the library built here: the package that configure found is
# not one found by this one, and the package directory left in the cache
# names none. The library's directory is not in the build before (no
# install script of its own), and is after.
ok real-layered-then-library-on \
    "NNTile option NNTILE_PREFIX: ${fake} (AUTO: the prefix of the installed libnntile that was found)" \
    "NNTile option BUILD_LIBNNTILE: OFF (given)" -- \
    "-DCMAKE_PREFIX_PATH=${fake}" -DBUILD_LIBNNTILE=OFF -DBUILD_TESTING=ON ${no_torch}
file_has real-layered-then-library-on nntile/cmake_install.cmake nntile no
recheck real-layered-then-library-on \
    'NNTile option NNTILE_PREFIX: "" (AUTO: none: libnntile is built in this tree)' \
    "NNTile option BUILD_LIBNNTILE: ON (given)" -- -DBUILD_LIBNNTILE=ON
file_has real-layered-then-library-on nntile/cmake_install.cmake nntile yes
# The engine's root asked for is on CMAKE_PREFIX_PATH before an installed
# libnntile is looked for, and the library's package config finds the
# engine it depends on there: installed apart from the library, and
# nowhere else. Without the root the same library stops at its dependency,
# and that is what the option says.
lib_alone="${work}/lib-alone"
engine_alone="${work}/engine-alone"
mkdir -p "${lib_alone}/lib/cmake/nntile" "${engine_alone}/lib/cmake/nnhaul" \
    "${engine_alone}/include/nnhaul" "${engine_alone}/lib"
cat > "${lib_alone}/lib/cmake/nntile/nntileConfig.cmake" <<EOF
set(NNTILE_BUILT_WITH_CUDA OFF)
include(CMakeFindDependencyMacro)
find_dependency(nnhaul CONFIG)
add_library(nntile::nntile SHARED IMPORTED)
set_target_properties(nntile::nntile PROPERTIES
    IMPORTED_LOCATION "${lib_alone}/libnntile.so"
    INTERFACE_INCLUDE_DIRECTORIES "${lib_alone}")
set(nntile_FOUND TRUE)
EOF
cat > "${engine_alone}/lib/cmake/nnhaul/nnhaulConfig.cmake" <<EOF
set(nnhaul_FOUND TRUE)
add_library(nnhaul::nnhaul SHARED IMPORTED)
set_target_properties(nnhaul::nnhaul PROPERTIES
    IMPORTED_LOCATION "${engine_alone}/lib/libnnhaul.so"
    INTERFACE_INCLUDE_DIRECTORIES "${engine_alone}/include")
EOF
: > "${engine_alone}/include/nnhaul/nnhaul.hh"
printf '#define NNHAUL_BUILT_WITH_CUDA 0\n' > "${engine_alone}/include/nnhaul/defs.h"
: > "${engine_alone}/lib/libnnhaul.so"
ok real-engine-root-is-the-search-root \
    "NNTile option NNHAUL_ROOT: ${engine_alone} (given)" \
    "NNTile option NNTILE_PREFIX: ${lib_alone} (given)" \
    "NNTile option BUILD_LIBNNTILE: OFF (AUTO: an installed libnntile is linked instead (NNTILE_PREFIX))" -- \
    -DCMAKE_PREFIX_PATH= "-DNNTILE_PREFIX=${lib_alone}" \
    "-DNNHAUL_ROOT=${engine_alone}" -DBUILD_TESTING=ON ${no_torch}
lacks real-engine-root-is-the-search-root "CMake Warning"
fail real-library-without-its-engine \
    "NNTile option NNTILE_PREFIX is given as '${lib_alone}' and cannot be used: its package configuration stopped: nntile could not be found because dependency nnhaul could not be found." -- \
    -DCMAKE_PREFIX_PATH= "-DNNTILE_PREFIX=${lib_alone}" -DBUILD_TESTING=ON ${no_torch}
# With the CUDA language comes the tree's architecture list, declared once:
# the embedded engine declares none where the language is loaded already.
if command -v nvcc > /dev/null 2>&1; then
    ok real-torchless-with-cuda "NNTile option NNTILE_ENABLE_CUDA: ON (AUTO)" \
        "NNTile option CMAKE_CUDA_ARCHITECTURES: 70;75;80;86;89;90 (AUTO: the list the tree builds for)" -- \
        -DBUILD_LIBTORCH_NNTILE=OFF -DBUILD_TORCH_NNTILE=OFF ${extra} ${cuda_extra}
    lacks real-torchless-with-cuda "is declared twice"
fi

# ---- the real tree: NNTile as a subproject of another project ----------------
# An enclosing project gives the options as variables left in scope.
mkdir -p "${work}/enclosing-nntile"
cat > "${work}/enclosing-nntile/CMakeLists.txt" <<EOF
cmake_minimum_required(VERSION 3.24)
project(nntile_options_enclosing LANGUAGES CXX C)
set(NNTILE_ENABLE_CUDA OFF)
set(BUILD_LIBTORCH_NNTILE OFF)
set(BUILD_TORCH_NNTILE OFF)
add_subdirectory("${root}" nntile)
EOF
source=${work}/enclosing-nntile
ok nntile-subproject \
    "NNTile option BUILD_LIBNNTILE: ON (AUTO)" \
    "NNTile option BUILD_TESTING: ON (AUTO)" \
    "NNTile option NNTILE_ENABLE_CUDA: OFF (given by the enclosing project)" \
    "NNTile option BUILD_LIBTORCH_NNTILE: OFF (given by the enclosing project)" \
    "NNTile option BUILD_TORCH_NNTILE: OFF (given by the enclosing project)" \
    -- ${extra}
has_target nntile-subproject tests_nntile_constants yes
# The engine's install switch and its library type are not options of this
# tree, and the two refusals read a value the enclosing project gives as
# one given with -D: by nntile_set_option (the module is included from the
# tree) or by a variable left in scope. The remedy of each names who
# gives the value: one the enclosing project gave, no -D on the command
# line changes. A library type the tree can honour is honoured.
enclosing() { # <name> <the lines before the subdirectory>
    mkdir -p "${work}/enclosing-$1"
    cat > "${work}/enclosing-$1/CMakeLists.txt" <<EOF
cmake_minimum_required(VERSION 3.24)
project(nntile_options_enclosing LANGUAGES CXX C)
set(NNTILE_ENABLE_CUDA OFF)
set(BUILD_LIBTORCH_NNTILE OFF)
set(BUILD_TORCH_NNTILE OFF)
$2
add_subdirectory("${root}" nntile)
EOF
    source="${work}/enclosing-$1"
}
enclosing static-by-variable 'set(NNHAUL_LIBRARY_TYPE STATIC)'
fail enclosing-static-by-variable \
    "NNHAUL_LIBRARY_TYPE=STATIC cannot be honoured in the NNTile tree (given by the enclosing project)" \
    "Leave it at AUTO, or have the enclosing project give NNHAUL_LIBRARY_TYPE=SHARED." -- \
    ${extra}
enclosing static-by-set-option "include(\"${root}/cmake/NNTileOptions.cmake\")
nntile_set_option(NNHAUL_LIBRARY_TYPE STATIC)"
fail enclosing-static-by-set-option \
    "NNHAUL_LIBRARY_TYPE=STATIC cannot be honoured in the NNTile tree (given by the enclosing project)" -- \
    ${extra}
fail enclosing-static-command-line-cannot-mend \
    "NNHAUL_LIBRARY_TYPE=STATIC cannot be honoured in the NNTile tree (given by the enclosing project)" \
    "have the enclosing project give NNHAUL_LIBRARY_TYPE=SHARED" -- \
    ${extra} -DNNHAUL_LIBRARY_TYPE=SHARED
enclosing install-off-by-set-option "include(\"${root}/cmake/NNTileOptions.cmake\")
nntile_set_option(NNHAUL_INSTALL OFF)"
fail enclosing-install-off-by-set-option \
    "NNHAUL_INSTALL=OFF cannot be honoured in the NNTile tree (given by the enclosing project)" \
    "Leave NNHAUL_INSTALL alone, or have the enclosing project give NNHAUL_INSTALL=ON or NNHAUL_INSTALL=AUTO." -- \
    ${extra}
enclosing shared-by-set-option "include(\"${root}/cmake/NNTileOptions.cmake\")
nntile_set_option(NNHAUL_LIBRARY_TYPE SHARED)"
ok enclosing-shared-by-set-option "nnhaul: using the in-tree subproject" \
    "NNTile option NNHAUL_LIBRARY_TYPE: SHARED (given by the enclosing project)" -- ${extra}
# A remedy that names -D mends nothing where the enclosing project gives
# the value it would change, its variable being read first: the stops at
# the end of the configure and each refusal's hint say who gives.
enclosing lib-off-by-variable 'set(BUILD_LIBNNTILE OFF)'
fail enclosing-lib-off-by-variable "nothing would be built" \
    "BUILD_LIBNNTILE: OFF (given by the enclosing project)" \
    "have the enclosing project give BUILD_LIBNNTILE=ON to build the library" -- \
    ${extra}
refail enclosing-lib-off-by-variable "nothing would be built" \
    "BUILD_LIBNNTILE: OFF (given by the enclosing project)" \
    "have the enclosing project give BUILD_LIBNNTILE=ON to build the library" -- \
    ${extra} -DBUILD_LIBNNTILE=ON
lacks enclosing-lib-off-by-variable "pass -DBUILD_LIBNNTILE=ON"
# The kind given ON by the enclosing project where there is no CUDA
# compiler: the hint's -D changes nothing there, and the refusal says so.
enclosing cuda-on-by-variable 'set(NNTILE_ENABLE_CUDA ON)'
fail enclosing-cuda-on-no-compiler \
    "NNTILE_ENABLE_CUDA is ON and cannot be built" \
    "NNTILE_ENABLE_CUDA needs a CUDA compiler (nvcc)" \
    "NNTILE_ENABLE_CUDA is given by the enclosing project, and no -D on the command line changes it: have the enclosing project give NNTILE_ENABLE_CUDA OFF or AUTO." -- \
    ${extra} -DCMAKE_CUDA_COMPILER=NOTFOUND
# A parameter the enclosing project gives, and one that cannot be used:
# the hint's -D changes nothing there either.
enclosing prefix-by-variable 'set(NNTILE_PREFIX /nowhere)'
fail enclosing-prefix-by-variable \
    "NNTile option NNTILE_PREFIX is given as '/nowhere' and cannot be used" \
    "NNTILE_PREFIX is given by the enclosing project, and no -D on the command line changes it: have the enclosing project give it another value, or AUTO." -- \
    ${extra}
# A switch given ON with -D that needs a switch the enclosing project
# gives OFF: the hint names -D for that one, and the refusal says who
# gives its value.
enclosing tests-off-by-variable 'set(BUILD_TESTING OFF)'
fail enclosing-coverage-given-on "BUILD_COVERAGE is ON and cannot be built" \
    "An option it needs is OFF: BUILD_TESTING: OFF (given by the enclosing project)" \
    "BUILD_TESTING is given by the enclosing project, and no -D on the command line changes it: have the enclosing project give it ON." -- \
    ${extra} -DBUILD_COVERAGE=ON
# An enclosing project that builds the library and gives the bridge OFF,
# over an installed bridge that the wheel at AUTO would link: each remedy
# of the stop names who gives the value it would change. (The facts project
# stands for the tree, as in the scenarios above.)
mkdir -p "${work}/enclosing-bridge-over-the-library"
cat > "${work}/enclosing-bridge-over-the-library/CMakeLists.txt" <<EOF
cmake_minimum_required(VERSION 3.24)
project(nntile_options_enclosing LANGUAGES CXX C)
set(NNTILE_ENABLE_CUDA OFF)
set(BUILD_LIBNNTILE ON)
set(BUILD_LIBTORCH_NNTILE OFF)
add_subdirectory("${facts}" nntile)
EOF
source="${work}/enclosing-bridge-over-the-library"
fail enclosing-bridge-over-the-library \
    "BUILD_TORCH_NNTILE would link an installed libtorch_nntile, installed under /fact/torch_nntile, over a libnntile built in this tree" \
    "Pass -DNNTILE_PREFIX=/fact/torch_nntile to link the library from there too (BUILD_LIBNNTILE follows it to OFF at AUTO, or have the enclosing project give BUILD_LIBNNTILE=AUTO), or have the enclosing project give BUILD_LIBTORCH_NNTILE=ON to build the bridge here, or pass -DBUILD_TORCH_NNTILE=OFF to build no wheel." -- \
    -DSCENARIO=enclosing-bridge-over-the-library ${f_torch} ${f_python} \
    ${f_install_bridge} ${tests_on} ${wheel_on}
lacks enclosing-bridge-over-the-library "pass -DBUILD_LIBNNTILE=AUTO"
# The libraries static by the enclosing project's variable, as a parent
# project's own BUILD_SHARED_LIBS is often set: the refusal's remedy names
# who gives the value.
enclosing shared-libs-off-by-variable 'set(BUILD_SHARED_LIBS OFF)'
fail enclosing-shared-libs-off-by-variable "BUILD_SHARED_LIBS=OFF cannot be honoured" \
    "Have the enclosing project give BUILD_SHARED_LIBS=ON to build with shared libraries." -- \
    ${extra}
lacks enclosing-shared-libs-off-by-variable "Pass -DBUILD_SHARED_LIBS=ON"
# The wheel built, its version given by the enclosing project and naming
# the other build: each remedy of the warning names who gives the value.
# (The facts project stands for the tree.)
mkdir -p "${work}/enclosing-wheel-version"
cat > "${work}/enclosing-wheel-version/CMakeLists.txt" <<EOF
cmake_minimum_required(VERSION 3.24)
project(nntile_options_enclosing LANGUAGES CXX C)
set(NNTILE_ENABLE_CUDA OFF)
set(TORCH_NNTILE_WHEEL_VERSION 9.9)
add_subdirectory("${facts}" nntile)
EOF
source="${work}/enclosing-wheel-version"
ok enclosing-wheel-version "CMake Warning" \
    "Have the enclosing project give TORCH_NNTILE_WHEEL_VERSION=9.9+sim, or have the enclosing project give TORCH_NNTILE_WHEEL_VERSION=AUTO to take the tree's default, 2.0.0+sim." -- \
    -DSCENARIO=enclosing-wheel-version ${f_torch} ${f_python} ${lib_on} \
    ${tests_on} ${repair_off} ${bridge_on} ${wheel_on}
lacks enclosing-wheel-version "Pass -DTORCH_NNTILE_WHEEL_VERSION"
mkdir -p "${work}/enclosing-wheel-version-sim-with-the-kind"
cat > "${work}/enclosing-wheel-version-sim-with-the-kind/CMakeLists.txt" <<EOF
cmake_minimum_required(VERSION 3.24)
project(nntile_options_enclosing LANGUAGES CXX C)
set(NNTILE_ENABLE_CUDA ON)
set(TORCH_NNTILE_WHEEL_VERSION 9.9+sim)
add_subdirectory("${facts}" nntile)
EOF
source="${work}/enclosing-wheel-version-sim-with-the-kind"
ok enclosing-wheel-version-sim-with-the-kind "CMake Warning" \
    "Have the enclosing project give TORCH_NNTILE_WHEEL_VERSION=9.9, or have the enclosing project give TORCH_NNTILE_WHEEL_VERSION=AUTO to take the tree's default." -- \
    -DSCENARIO=enclosing-wheel-version-sim-with-the-kind ${f_cuda} ${f_torch} \
    ${f_python} ${lib_on} ${tests_on} ${repair_off} ${cuda_on} ${bridge_on} ${wheel_on}
lacks enclosing-wheel-version-sim-with-the-kind "Pass -DTORCH_NNTILE_WHEEL_VERSION"
source="${work}/enclosing-nntile"

# ---- the real tree: nnhaul on its own --------------------------------------
source=${root}/nnhaul
ok nnhaul-standalone "NNTile option NNHAUL_BUILD_TESTS: ON (AUTO)" \
    "NNTile option NNHAUL_INSTALL: ON (AUTO)" \
    "NNTile option NNHAUL_BUILD_EXAMPLES: ON (AUTO)" \
    "NNTile option NNHAUL_LIBRARY_TYPE: STATIC (AUTO: a static library; the NNTile tree, which embeds the engine, gives SHARED)" \
    "NNTile option NNHAUL_DEFAULT_CHUNK_SIZE_MB: 4 (AUTO: the engine's own default)" -- \
    -DNNHAUL_ENABLE_CUDA=OFF
ok nnhaul-standalone-parameters-given \
    "NNTile option NNHAUL_LIBRARY_TYPE: SHARED (given)" \
    "NNTile option NNHAUL_DEFAULT_CHUNK_SIZE_MB: 8 (given)" -- \
    -DNNHAUL_ENABLE_CUDA=OFF -DNNHAUL_LIBRARY_TYPE=SHARED \
    -DNNHAUL_DEFAULT_CHUNK_SIZE_MB=8
fail nnhaul-standalone-library-type-not-one-of \
    "NNTile option NNHAUL_LIBRARY_TYPE='BOTH' is not one of AUTO, STATIC, SHARED" -- \
    -DNNHAUL_ENABLE_CUDA=OFF -DNNHAUL_LIBRARY_TYPE=BOTH
fail nnhaul-standalone-chunk-size-not-a-number "NNTile option NNHAUL_DEFAULT_CHUNK_SIZE_MB is given as 'three' and cannot be used: it must be a positive integer number of MiB." -- \
    -DNNHAUL_ENABLE_CUDA=OFF -DNNHAUL_DEFAULT_CHUNK_SIZE_MB=three
# Nothing is no chunk class size, and is examined like any other value.
fail nnhaul-standalone-chunk-size-empty \
    "NNTile option NNHAUL_DEFAULT_CHUNK_SIZE_MB is given as '' and cannot be used: it must be a positive integer number of MiB." -- \
    -DNNHAUL_ENABLE_CUDA=OFF -DNNHAUL_DEFAULT_CHUNK_SIZE_MB=
fail nnhaul-standalone-chunk-size-not-a-power-of-two "NNTile option NNHAUL_DEFAULT_CHUNK_SIZE_MB is given as '3' and cannot be used: it must be a power of two, 1 to 2^30: the chunk-addressing path is shift/mask" -- \
    -DNNHAUL_ENABLE_CUDA=OFF -DNNHAUL_DEFAULT_CHUNK_SIZE_MB=3
fail nnhaul-standalone-chunk-size-too-large-for-the-arithmetics \
    "NNTile option NNHAUL_DEFAULT_CHUNK_SIZE_MB is given as '99999999999999999999' and cannot be used: it must be a power of two, 1 to 2^30" -- \
    -DNNHAUL_ENABLE_CUDA=OFF -DNNHAUL_DEFAULT_CHUNK_SIZE_MB=99999999999999999999
has_target nnhaul-standalone nnhaul_example_greedy_planner yes
ok nnhaul-standalone-tests-off "NNTile option NNHAUL_BUILD_EXAMPLES: OFF (AUTO: needs the nnhaul test suites" \
    -- -DNNHAUL_ENABLE_CUDA=OFF -DNNHAUL_BUILD_TESTS=OFF
has_target nnhaul-standalone-tests-off nnhaul_example_greedy_planner no
has_target nnhaul-standalone-tests-off nnhaul_plan_trace no
fail nnhaul-standalone-examples-on "NNHAUL_BUILD_EXAMPLES is ON and cannot be built" \
    "NNHAUL_BUILD_TESTS: OFF (given)" -- \
    -DNNHAUL_ENABLE_CUDA=OFF -DNNHAUL_BUILD_TESTS=OFF -DNNHAUL_BUILD_EXAMPLES=ON
fail nnhaul-standalone-cuda-on "NNHAUL_ENABLE_CUDA is ON and cannot be built" \
    "NNHAUL_ENABLE_CUDA needs a CUDA compiler" -- \
    -DNNHAUL_ENABLE_CUDA=ON -DCMAKE_CUDA_COMPILER=NOTFOUND
# The kind needs cuBLAS of the toolkit, and is said so at the configure.
# (The language is not enabled here, so CMake's FindCUDAToolkit reads the
# toolkit the scenario names; enabled, it reads the compiler's. The
# compiler is named and never run.)
cat > "${work}/no-language.cmake" <<'EOF'
macro(enable_language)
endmacro()
EOF
fail nnhaul-standalone-cuda-on-no-cublas \
    "The CUDA device kind needs cuBLAS, and none was found" \
    "Give cuBLAS through one of them, pass -DNNHAUL_ENABLE_CUDA=OFF" -- \
    "-DCMAKE_PROJECT_INCLUDE=${work}/no-language.cmake" -DNNHAUL_ENABLE_CUDA=ON \
    "-DCUDAToolkit_ROOT=${toolkit}-no-cublas" \
    "-DCMAKE_CUDA_COMPILER=${toolkit}-no-cublas/bin/nvcc"
# The same over a toolkit that has it: the configure passes.
ok nnhaul-standalone-cuda-on-cublas "NNTile option NNHAUL_ENABLE_CUDA: ON (given)" -- \
    "-DCMAKE_PROJECT_INCLUDE=${work}/no-language.cmake" -DNNHAUL_ENABLE_CUDA=ON \
    "-DCUDAToolkit_ROOT=${toolkit}" "-DCMAKE_CUDA_COMPILER=${toolkit}/bin/nvcc"
lacks nnhaul-standalone-cuda-on-cublas "needs cuBLAS"
# A toolkit without cuBLAS and the pip nvidia-* packages': the rule the
# NNTile tree reads is read here too, and the kind links theirs.
pip_engine="${work}/pip-for-the-engine"
mkdir -p "${pip_engine}/lib" "${pip_engine}/include"
: > "${pip_engine}/lib/libcublas.so.12"
: > "${pip_engine}/lib/libcublasLt.so.12"
: > "${pip_engine}/include/cublas_v2.h"
ok nnhaul-standalone-cuda-on-pip-cublas \
    "NNTile option NNTILE_CUDA_FROM_PIP: ON (AUTO)" \
    "CUDA::cublas -> ${pip_engine}/lib/libcublas.so.12 (pip nvidia)" -- \
    "-DCMAKE_PROJECT_INCLUDE=${work}/no-language.cmake" -DNNHAUL_ENABLE_CUDA=ON \
    "-DCUDAToolkit_ROOT=${toolkit}-no-cublas" \
    "-DCMAKE_CUDA_COMPILER=${toolkit}-no-cublas/bin/nvcc" \
    "-DNVIDIA_CUBLAS_LIBRARY_PATH=${pip_engine}" \
    "-DNVIDIA_CUBLAS_INCLUDE_PATH=${pip_engine}/include"
lacks nnhaul-standalone-cuda-on-pip-cublas "needs cuBLAS"
# CUDA at AUTO follows the machine: ON with a CUDA compiler, else OFF. (The
# compiler brings its toolkit, a machine's fact: NNTILE_OPTIONS_TEST_CUDA_
# CMAKE_ARGS gives the rest of it.)
if command -v nvcc > /dev/null 2>&1; then
    cuda_auto="ON (AUTO)"
else
    cuda_auto="OFF (AUTO: needs a CUDA compiler"
fi
ok nnhaul-standalone-cuda-auto "NNTile option NNHAUL_ENABLE_CUDA: ${cuda_auto}" -- \
    ${extra} ${cuda_extra}

# ---- the real tree: nnhaul as a subproject of another project ----------------
# A tiny enclosing project adds the directory and links the target from a
# library of its own. At AUTO the directory adds no suite, no install rule
# and no example planner to that build, and its CUDA kind follows the
# enclosing project's languages.
#
# enclosing_project <dir> <languages> [<a source compiled by nvcc>]: an
#   enclosing project that adds the nnhaul directory and links the target
#   from a library of its own. The source compiled by nvcc is there so that
#   the architecture list a configure resolved is in its compile commands.
enclosing_project() {
    mkdir -p "$1"
    cat > "$1/consumer.cc" <<'CONSUMER'
#include <nnhaul/nnhaul.hh>
extern "C" int nntile_options_consumer(void) { return 0; }
CONSUMER
    if [ -n "${3:-}" ]; then
        cp "${work}/consumer.cu" "$1/consumer.cu"
    fi
    cat > "$1/CMakeLists.txt" <<PROJECT
cmake_minimum_required(VERSION 3.18)
project(nntile_options_enclosing LANGUAGES $2)
add_subdirectory("${root}/nnhaul" nnhaul)
add_library(consumer SHARED consumer.cc ${3:-})
target_link_libraries(consumer PRIVATE nnhaul::nnhaul)
PROJECT
}

cat > "${work}/consumer.cu" <<'CU'
// Compiled by nvcc, so that the configure's architecture list is in the
// compile commands.
int nntile_options_consumer_cuda(void) { return 0; }
CU
enclosing="${work}/enclosing"
enclosing_project "${enclosing}" CXX

# builds <name> <a|so>: the library and the consumer of the configure
#   <name> build, into a libnnhaul.<a|so>.
builds() {
    count=$((count + 1))
    dir="${work}/$1"
    status=0
    cmake --build "${dir}" --target nnhaul consumer --parallel \
        > "${dir}.build.log" 2>&1 || status=$?
    if [ "${status}" -eq 0 ] && [ -e "${dir}/nnhaul/libnnhaul.$2" ]; then
        echo "ok: $1 builds libnnhaul.$2"
    else
        echo "FAILED: $1 does not build libnnhaul.$2" >&2
        cat "${dir}.build.log" >&2
        failed=$((failed + 1))
    fi
}

# installs <name> <yes|no>: whether the configure <name> installs the nnhaul
#   package once built.
installs() {
    count=$((count + 1))
    prefix="${work}/$1-prefix"
    status=0
    cmake --install "${work}/$1" --prefix "${prefix}" \
        > "${work}/$1.install.log" 2>&1 || status=$?
    got=no
    if [ "${status}" -eq 0 ] && [ -n "$(find "${prefix}" -name nnhaulConfig.cmake 2> /dev/null)" ]; then
        got=yes
    fi
    if [ "${got}" = "$2" ]; then
        echo "ok: $1 installs the package: $2"
    else
        echo "FAILED: $1 installs the package: ${got}, expected $2" >&2
        cat "${work}/$1.install.log" >&2
        failed=$((failed + 1))
    fi
}

source=${enclosing}
ok nnhaul-subproject \
    "NNTile option NNHAUL_ENABLE_CUDA: OFF (AUTO: needs a CUDA compiler (nvcc): looked for where the directory is configured on its own" \
    "NNTile option NNHAUL_BUILD_TESTS: OFF (AUTO: a subproject builds them only when asked for" \
    "NNTile option NNHAUL_INSTALL: OFF (AUTO: a subproject installs it only when asked for" \
    "NNTile option NNHAUL_BUILD_EXAMPLES: OFF (AUTO: a subproject builds it only when asked for" --
has_target nnhaul-subproject nnhaul_example_greedy_planner no
has_target nnhaul-subproject consumer yes
builds nnhaul-subproject a
installs nnhaul-subproject no
ok nnhaul-subproject-given-on \
    "NNTile option NNHAUL_BUILD_TESTS: ON (given)" \
    "NNTile option NNHAUL_INSTALL: ON (given)" \
    "NNTile option NNHAUL_BUILD_EXAMPLES: ON (given)" -- \
    -DNNHAUL_BUILD_TESTS=ON -DNNHAUL_INSTALL=ON -DNNHAUL_BUILD_EXAMPLES=ON \
    -DNNHAUL_LIBRARY_TYPE=SHARED
has_target nnhaul-subproject-given-on nnhaul_example_greedy_planner yes
builds nnhaul-subproject-given-on so
installs nnhaul-subproject-given-on yes
fail nnhaul-subproject-cuda-on-no-compiler \
    "NNHAUL_ENABLE_CUDA is ON and cannot be built" \
    "NNHAUL_ENABLE_CUDA needs a CUDA compiler (nvcc): looked for where the directory is configured on its own, or where the option is ON" -- \
    -DNNHAUL_ENABLE_CUDA=ON -DCMAKE_CUDA_COMPILER=NOTFOUND
# The kind follows an enclosing project that enabled the CUDA language. The
# architecture list is the enclosing project's.
if command -v nvcc > /dev/null 2>&1; then
    # Given ON by an enclosing project that enabled no CUDA language: the
    # language is enabled here, with this directory's architecture list and
    # not one taken from the compiler or the machine: the suite's CUDA
    # sources are compiled for 75 alone. (The suite is the only CUDA source
    # there is: CMake reads a language's settings from the directory that
    # enabled it, so the enclosing project's own would not compile.)
    enclosing_project "${work}/enclosing-cuda-on" CXX
    source=${work}/enclosing-cuda-on
    ok nnhaul-subproject-cuda-on-no-language \
        "NNTile option NNHAUL_ENABLE_CUDA: ON (given)" \
        "NNTile option CMAKE_CUDA_ARCHITECTURES: 75 (AUTO: the one the engine's suites are built for)" -- \
        -DNNHAUL_ENABLE_CUDA=ON -DNNHAUL_BUILD_TESTS=ON \
        -DCMAKE_EXPORT_COMPILE_COMMANDS=ON ${extra} ${cuda_extra}
    cache_has nnhaul-subproject-cuda-on-no-language \
        "CMAKE_CUDA_ARCHITECTURES:STRING=AUTO" yes
    compiles_only_for nnhaul-subproject-cuda-on-no-language 75 yes
    # The kind follows an enclosing project that enabled the CUDA language
    # with a list of its own: the directory declares none.
    enclosing_project "${work}/enclosing-cuda" "CUDA CXX" consumer.cu
    source=${work}/enclosing-cuda
    ok nnhaul-subproject-cuda-language "NNTile option NNHAUL_ENABLE_CUDA: ON (AUTO)" \
        "NNTile option NNHAUL_BUILD_TESTS: OFF (AUTO: a subproject builds them only when asked for" -- \
        -DCMAKE_CUDA_ARCHITECTURES=75 -DCMAKE_EXPORT_COMPILE_COMMANDS=ON ${extra} ${cuda_extra}
    compiles_only_for nnhaul-subproject-cuda-language 75 yes
fi
# The kind given ON by the enclosing project, and nothing that would be
# built with it: each remedy of the stop names who gives the value it
# would change. (The compiler is the machine's.)
if command -v nvcc > /dev/null 2>&1; then
    enclosing_kind_on() { # <name> <the lines after the three switches>
        mkdir -p "${work}/$1"
        cat > "${work}/$1/CMakeLists.txt" <<EOF
cmake_minimum_required(VERSION 3.24)
project(nntile_options_enclosing LANGUAGES CXX C)
set(NNTILE_ENABLE_CUDA ON)
set(BUILD_LIBTORCH_NNTILE OFF)
set(BUILD_TORCH_NNTILE OFF)
$2
add_subdirectory("${root}" nntile)
EOF
        source="${work}/$1"
    }
    enclosing_kind_on enclosing-kind-on-nothing-built 'set(BUILD_TESTING OFF)
set(BUILD_LIBNNTILE OFF)'
    fail enclosing-kind-on-nothing-built \
        "NNTILE_ENABLE_CUDA is ON and nothing would be built with the device kind" \
        "Have the enclosing project give BUILD_LIBNNTILE=ON, or have the enclosing project give NNTILE_ENABLE_CUDA=OFF" -- \
        ${extra} ${cuda_extra}
    lacks enclosing-kind-on-nothing-built "Pass -DBUILD_LIBNNTILE=ON"
    # The library OFF given with -D, the kind ON by the enclosing project.
    enclosing_kind_on enclosing-kind-on-library-given-off 'set(BUILD_TESTING OFF)'
    fail enclosing-kind-on-library-given-off \
        "NNTILE_ENABLE_CUDA is ON and nothing would be built with the device kind" \
        "Pass -DBUILD_LIBNNTILE=ON, or have the enclosing project give NNTILE_ENABLE_CUDA=OFF" -- \
        ${extra} ${cuda_extra} -DBUILD_LIBNNTILE=OFF
    # The kind given ON by the enclosing project where the toolkit has no
    # cuBLAS: the refusal's remedy names who gives the kind's value.
    enclosing_kind_on enclosing-cuda-on-no-cublas ''
    fail enclosing-cuda-on-no-cublas \
        "The CUDA device kind needs cuBLAS, and none was found" \
        "Have the enclosing project give NNTILE_ENABLE_CUDA=OFF for a build without the kind." -- \
        "-DCUDAToolkit_ROOT=${toolkit}-no-cublas"
    lacks enclosing-cuda-on-no-cublas "Pass -DNNTILE_ENABLE_CUDA=OFF"
    # The pip option at AUTO by the enclosing project, the environment
    # asking for it and no cuBLAS under any path: the refusal's remedy
    # names who gives its value. (No pip path is passed.)
    enclosing_kind_on enclosing-pip-asked-by-environment 'set(NNTILE_CUDA_FROM_PIP AUTO)
set(BUILD_TESTING OFF)'
    CHECK_ENV="env NNTILE_CUDA_FROM_PIP=1"
    fail enclosing-pip-asked-by-environment \
        "NNTILE_CUDA_FROM_PIP=1 is in the environment and cannot be honoured" \
        "have the enclosing project give NNTILE_CUDA_FROM_PIP=OFF." -- \
        ${extra}
    lacks enclosing-pip-asked-by-environment "pass -DNNTILE_CUDA_FROM_PIP=OFF"
    CHECK_ENV=
fi

echo "build options: $((count - failed)) of ${count} scenarios passed"
if ! command -v nvcc > /dev/null 2>&1; then
    echo "build options: the scenarios that need nvcc on the PATH were not run"
fi
[ "${failed}" -eq 0 ]
