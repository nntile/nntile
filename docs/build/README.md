<!--
 @copyright (c) 2022-present Skolkovo Institute of Science and Technology
                              (Skoltech), Russia. All rights reserved.
                2023-2026    Artificial Intelligence Research Institute
                              (AIRI), Russia. All rights reserved.

 NNTile is software framework for fast training of big neural networks on
 distributed-memory heterogeneous systems with GPU acceleration.

 @file docs/build/README.md
 @version 2.0.0
-->

# Building NNTile 2.0

NNTile 2.0 is NNHaul-only and chunked-only: CUDA is the one device kind
that executes. There is no product that executes on a CPU, and no macOS
product. The tree builds without a CUDA toolkit in two shapes: the core
(see *Core build*), which plans, checks and simulates, and the simulation
wheel built over it.

## Requirements

- CMake >= 3.24, Ninja, a C++17 compiler
- CUDA toolkit with `nvcc` and cuBLAS (not for the core build or the
  simulation wheel)
- LibTorch (PyTorch) when building `torch_nntile`: a CUDA build for the
  CUDA wheel, a CPU build for the simulation wheel
- Python 3.12 for the wheel

## Product build

```bash
TORCH_PREFIX=$(python3 -c 'import torch; print(torch.utils.cmake_prefix_path)')
cmake --preset nnhaul -DCMAKE_PREFIX_PATH="$TORCH_PREFIX"
cmake --build --preset nnhaul -j
```

This produces `libnnhaul.so`, `libnntile.so`, `libtorch_nntile.so`, and a
local `torch_nntile-2.0.0` wheel under `build-nnhaul/wheelhouse`.

The `nnhaul` preset asks for the whole product. A machine that cannot
build one part of it stops the configure and says which part and why
(*Build options*, below).

## Build options

Every build option of the tree is one cache entry whose default is `AUTO`.
A switch resolves to `ON` or `OFF`. A parameter resolves to a value: a
path, a version, a list.

### The switches

| Option | What it builds | `AUTO` builds it when |
|---|---|---|
| `BUILD_SHARED_LIBS` | the libraries shared (the tree has no static build) | always |
| `BUILD_LIBNNTILE` | `libnntile` | always, and never where `NNTILE_PREFIX` is asked for: the installed one is linked |
| `BUILD_TESTING` | the test trees of the components that are built | over the `libnntile` of this tree or over an installed one; with neither, never |
| `NNTILE_ENABLE_CUDA` | the CUDA device kind and the CUDA kernels | a CUDA compiler is found, and an installed `libnntile` (if one is linked, see *Tests-only build*) has the kind |
| `BUILD_LIBTORCH_NNTILE` | `libtorch_nntile` | `libnntile` is built here or installed, LibTorch is found, and `TORCH_NNTILE_PREFIX` is not asked for |
| `BUILD_TORCH_NNTILE` | the `torch_nntile` extension and wheel | `libtorch_nntile` is built here or installed, and LibTorch and Python 3 are found; an installed `libtorch_nntile` is linked only over an installed `libnntile` (*Libnntile only*) |
| `TORCH_NNTILE_WHEEL_REPAIR` | the wheel with its libraries bundled (`auditwheel`) | never: ask with `ON` |
| `BUILD_COVERAGE` | the code coverage report | never: ask with `ON` |
| `NNTILE_CUDA_FROM_PIP` | cuBLAS, and cudart where its path is given, from the pip `nvidia-*` packages (an option only where the device kind is built) | `NVIDIA_CUBLAS_LIBRARY_PATH` names a directory that holds `libcublas.so.12`; nothing outside that directory is looked at. The environment's `NNTILE_CUDA_FROM_PIP=1` (a spelling a switch takes for true: 1, ON, YES, TRUE or Y, in any case) asks for it, and stops the configure where that path holds none |
| `JSON_Install` | the fetched `nlohmann_json` installed with NNTile (an option only where the library is fetched) | always; `OFF` cannot be honoured and stops the configure |

### The parameters

A parameter is *asked for* where it is given with a value that is neither
empty nor `AUTO` (on the command line, or by an enclosing project:
`nntile_set_option`, or a variable left in scope before
`add_subdirectory`), or where, at `AUTO`, its environment variable names
a value.
A parameter given empty has nothing: an empty `NNHAUL_ROOT` is the in-tree
engine whatever the environment says, an empty prefix no installed library,
an empty pip path no pip package.
Nothing is no value of the others: a chunk class size, a library type, a
wheel version, a wheel directory, a Catch2 tag or an architecture list
given empty is refused.

| Option | What it is | `AUTO` is |
|---|---|---|
| `NNTILE_PREFIX` | the prefix of an installed `libnntile`, linked instead of the one this tree builds | the environment's where it is set; else the prefix of the installed `libnntile` that was found, looked for only where the library is not built here (`BUILD_LIBNNTILE=OFF`); else nothing |
| `TORCH_NNTILE_PREFIX` | the prefix of an installed `libtorch_nntile`, likewise | the environment's; else the prefix of the installed one that was found, looked for only where the bridge is not built here (`BUILD_LIBTORCH_NNTILE=OFF`), the wheel may be built and LibTorch is found; else nothing |
| `CMAKE_CUDA_ARCHITECTURES` | the architectures the device kind and the CUDA kernels are compiled for | `70;75;80;86;89;90` where this tree enables the CUDA language (the engine's suites alone, `cmake -S nnhaul`: `75`) |
| `NNHAUL_ROOT` | a build directory or an install prefix of an NNHaul outside the tree | the environment's where it is set; else nothing: the in-tree engine |
| `NVIDIA_CUBLAS_LIBRARY_PATH`, `NVIDIA_CUBLAS_INCLUDE_PATH`, `NVIDIA_CUDA_RUNTIME_LIBRARY_PATH`, `NVIDIA_CUDA_RUNTIME_INCLUDE_PATH` | where the pip `nvidia-cublas-cu12` and `nvidia-cuda-runtime-cu12` packages are (options only where the device kind is built) | the environment variable of the name where it is set (`torch_nntile/tools/setup_torch_cuda_env.sh` sets them); else nothing |
| `TORCH_NNTILE_WHEEL_VERSION` | the version of the wheel (an option only where the wheel is built) | `2.0.0` with the CUDA device kind, `2.0.0+sim` without it |
| `TORCH_NNTILE_WHEELHOUSE` | the directory the wheel is written to (likewise) | `wheelhouse/` in the build directory |
| `NNHAUL_LIBRARY_TYPE` | the engine's library: `STATIC` or `SHARED` (an option only where the engine is built in this tree) | `STATIC`; the NNTile tree gives `SHARED` |
| `NNHAUL_DEFAULT_CHUNK_SIZE_MB` | the default chunk class size in MiB, a power of two (likewise) | 4, the engine's own default |
| `NNTILE_CATCH2_GIT_TAG` | the Catch2 tag, where none is installed and the tree fetches it | `v3.11.0`, the tree's pin |

### What each value means

- **`AUTO`** deduces the value: a switch from the options resolved before
  it and from what the machine has, a parameter by the rule in its row.
  The configure prints one line per option that says the value and, where
  it is not simply `AUTO`, which and why. A switch is `ON` when everything
  it needs is there and `OFF` otherwise. A need that is there but unfit
  for the tree stops the configure instead of turning the option off: a
  CUDA compiler whose toolkit is older than 12.0, or has no cuBLAS, in
  this tree (`nnhaul/` on its own takes its compiler's toolkit and asks
  no version of it, and reads the pip rule as this tree does, with CMake
  3.24 and newer: the sandbox image's toolkit has no cuBLAS, and its pip
  packages have). A pip
  path that holds no cuBLAS is a need not there:
  `NNTILE_CUDA_FROM_PIP` is `OFF` and its line says so, and the toolkit's
  cuBLAS is linked where the toolkit has one. So does a plain configure
  print its lines on a machine with the toolkit and without LibTorch:

  ```
  -- NNTile option NNHAUL_ROOT: "" (AUTO: not in the environment: the in-tree engine)
  -- NNTile option NNTILE_PREFIX: "" (AUTO: none: libnntile is built in this tree)
  -- NNTile option BUILD_LIBNNTILE: ON (AUTO)
  -- NNTile option NNTILE_ENABLE_CUDA: ON (AUTO)
  -- NNTile option CMAKE_CUDA_ARCHITECTURES: 70;75;80;86;89;90 (AUTO: the list the tree builds for)
  -- NNTile option NVIDIA_CUBLAS_LIBRARY_PATH: "" (AUTO: not in the environment)
  -- NNTile option NNTILE_CUDA_FROM_PIP: OFF (AUTO: needs libcublas.so.12 under NVIDIA_CUBLAS_LIBRARY_PATH, which at AUTO is the environment's where it is set (torch_nntile/tools/setup_torch_cuda_env.sh sets it))
  -- NNTile option TORCH_NNTILE_PREFIX: "" (AUTO: none: LibTorch was not found, so none was looked for)
  -- NNTile option BUILD_LIBTORCH_NNTILE: OFF (AUTO: needs LibTorch)
  -- NNTile option BUILD_TORCH_NNTILE: OFF (AUTO: needs a libtorch_nntile: built in this tree (BUILD_LIBTORCH_NNTILE) or installed (TORCH_NNTILE_PREFIX, NNTILE_PREFIX or CMAKE_PREFIX_PATH); LibTorch: the extension compiles against it)
  ```

  The lines of `BUILD_SHARED_LIBS`, `BUILD_TESTING`, `BUILD_COVERAGE`,
  `TORCH_NNTILE_WHEEL_REPAIR`, `NNTILE_CATCH2_GIT_TAG`, `JSON_Install` and
  of the embedded `nnhaul`'s options, and of the three pip paths this one
  stands for, are left out.

- **`ON`, or a value,** is the user's: the switch is built, the parameter
  takes the value. A switch with a need missing stops the configure, and
  so does a value the configure cannot use: a prefix with no package under
  it or with a package that stopped at a dependency it did not find (the
  bridge's only where LibTorch is found, its package needing it), an
  engine root that is no directory, a chunk size that is no power of two,
  a wheel version, a wheel directory, a Catch2 tag or an architecture
  list that is nothing, a library type that is neither `STATIC` nor
  `SHARED`. The message names the option, what it needs or what is
  wrong with the value, and how to mend it: with `-D` on the command
  line, or, where an enclosing project gives the value, by that project,
  whose variable is read before the cache entry, so that no `-D` changes
  it (the stops at the end of the configure say the same). A value `AUTO`
  took from the environment is examined the same way (CMake prints the
  file and the line of the configure that stopped, here elided):

  ```
  CMake Error:
    NNTile option NNTILE_PREFIX is '/nowhere' (AUTO: the environment's) and
    cannot be used: no nntile package config (nntileConfig.cmake) is under
    it.

      Pass the prefix libnntile was installed to, or -DNNTILE_PREFIX=AUTO.
  ```

- **`OFF`** is honoured whatever the machine has. The options left at
  `AUTO` that need it follow it to `OFF`, and their lines say so.

Nothing is forced over a value given: `-DBUILD_LIBTORCH_NNTILE=OFF` is
`OFF` (an older tree turned the bridge back on for the wheel), and an
environment variable is written into no option's cache entry.
`-DBUILD_SHARED_LIBS=OFF` cannot be honoured in this tree and stops the
configure. A configure that would build nothing is refused as well, and
so is one that asks for the device kind and builds nothing that has it.

A prefix asked for is what this tree links: `BUILD_LIBNNTILE` and
`BUILD_LIBTORCH_NNTILE` at `AUTO` each follow the prefix asked for of its
own to `OFF`, and the prefix of the library is on `CMAKE_PREFIX_PATH`
from the moment the installed library is looked for, so that what the
package depends on (`nnhaul`, `nlohmann_json`) is found
under it too. (The bridge's line says what is true where no installed
bridge is looked for, the wheel being `OFF` or LibTorch not found: none
is linked.) As under any prefix there, every later search of the
configure looks under it as well. Given `ON`, the library is built here
all the same, no installed one is looked for, and the prefix is a hint
for what else is installed under it. An `NNHAUL_ROOT` asked for is on
`CMAKE_PREFIX_PATH` as well, from before an installed `libnntile` is
looked for: its package finds the engine it depends on under it.

A build directory configured by an older tree holds each switch as an
`ON` or `OFF` entry (that tree wrote its default into it); it is read as
given, and `-D<option>=AUTO` returns it to the default. The entries that
tree wrote for the parameters are read as given too: an empty
`NNHAUL_ROOT` is the in-tree engine, an empty `NNTILE_PREFIX` or
`TORCH_NNTILE_PREFIX` no installed library (this tree's is built), and a
cached wheel version is the version. The three `INTERNAL` entries it
wrote for the embedded engine's switches go, as its own. So a fresh build
directory on a machine without LibTorch needs no `OFF` flag to get
`libnntile` and its tests, and a wrong `NNTILE_PREFIX` is named instead of
yielding an empty build. In a directory of an older tree the bridge's and
the wheel's entries are `ON` (that tree's default), and stop the
configure on a machine without LibTorch: `-DBUILD_LIBTORCH_NNTILE=AUTO`
and `-DBUILD_TORCH_NNTILE=AUTO` return them to the default.

`AUTO` is the default of a plain configure. A build that is a product
asks for what it is: the `nnhaul` preset and the GPU workflows pass `ON`
for each switch the product needs, so one that loses a need stops the
configure instead of building something else. The CUDA build that finds
no compiler is not built without the device kind, and the CUDA wheel is
never made without it. The GPU gate checks what it built as well: its
build step refuses a library that names no CUDA library. A plain
configure on a machine without a CUDA toolkit builds without the device
kind instead, and its wheel is named `2.0.0+sim` (*Wheel*).

The switches of the embedded `nnhaul/` are not options of this tree: its
test suites follow `BUILD_TESTING`, its example planner is never built
there, its package is installed with `libnntile`, and its CUDA kind follows
`NNTILE_ENABLE_CUDA`. A cache entry named `NNHAUL_BUILD_TESTS`,
`NNHAUL_BUILD_EXAMPLES` or `NNHAUL_ENABLE_CUDA` is not read; where it says
otherwise, a warning says so. `NNHAUL_INSTALL=OFF` cannot be honoured in
this tree and stops the configure, given on the command line or by an
enclosing project. Where the engine is built in this tree,
`NNHAUL_LIBRARY_TYPE` and `NNHAUL_DEFAULT_CHUNK_SIZE_MB` are the user's:
the tree gives the type, `SHARED`, and a `STATIC` given either way stops
the configure. With an engine outside the tree (`NNHAUL_ROOT` given) they
are no options of the configure: that engine is taken as it was built.

Configured on its own (`cmake -S nnhaul`), the directory has four
switches of its own with the same three values, `NNHAUL_ENABLE_CUDA`,
`NNHAUL_BUILD_TESTS`, `NNHAUL_INSTALL` and `NNHAUL_BUILD_EXAMPLES`, and
three parameters: `NNHAUL_LIBRARY_TYPE` and
`NNHAUL_DEFAULT_CHUNK_SIZE_MB` as above, and `CMAKE_CUDA_ARCHITECTURES`,
where it enables the CUDA language. Where it builds the CUDA kind (with
CMake 3.24 and newer) it has the pip rule's options too, the four
`NVIDIA_*` paths and `NNTILE_CUDA_FROM_PIP`, as above: the sandbox image,
whose toolkit has no cuBLAS, builds the kind from its pip packages.
Added to another project
(`add_subdirectory(nnhaul)`), at `AUTO` it adds no test suite, no install
rule and no example planner to that project's build, and the CUDA kind
only where the project enabled the CUDA language
([nnhaul/README.md](../../nnhaul/README.md)).

`tools/test_cmake_options.sh` runs the scenarios of the rule, and runs
every configure that succeeds a second time: `cmake/tests/options` is the
NNTile configure under facts of its own, the CUDA toolkit among them,
`cmake/tests/pip-cuda` the pip CUDA rule, and the real tree is configured
for what only the real tree shows. The invariants job runs it on every
pull request to `main` or `nntile-2.0`, and on every push to them.

## Core build (no CUDA toolkit)

```bash
cmake --preset core
cmake --build --preset core -j
ctest --preset core
```

The `core` preset sets `NNTILE_ENABLE_CUDA=OFF` and the bridge and the
wheel to `OFF`, and builds no torch
product: `libnnhaul` and `libnntile` with no CUDA library, and the test tree. Such a build plans,
checks and simulates: no device kind is linked, until one is registered
or loaded. `ctest --preset core` runs the tier0 and tier1 suites, the
tests that need no device.

## Simulation wheel (no CUDA toolkit)

The torch products over the core, against CPU-only torch: the same
`torch_nntile` package, as the wheel `torch_nntile-2.0.0+sim`. It replays a
workload from a cost profile and executes nothing.

```bash
TORCH_PREFIX=$(python3 -c 'import torch; print(torch.utils.cmake_prefix_path)')
cmake -S . -B build-sim -GNinja -DNNTILE_ENABLE_CUDA=OFF \
  -DCMAKE_PREFIX_PATH="$TORCH_PREFIX"
cmake --build build-sim -j --target torch_nntile_wheel
```

The wheel's version is the tree's where none is given (see *Wheel*):
`2.0.0+sim` for a build without the device kind.

The wheel workflow builds it on a hosted runner with
`NNTILE_WHEEL_VARIANT=sim` (`torch_nntile/tools/build_wheel_deps.sh`) and
tests it there with `torch_nntile/tools/test_wheel.sh`. Like the local
CUDA wheel below, the local one is not self-contained.

## Libnntile only

```bash
cmake -S . -B build -GNinja -DBUILD_LIBTORCH_NNTILE=OFF -DBUILD_TORCH_NNTILE=OFF
cmake --build build -j
```

The wheel needs `libtorch_nntile`: at `AUTO` it follows the bridge to
`OFF` where no installed `libtorch_nntile` is found. An installed
`libtorch_nntile` is linked only over an installed `libnntile`: it was
built against the one beside it. Where the library would be built in this
tree, as in this recipe, the configure stops and names the three
remedies: `-DNNTILE_PREFIX=<the same prefix>` links the library from
there too (`-DBUILD_LIBNNTILE=AUTO` beside it where that was given
`ON`), `-DBUILD_LIBTORCH_NNTILE=ON` builds the bridge here, and
`-DBUILD_TORCH_NNTILE=OFF` builds no wheel. The recipe takes the third:
the second flag builds no wheel on any machine, so a `libtorch_nntile`
installed anywhere is not looked for. (An older tree built that
combination, the installed bridge over the library built here.
`-DBUILD_TORCH_NNTILE=ON` with the bridge `OFF` is honoured over an
installed library against an installed `libtorch_nntile` package, found
wherever LibTorch is, and stops the configure when there is none:
`-DTORCH_NNTILE_PREFIX=<prefix>` names where one is.)

## Tests

```bash
cmake -S . -B build -GNinja -DBUILD_TESTING=ON \
  -DBUILD_LIBTORCH_NNTILE=OFF -DBUILD_TORCH_NNTILE=OFF
cmake --build build -j
NNHAUL_CHUNK_SIZE_MB=1 sh tools/run_chunked_suite.sh build
NNHAUL_CHUNK_SIZE_MB=2 sh tools/run_chunked_suite.sh build
```

Both the engine and nntile groups run at the requested chunk class; the
memory caps apply only to the nntile group.

## Tests-only build against an installed prefix

```bash
cmake -S . -B build-tests -GNinja -DBUILD_TESTING=ON \
  -DBUILD_LIBNNTILE=OFF -DBUILD_LIBTORCH_NNTILE=OFF -DBUILD_TORCH_NNTILE=OFF \
  -DCMAKE_PREFIX_PATH=/path/to/nntile/install
cmake --build build-tests -j
ctest --test-dir build-tests
```

The test tree links the installed `libnntile`, and at `AUTO` the CUDA kind
follows the installed library's: one built without CUDA gets its tests
built without CUDA too, on a machine that has a toolkit.

`-DNNTILE_PREFIX=/path/to/nntile/install` names the prefix instead of
the recipe's putting it on `CMAKE_PREFIX_PATH` (the tree puts a prefix
asked for there itself, as above), and it is looked for under it alone.
With
`BUILD_LIBNNTILE` left at `AUTO`, the prefix is what is linked and the
library is not built in this tree: the recipe is then
`cmake -S . -B build-tests -GNinja -DBUILD_TESTING=ON \
  -DBUILD_LIBTORCH_NNTILE=OFF -DBUILD_TORCH_NNTILE=OFF \
  -DNNTILE_PREFIX=/path/to/nntile/install`.

## Wheel

`cmake --build build-nnhaul` builds a local wheel. Its version is the
tree's at `AUTO`: `2.0.0` in a build with the CUDA device kind, and
`2.0.0+sim` in one without it, which executes nothing and is not to pass
for the product. A version given (`-DTORCH_NNTILE_WHEEL_VERSION=<version>`)
is the user's: one that names the other build is warned of at the
configure, with the `-DTORCH_NNTILE_WHEEL_VERSION=AUTO` that returns it
to the tree's, and the wheel's build refuses it. The wheel is written to
`wheelhouse/` in the build directory, or to `TORCH_NNTILE_WHEELHOUSE`
where that is given. By default the wheel is not self-contained: keep the
build-tree libraries on `LD_LIBRARY_PATH`, or build with
`-DTORCH_NNTILE_WHEEL_REPAIR=ON` to bundle them (requires `auditwheel`).

## Docker

```bash
docker build -t nntile:2.0 .
docker run --gpus all -it --rm nntile:2.0
```

The image ships the toolchain and Python environment but does not build
NNTile; mount the repository and configure inside it, for example
`docker run --gpus all -v "$PWD":/workspace/nntile -w /workspace/nntile ...`
followed by the usual `cmake -S . -B build ...`.
