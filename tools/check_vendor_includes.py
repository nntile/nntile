#!/usr/bin/env python3
# @copyright (c) 2022-present Skolkovo Institute of Science and Technology
#                              (Skoltech), Russia. All rights reserved.
#                 2023-2026    Artificial Intelligence Research Institute
#                              (AIRI), Russia. All rights reserved.
#
# NNTile is software framework for fast training of big neural networks on
# distributed-memory heterogeneous systems with GPU acceleration.
#
# @file tools/check_vendor_includes.py
# Enforce the vendor-include allowlist: only the CUDA code of the tree
# includes vendor headers.
#
# @version 2.0.0

"""Only the CUDA code of the tree reaches a vendor (CUDA) header.

A vendor header is one whose include path starts with one of the CUDA
toolkit's header families (``VENDOR_PREFIXES`` below: the runtime and driver
headers ``cuda*``, the libraries ``cublas``, ``cusparse``, ``cusolver``,
``curand``, ``cufft``, the JIT compiler ``nvrtc``, the profiler ``nvtx``,
and the headers shipped beside them). The families are named by their
prefix, so the list is the common ones, not every header of the toolkit:
the build without a toolkit is what decides in the end. A file
of this tree is *exposed* when it includes a vendor header with no
``NNTILE_USE_CUDA`` conditional around that include, or when it includes an
exposed file the same way. Including an exposed file hands the includer the
vendor declarations, so every include of one counts as a vendor include
here. Headers whose vendor part sits inside a guard (``nntile/cuda.hh``,
``nntile/kernel/cuda.hh``, ``chunk_units.hh``, ...) are not exposed and
including them is free.

Each vendor include must be covered by the allowlist below:
- an ANY entry permits vendor includes anywhere in the file;
- a GUARDED entry permits them only inside an active conditional on one
  of the build's CUDA macros (``NNTILE_USE_CUDA`` in nntile,
  ``NNHAUL_CUDA_BACKEND`` in nnhaul), never in its ``#else`` branch.

Every entry must cover at least one vendor include, so an entry goes away
in the change that makes it unnecessary. Everything else in the tree
compiles without a CUDA toolkit; a vendor include outside the allowlist
is what would break that build.

Usage: check_vendor_includes.py [--list] [path ...]
With paths, those files are checked instead of the tracked ones, and stale
entries are not reported (the other files of the tree are not scanned).
"""

from __future__ import annotations

import fnmatch
import posixpath
import re
import subprocess
import sys

# The toolkit's header families, matched against the lower-cased include
# path: the runtime and driver headers, the libraries, the compiler and
# the profiler, and the headers shipped beside them (the device runtime's
# crt/ and device_*, the cooperative groups, cub and thrust).
VENDOR_PREFIXES = ("cuda", "cublas", "cusparse", "cusolver", "curand",
                   "cufft", "cucomplex", "nvrtc", "nvtx", "nvtools",
                   "cooperative_groups", "cub", "thrust", "crt/", "device_")
SOURCE_SUFFIXES = (".cc", ".hh", ".h", ".cu", ".cuh", ".cpp", ".hpp", ".c", ".in")
SKIP_PREFIXES = ("external/",)
# The macros that are defined when the build has CUDA: nntile's switch
# (nntile/defs.h) and nnhaul's ("the CUDA device kind is linked").
CUDA_MACROS = ("NNTILE_USE_CUDA", "NNHAUL_CUDA_BACKEND")
# Where the public headers of the two libraries live, for includes written
# from the library root (<nnhaul/x.hh>, "nntile/x.hh").
INCLUDE_ROOTS = {"nnhaul/": "nnhaul/include/", "nntile/": "nntile/include/"}

ANY = "anywhere"
GUARDED = "inside a CUDA guard"

# (group, mode, patterns); a pattern may contain the glob wildcards * and ?
ALLOWLIST = (
    ("backend", ANY, (
        "nnhaul/src/cuda_backend.hh",
        "nnhaul/src/cuda_*.cc",
    )),
    ("vendor headers", ANY, (
        "nnhaul/include/nnhaul/cuda.hh",
        "nntile/include/nntile/cuda.hh",
        "nntile/include/nntile/kernel/cuda.hh",
        "nntile/include/nntile/kernel/cublas.hh",
        "nntile/include/nntile/kernel/*/cuda.hh",
    )),
    # Sources that exist only for CUDA: the engine's CUDA tests (three .cu
    # suites and the .cc tests that call the vendor API or the engine's
    # vendor accessors), the nntile kernel sources, the nntile wrapper tests
    # and their harness, and the three kernel tests that include the CUDA
    # runtime directly.
    ("CUDA-only sources", ANY, (
        "nnhaul/tests/*.cu",
        "nnhaul/tests/test_cpu_gpu_copy.cc",
        "nnhaul/tests/test_cross_batch_survival.cc",
        "nnhaul/tests/test_dtd_versions.cc",
        "nnhaul/tests/test_engine_smoke.cc",
        "nnhaul/tests/test_gpu_cap.cc",
        "nnhaul/tests/test_host_pool.cc",
        "nnhaul/tests/test_pipeline_depth2.cc",
        "nnhaul/tests/test_queue_admission.cc",
        "nnhaul/tests/test_runtime_cycles.cc",
        "nnhaul/tests/test_sgemm.cc",
        "nnhaul/tests/test_trace_lanes.cc",
        "nntile/src/kernel/*.cu",
        "nntile/tests/nnhaul/*.hh",
        "nntile/tests/nnhaul/*.cc",
        "nntile/tests/kernel/chunked_ab.cc",
        "nntile/tests/kernel/chunked_ops.cc",
        "nntile/tests/kernel/gelu_chunk_benchmark.cc",
    )),
    # Files that must build without CUDA and reach vendor declarations only
    # inside their CUDA conditionals: the codelet units, the public kernel
    # headers (each includes its CUDA half inside the guard), the base
    # types (the CUDA half-precision types), the chunk helpers, the
    # engine's simulate suite (its three device-gated cases), the null
    # kind's suite (its case of a CUDA node beside a null one), and the
    # compiler seam's suite (its executed case asks the host for a device).
    ("guarded blocks", GUARDED, (
        "nntile/src/nnhaul/*.cc",
        "nntile/include/nntile/kernel/*.hh",
        "nntile/include/nntile/base_types.hh",
        "nntile/include/nntile/nnhaul/chunk_units.hh",
        "nnhaul/tests/test_simulate.cc",
        "nnhaul/tests/test_null_backend.cc",
        "nntile/tests/tile/compiler_plugin.cc",
    )),
)

DIRECTIVE = re.compile(r"^\s*#\s*(ifdef|ifndef|if|else|elif|endif)\b(.*)$")
INCLUDE = re.compile(r'^\s*#\s*include\s*([<"])([^>"]+)[>"]')

CUDA, ANTI, NEUTRAL = "cuda", "anti", "neutral"


def tracked() -> list[str]:
    return subprocess.check_output(["git", "ls-files"], text=True).split()


def code_of(line: str, in_block: bool) -> tuple[str, bool]:
    """The line without comments, and whether a block comment stays open."""
    out = []
    while in_block or "/*" in line:
        if in_block:
            end = line.find("*/")
            if end < 0:
                return "".join(out), True
            line = line[end + 2:]
            in_block = False
        else:
            start = line.find("/*")
            out.append(line[:start])
            line = line[start + 2:]
            in_block = True
    cut = line.find("//")
    if cut >= 0:
        line = line[:cut]
    out.append(line)
    return "".join(out), False


def first_branch(directive: str, rest: str) -> str:
    """How the conditional's first branch relates to the CUDA macros."""
    words = rest.split()
    if directive in ("ifdef", "ifndef") and words:
        if words[0] in CUDA_MACROS:
            return CUDA if directive == "ifdef" else ANTI
        return NEUTRAL
    if directive == "if":
        expr = re.sub(r"\s+", "", rest)
        for macro in CUDA_MACROS:
            if expr == "defined(%s)" % macro:
                return CUDA
            if expr == "!defined(%s)" % macro:
                return ANTI
    return NEUTRAL


def includes_of(path: str, known: set[str]) -> list[tuple[int, str, str | None, bool]]:
    """(line, header, resolved file, guarded) for every include of a file.

    ``resolved`` is the file of this tree the include names, or None when it
    is a toolkit or system header; ``guarded`` is true inside an active
    conditional on a CUDA macro.
    """
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            lines = handle.read().split("\n")
    except OSError:
        return []
    directory = posixpath.dirname(path)
    found = []
    stack: list[str] = []
    in_block = False
    for number, raw in enumerate(lines, 1):
        line, in_block = code_of(raw, in_block)
        directive = DIRECTIVE.match(line)
        if directive:
            kind, rest = directive.group(1), directive.group(2)
            if kind in ("ifdef", "ifndef", "if"):
                stack.append(first_branch(kind, rest))
            elif kind == "else" and stack:
                if stack[-1] == CUDA:
                    stack[-1] = ANTI
                elif stack[-1] == ANTI:
                    stack[-1] = CUDA
            elif kind == "elif" and stack:
                stack[-1] = ANTI if stack[-1] == CUDA else NEUTRAL
            elif kind == "endif" and stack:
                stack.pop()
            continue
        include = INCLUDE.match(line)
        if not include:
            continue
        header = include.group(2).strip()
        candidates = [posixpath.normpath(posixpath.join(directory, header))]
        for prefix, root in INCLUDE_ROOTS.items():
            if header.startswith(prefix):
                candidates.append(root + header)
        candidates.append(header)
        resolved = next((c for c in candidates if c in known and c != path), None)
        found.append((number, header, resolved,
                      CUDA in stack and ANTI not in stack))
    return found


class Tree:
    """The scanned files with their includes and their vendor exposure."""

    def __init__(self, paths: list[str]):
        self.paths = [p for p in paths
                      if not p.startswith(SKIP_PREFIXES)
                      and p.endswith(SOURCE_SUFFIXES)]
        self.known = set(self.paths)
        self.includes = {p: includes_of(p, self.known) for p in self.paths}
        # A file is exposed when it reaches a vendor header through
        # unguarded includes: one of its own, or one of a file it includes
        # unguarded. That is a reachability fact, so it is filled in from
        # the files that include a vendor header themselves and passed
        # back along the unguarded includes. A walk from each file would
        # answer a file on an include cycle while still inside it.
        includers: dict[str, list[str]] = {}
        exposed: set[str] = set()
        for path in self.paths:
            for _number, header, resolved, guarded in self.includes[path]:
                if guarded:
                    continue
                if header.lower().startswith(VENDOR_PREFIXES):
                    exposed.add(path)
                elif resolved is not None:
                    includers.setdefault(resolved, []).append(path)
        pending = list(exposed)
        while pending:
            for includer in includers.get(pending.pop(), ()):
                if includer not in exposed:
                    exposed.add(includer)
                    pending.append(includer)
        self._exposed = exposed

    def exposed(self, path: str) -> bool:
        return path in self._exposed


def entry_for(path: str) -> tuple[str, str, str] | None:
    for group, mode, patterns in ALLOWLIST:
        for pattern in patterns:
            if fnmatch.fnmatchcase(path, pattern):
                return group, mode, pattern
    return None


def vendor_includes(tree: Tree, path: str):
    """(line, header, why, guarded) for every vendor include of a file."""
    for number, header, resolved, guarded in tree.includes[path]:
        if header.lower().startswith(VENDOR_PREFIXES):
            yield number, header, f"{header} (a vendor header)", guarded
        elif resolved is not None and tree.exposed(resolved):
            yield (number, header,
                   f"{header} -> {resolved}, which reaches a vendor header "
                   "without a guard", guarded)


def scan(tree: Tree, whole_tree: bool) -> tuple[list[str], dict[str, int], int]:
    """The violations, the vendor includes per allowlist entry, and their
    number. Stale entries are reported for a whole-tree scan only."""
    errors = []
    covered: dict[str, int] = {}
    total = 0
    for path in tree.paths:
        entry = entry_for(path)
        for number, _header, why, guarded in vendor_includes(tree, path):
            total += 1
            if entry is None:
                errors.append(
                    f"vendor include outside the allowlist: {path}:{number}: {why}")
            elif entry[1] == GUARDED and not guarded:
                errors.append(
                    f"vendor include outside a CUDA guard "
                    f"({' or '.join(CUDA_MACROS)}): "
                    f"{path}:{number}: {why} (entry: {entry[0]})")
            else:
                key = f"{entry[0]}: {entry[2]}"
                covered[key] = covered.get(key, 0) + 1
    if not whole_tree:
        return errors, covered, total
    for group, _mode, patterns in ALLOWLIST:
        for pattern in patterns:
            if f"{group}: {pattern}" not in covered:
                errors.append(
                    "stale allowlist entry covers no vendor include: "
                    f"{group}: {pattern}")
    return errors, covered, total


def listing(tree: Tree) -> None:
    for path in tree.paths:
        for number, _header, why, guarded in vendor_includes(tree, path):
            entry = entry_for(path)
            where = entry[0] if entry else "NOT IN THE ALLOWLIST"
            print(f"{path}:{number}: {why} "
                  f"[{'guarded' if guarded else 'unguarded'}] -> {where}")


def main(argv: list[str]) -> int:
    if argv and argv[0] == "--list":
        listing(Tree(argv[1:] or tracked()))
        return 0
    tree = Tree(argv or tracked())
    errors, covered, total = scan(tree, whole_tree=not argv)
    if errors:
        for error in errors:
            print(error, file=sys.stderr)
        return 1
    groups: dict[str, int] = {}
    for name, count in covered.items():
        group = name.split(":")[0]
        groups[group] = groups.get(group, 0) + count
    summary = ", ".join(f"{name} {count}" for name, count in sorted(groups.items()))
    print(f"vendor includes: {total}, all inside the allowlist ({summary})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
