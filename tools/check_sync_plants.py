#!/usr/bin/env python3
# @copyright (c) 2026-present Skolkovo Institute of Science and Technology
#                              (Skoltech), Russia. All rights reserved.
#
# NNTile is software framework for fast training of big neural networks on
# distributed-memory heterogeneous systems with GPU acceleration.
#
# @file tools/check_sync_plants.py
# A synchronous plant of device memory is made only through a helper
# that joins the legacy stream.
#
# @version 2.0.0

"""Every synchronous plant of device memory sits in a helper that joins.

A synchronous ``cudaMemset`` or ``cudaMemcpy`` can return before the
device holds the bytes. The runtime documents it: the synchronous forms issue
their work through the default (legacy) stream; a copy from pageable host
memory returns once the buffer sits in the staging memory, the DMA to the
device still to run; and the memset functions are asynchronous with respect
to the host. Work issued afterwards on the legacy stream or on a blocking
stream still waits for it. The engine's lanes and channels run on
NON-BLOCKING streams, which the legacy stream does not order against, so
work issued there after a plant can execute first and find the bytes from
before it. On an idle device the plant won that race in every run made
of it; on a shared one it did not always, which is how two GPU gates in
a row on ``main`` went red.

So a plant, anywhere in the tree outside ``external/``, is made through
one of the helper files (``HELPERS`` below), each of which joins the
legacy stream before it returns: ``nnhaul/tests/sync_plant.hh`` for the
engine's suites and the two ``wrap::plant_*`` functions of
``nntile/tests/nnhaul/harness.hh`` for the wrapper tests. A plant anywhere
else is an error; the vendored files under ``external/`` are not read.
Each helper must still join, and the join must be its own function's: in
a helper file, every plant has a join after it before the end of its
function. A join that another function of the file makes does not count,
and two plants of one default stream that one join follows are both
joined; a wait of the other default stream joins none of theirs.
The check is textual: a
function is a brace block (a digraph ``<%`` ``%>`` counts as braces) whose
header ends with a parameter list, with or without what follows one
(``const``, ``volatile``, ``noexcept``, ``override``, ``final``,
``mutable``, ``constexpr``, a reference qualifier, a trailing return
type), and any
other block (a
namespace, a class, an ``extern "C"`` block, an initialiser) is read into
as one that holds functions, a class declared with a base clause among
them whatever its header ends in; the check sees that a join stands after
each plant of a function, not that every path of the function reaches it.
A lambda inside a function is read with it, not as a function of its
own: a join written anywhere later in the enclosing function joins the
lambda's plants, made before the lambda runs or where it never does.
A plant at no function's level, one in an initialiser at file scope, is
joined only by a join that stands after it before the next brace block:
no function's join joins it.
Nor does it see the device: the join is the current device's legacy
stream, so a case that switches devices sets it around its plants.

Two things are not plants here:

- a read-back, a synchronous copy of the ``cudaMemcpy`` family whose kind
  argument, the last, is ``cudaMemcpyDeviceToHost``: the runtime says the
  function returns only once such a copy has completed. It is not ordered
  after work on a non-blocking stream, which the suites see to with a
  barrier of the stream that wrote; this check does not look for that
  barrier. ``cudaMemcpyToSymbol`` writes a symbol, so it is a plant
  whatever kind it names;
- the kernel tests, ``nntile/tests/kernel/``: they launch their kernels
  and their asynchronous copies on the legacy stream or on blocking
  streams, which wait for the legacy stream's work. The exemption holds
  only while no source file there names ``cudaStreamNonBlocking`` or
  ``cudaStreamPerThread``, neither being a stream the others wait for (a
  stream made non-blocking through the flag's numeric value is not
  seen), and the check says so when one does.

The rule covers every name of the runtime API that begins with
``cudaMemcpy`` or ``cudaMemset``, whatever the toolkit adds to the two
families: a call of one is a plant unless it is a read-back, and a naming
of one that is not a call is reported. A name ending in ``Async`` is a
plant only when its stream argument, the last, is a default stream:
``0``, ``NULL``, ``nullptr``, ``cudaStreamLegacy`` or
``cudaStreamPerThread``, a cast to ``cudaStream_t`` in front or not. The
stream left out plants as well: the runtime's header gives it the value
``0`` for C++, so a call of a form of ``ASYNC_ARITY`` that names fewer
arguments than the form takes is on the legacy stream (the two batched
copies take their stream with no default). The arguments are counted with
a template's commas within their argument: a ``<`` written as a
template's list is opened, right after a name and closed by a ``>`` before
the call closes, keeps the commas within it from separating arguments (a
``<`` or a ``>`` written with no space about it in an expression of the
call, a comparison's or a shift's, can be read as the check reads a
template's). On a
lane's own stream the lane's barriers order it. A plant is joined by a
wait of the stream it was made on (the legacy one for a synchronous
plant), or of the device; a wait of the other default stream is not taken
for one. The enumerators of
``cudaMemcpyKind``, with the flags and the access orders of the batched
copies, and the parameter structures of the two families are no function
and are left out by name. What the check does not see: a macro or an
alias that stands for the name at a call (the definition of one is a
naming, and is reported outside a helper; the body of a function-like
macro is read as the call it is, and a stream of it that is one of the
macro's parameters is a variable, as the stream arguments below); a class
whose head a macro spells in whole (``MY_CLASS(A, B) {``), read as a
function; a call
through a function pointer (the naming it needs is an error too, in a
helper and outside one); an asynchronous form that ``ASYNC_ARITY`` does
not name, called with its stream left out, read by its last argument; a
name
made by token pasting or split by a line continuation; braces written as
trigraphs, a line continuation inside a brace digraph; a function whose
header ends in a brace initialiser, a member initialiser's; a function's
try block (``int f() try {``): its body is read as a block that holds
functions, and a join in a handler joins none of the plants of the body;
a stream argument that is a macro or a variable and holds a default
stream, or a default stream in another spelling than a cast to
``cudaStream_t`` (a construction's form, ``static_cast``, a cast to an
alias of the type); a copy
or a plant made through another API, the cuBLAS ``cublasSetVector``,
``cublasGetVector``, ``cublasSetMatrix`` and ``cublasGetMatrix`` among
them (none is used in this tree). A copy between host buffers is reported
too: the rule reads only the last argument for the kind, so a copy whose
kind is a variable, is given with a cast in front, sits in a parameters
structure, or is a shorter form that takes it by default, is a plant.
The driver API (``cuMemcpy*``, ``cuMemset*``) is not read: its
names are outside the two families, and none is used in this tree. A plant
through it would not be seen: a change that brings one in extends this
check to its names.

Usage: check_sync_plants.py [--self-test] [--list] [path ...]
With paths, those files are checked instead of the tracked ones, and the
rules of the whole tree (the helpers and the exempt directory are there)
are not applied; a path that cannot be read, and none that is a source
the rule reads, is said so and the exit status is 1. Without paths, the
tracked files are read, from the root of the repository wherever in it
the command runs, and a check exits 1 on a finding (``--list`` lists and
exits 0); outside a repository, or where none is tracked, the command
says so and exits 1. A finding, and what is said of a path, goes to the
standard error; the summary of a check and the listing, to the standard
output.

``--self-test`` runs the classifier and the rules on texts of its own, and
the command itself on trees it makes under the system's temporary
directory and removes.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile

SOURCE_SUFFIXES = (".cc", ".hh", ".h", ".cu", ".cuh", ".cpp", ".hpp", ".c")
SKIP_PREFIXES = ("external/",)
# The files allowed to make a plant, and what the plant joins.
HELPERS = ("nnhaul/tests/sync_plant.hh", "nntile/tests/nnhaul/harness.hh")
# The directory whose plants need no join, and the premise it rests on.
LEGACY_STREAM_TESTS = "nntile/tests/kernel/"
NON_BLOCKING = "cudaStreamNonBlocking"

# Every name of the runtime API's two families begins with cudaMemcpy or
# cudaMemset. No function of them: the enumerators of cudaMemcpyKind, the
# flags and the access orders of the batched copies, and the parameter
# structures. A match is a call when an open paren follows it, else a
# naming. An Async call plants (plants_in) only on a default stream, named
# by its last argument.
FAMILY_NAME = re.compile(r"\bcudaMem(?:cpy|set)[A-Za-z0-9_]*")
ASYNC_SUFFIX = "Async"
# The asynchronous forms of the two families by the number of arguments
# each takes with its stream, as the runtime's header declares them
# (cuda_runtime_api.h, CUDA 12.8). The stream is the last, and in C++ it
# has the value 0 where a call leaves it out: such a call plants on the
# legacy stream. The two batched copies take theirs with no default. A
# form the table does not name is read by its last argument alone.
ASYNC_ARITY = {
    "cudaMemcpy3DAsync": 2, "cudaMemcpy3DPeerAsync": 2, "cudaMemcpyAsync": 5,
    "cudaMemcpyPeerAsync": 6, "cudaMemcpy2DAsync": 8,
    "cudaMemcpy2DToArrayAsync": 9, "cudaMemcpy2DFromArrayAsync": 9,
    "cudaMemcpyToArrayAsync": 7, "cudaMemcpyFromArrayAsync": 7,
    "cudaMemcpyToSymbolAsync": 6, "cudaMemcpyFromSymbolAsync": 6,
    "cudaMemsetAsync": 4, "cudaMemset2DAsync": 6, "cudaMemset3DAsync": 4}
STREAM_LEFT_OUT = "the stream left out"
NOT_A_FUNCTION = frozenset((
    "cudaMemcpyKind", "cudaMemcpyHostToHost", "cudaMemcpyHostToDevice",
    "cudaMemcpyDeviceToHost", "cudaMemcpyDeviceToDevice", "cudaMemcpyDefault",
    "cudaMemcpyFlags", "cudaMemcpyFlagDefault",
    "cudaMemcpyFlagPreferOverlapWithCompute", "cudaMemcpyAttributes",
    "cudaMemcpyNodeParams", "cudaMemcpy3DParms", "cudaMemcpy3DPeerParms",
    "cudaMemcpy3DOperand", "cudaMemcpy3DOperandType", "cudaMemcpy3DBatchOp",
    "cudaMemcpyOperandTypePointer", "cudaMemcpyOperandTypeArray",
    "cudaMemcpyOperandTypeMax", "cudaMemcpySrcAccessOrder",
    "cudaMemcpySrcAccessOrderStream", "cudaMemcpySrcAccessOrderAny",
    "cudaMemcpySrcAccessOrderDuringApiCall", "cudaMemcpySrcAccessOrderInvalid",
    "cudaMemcpySrcAccessOrderMax", "cudaMemsetParams", "cudaMemsetParamsV2"))
# The default streams: the legacy one, in its spellings, and the per-thread
# one. A synchronous plant runs on the legacy one (the tree is compiled with
# no per-thread default stream); an Async call names its own.
LEGACY_STREAMS = frozenset(("0", "NULL", "nullptr", "cudaStreamLegacy"))
PER_THREAD_STREAM = "cudaStreamPerThread"
DEFAULT_STREAMS = LEGACY_STREAMS | {PER_THREAD_STREAM}
# A default stream with its type's name in front: (cudaStream_t)0.
STREAM_CAST = re.compile(r"^\(\s*cudaStream_t\s*\)")
CALL = re.compile(r"\s*\(")
READ_BACK = "cudaMemcpyDeviceToHost"
# What is said of a name of the families that is not called.
NOT_CALLED = ", not called"
# The copy into a symbol is a plant whatever kind it names: it writes.
SYMBOL_WRITE = "cudaMemcpyToSymbol"
# A raw string literal, and the words that may stand in front of its R:
# none, or a literal's prefix.
RAW_STRING = re.compile(r'R"([^ ()\\\t\v\f\n]{0,16})\(')
RAW_PREFIXES = ("", "u8", "u", "U", "L")
# A join: a wait for the stream the plant was made on, or for the whole
# device. A wait for a stream of a lane or a channel is not one, and the
# two default streams are not taken for each other. The stream may have
# its type's name in front, in parentheses or not, and its operand stand
# in parentheses: one layer of each is read (a plant's stream is read
# through every layer).
_TYPED = r"(?:\(\s*cudaStream_t\s*\)\s*)?"
_LEGACY = r"\(?\s*" + _TYPED + r"\(?\s*(?:0|NULL|nullptr|cudaStreamLegacy)\s*\)?"
JOIN_LEGACY = re.compile(r"\bcudaStreamSynchronize\s*\(\s*" + _LEGACY + r"\s*\)"
                         r"|\bcudaDeviceSynchronize\s*\(")
_PER_THREAD = r"\(?\s*" + _TYPED + r"\(?\s*" + PER_THREAD_STREAM + r"\s*\)?"
JOIN_PER_THREAD = re.compile(r"\bcudaStreamSynchronize\s*\(\s*" + _PER_THREAD
                             + r"\s*\)"
                             r"|\bcudaDeviceSynchronize\s*\(")
# A parenthesized group of a text, the innermost ones; and the header of
# a brace block that is a function's body (or a control block's) once
# every group of it is one character: it ends with a parameter list, with
# what may follow one (const, volatile, noexcept, override, final,
# mutable, constexpr, a reference qualifier, a trailing return type) or
# without, and a member initialiser that ends in one reads the same.
# Whatever comes before is not looked at: a template's parameter list, an
# include, an attribute. Any other header is of a block that holds
# functions (a namespace, a class, an enumeration, an extern "C" block, an
# initializer), and the block is walked into.
INNER_GROUP = re.compile(r"\([^()]*\)")
FUNCTION_HEADER = re.compile(
    r"@\s*(?:(?:const|volatile|noexcept|override|final|mutable|constexpr|&|&&)\s*)*"
    r"(?:->\s*[^;{}]+)?\s*$")
# The header of a brace block that is the body of a class declared with
# a base clause: the keyword, the attributes before the name if any, the
# name (with template arguments, in a specialization), and a colon that
# is not the two of a qualified name. A base clause that ends in a
# parenthesized group (a macro's call, a decltype) leaves the flattened
# header ending as a function's does; a function whose return type is
# spelled with the keyword (struct S f()) has no colon after the type's
# name.
CLASS_HEAD = re.compile(
    r"\b(?:struct|class)\b"
    r"(?:\s+(?:alignas\s*\((?:[^()]|\([^()]*\))*\)|\[\[[^\]]*\]\]))*"
    r"\s+[A-Za-z_]\w*(?:<[^;{}()]*>)?(?:::[A-Za-z_]\w*(?:<[^;{}()]*>)?)*"
    r"(?:\s+final)?\s*:(?!:)")


def tracked(root: str) -> list[str]:
    """The tracked files of the repository at ``root``, by their paths from
    it; none where there is no repository or no file is tracked."""
    done = subprocess.run(["git", "-C", root, "ls-files", "-z"],
                          text=True, errors="replace", capture_output=True)
    return [p for p in done.stdout.split("\0") if p] if done.returncode == 0 else []


def repo_root() -> str:
    """The root of the repository the command runs in; outside one, the
    working directory."""
    try:
        return subprocess.check_output(["git", "rev-parse", "--show-toplevel"],
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except subprocess.CalledProcessError:
        return os.getcwd()


def source_files(paths: list[str]) -> list[str]:
    """The paths the rule reads: the sources, outside the skipped trees
    (the suffix in any case: .C and .CC are C++ to GCC)."""
    return [path for path in paths
            if not path.startswith(SKIP_PREFIXES)
            and path.lower().endswith(SOURCE_SUFFIXES)]


def word_before(text: str, i: int) -> str:
    """The run of word characters that ends right before ``i``; "" where
    the character before is not one."""
    j = i
    while j > 0 and (text[j - 1].isalnum() or text[j - 1] == "_"):
        j -= 1
    return text[j:i]


def digit_separator(text: str, i: int) -> bool:
    """Whether the quote at ``i`` separates the digits of a number: the run
    of word characters before it (a line continuation in front of it is
    stepped over) is a number's (it starts with a digit), not the prefix of
    a character literal (u8, u, U, L)."""
    while text[i - 2:i] == "\\\n":
        i -= 2
    word = word_before(text, i)
    return bool(word) and word[0].isdigit()


def code_only(text: str) -> str:
    """The text with comments and literals blanked, newlines kept, and the
    brace digraphs written as braces."""
    out = []
    i = 0
    n = len(text)
    while i < n:
        c = text[i]
        after = text[i + 1] if i + 1 < n else ""
        if c == "/" and after == "/":
            # A backslash-newline carries a line comment on.
            while True:
                end = text.find("\n", i)
                carried = end > 0 and text[end - 1] == "\\"
                stop = n if end < 0 else end
                out.append(" " * (stop - i))
                i = stop
                if end < 0:
                    break
                out.append("\n")
                i = end + 1
                if not carried:
                    break
            continue
        if c == "/" and after == "*":
            close = text.find("*/", i + 2)
            end = n if close < 0 else close + 2
            out.append(re.sub(r"[^\n]", " ", text[i:end]))
            i = end
            continue
        if c == "'" and i > 0 and after.isalnum() and digit_separator(text, i):
            # A digit separator (4'096, 0xAB'CD), not a character literal.
            out.append(c)
            i += 1
            continue
        if c in "\"'":
            # A literal ends at its quote, or at a newline that no
            # backslash carries: one continued over a line by a backslash
            # spans the line. The compiler takes every backslash-newline
            # out before it reads the escapes, whatever stands before the
            # backslash: the backslash of such a pair escapes nothing, and
            # after an even number of them the first escapes the first
            # character of the next line.
            j = i + 1
            while j < n and text[j] != c and text[j] != "\n":
                j += 2 if text[j] == "\\" else 1
                if text[j - 1:j] == "\\" and text[j:j + 1] == "\n":
                    j += 2
            body = re.sub(r"[^\n]", " ", text[i + 1:j])
            if j < n and text[j] == c:
                out.append(c + body + c)
                i = j + 1
            else:
                out.append(c + body)
                i = j
            continue
        # A raw string opens at R" with one of the prefixes of a literal in
        # front, or with none: after any other identifier (MY_R"(x)") the
        # quote opens a string of the ordinary kind.
        raw = (RAW_STRING.match(text[i:i + 24])
               if c == "R" and word_before(text, i) in RAW_PREFIXES else None)
        if raw:
            close = ")" + raw.group(1) + '"'
            at = text.find(close, i + raw.end())
            end = n if at < 0 else at + len(close)
            out.append(re.sub(r"[^\n]", " ", text[i:end]))
            i = end
            continue
        out.append(c)
        i += 1
    # Two characters for two: the offsets into the text do not move.
    return "".join(out).replace("<%", " {").replace("%>", "} ")


def word_character(c: str) -> bool:
    """Whether ``c`` is one a name is made of: a letter, a digit or the
    underscore."""
    return c.isalnum() or c == "_"


def opens_template(code: str, i: int) -> bool:
    """Whether the ``<`` at ``i`` is written as a template's list is opened:
    right after a word character, and neither the ``<`` of ``<=`` nor the
    first of ``<<``. Whether a ``>`` closes the list is another question
    (template_end)."""
    after = code[i + 1:i + 2]
    return word_character(code[i - 1]) and after not in ("=", "<")


def template_end(code: str, i: int) -> int:
    """Where the list a template opens at the ``<`` at ``i`` closes, or -1
    where no ``>`` does before a bracket that was open at ``i`` closes (the
    call's own among them). A ``<`` written as a template's is opened
    (opens_template) is one where a ``>`` closes it: those opened so within
    are counted, what a bracket holds is stepped over, and ``>=`` and a
    ``>`` with a word character right after it (that of a comparison or
    of an arrow written with no space) close nothing."""
    depth = 1
    inner = 0
    j = i + 1
    while j < len(code):
        c = code[j]
        after = code[j + 1:j + 2]
        if c in "([{":
            inner += 1
        elif c in ")]}":
            if not inner:
                return -1
            inner -= 1
        elif not inner:
            if c == "<" and opens_template(code, j):
                depth += 1
            elif c == ">" and after != "=" and not word_character(after):
                depth -= 1
                if not depth:
                    return j
        j += 1
    return -1


def arguments(code: str, open_paren: int) -> list[str] | None:
    """The top-level arguments of the call whose ``(`` is at ``open_paren``,
    or None when the call does not close in ``code``. A template's commas
    separate no argument: from a ``<`` written as a template's is opened to
    the ``>`` that closes its list (template_end), no comma is taken for a
    separator."""
    depth = 1
    args = []
    current = []
    template = open_paren
    i = open_paren + 1
    while i < len(code):
        c = code[i]
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
            if depth == 0:
                args.append("".join(current))
                return args
        elif c == "," and depth == 1 and i > template:
            args.append("".join(current))
            current = []
            i += 1
            continue
        elif c == "<" and depth == 1 and i > template and opens_template(code, i):
            end = template_end(code, i)
            if end >= 0:
                template = end
        current.append(c)
        i += 1
    return None


def forms_in(code: str):
    """(match, name, call) for every form of a text in its code-only form:
    a call of one of the two families, and every naming of one that is not
    a call (``call`` is None then). Whether a call is a plant is decided
    by ``plants_in``."""
    for match in FAMILY_NAME.finditer(code):
        name = match.group()
        if name in NOT_A_FUNCTION:
            continue
        yield match, name, CALL.match(code, match.end())


def read_back_at(code: str, match: re.Match, call: re.Match) -> bool:
    """Whether the match is the call of a read-back: a copy of the family,
    other than cudaMemcpyToSymbol (a write, whatever kind it names), whose
    kind argument, the last, is cudaMemcpyDeviceToHost. (An Async call's
    last argument is its stream, so none is one.) The arguments before the
    last are not counted."""
    args = arguments(code, call.end() - 1)
    return (match.group() != SYMBOL_WRITE
            and args is not None and args[-1].strip() == READ_BACK)


def stream_left_out(name: str, args: list[str] | None) -> bool:
    """Whether a call of an asynchronous form of ASYNC_ARITY names fewer
    arguments than the form takes: its stream is left out, and is the
    legacy one (the header gives it the value 0 for C++)."""
    arity = ASYNC_ARITY.get(name)
    return args is not None and arity is not None and len(args) < arity


def default_stream_at(name: str, args: list[str] | None) -> str:
    """The default stream an Async call of ``name``, whose arguments are
    ``args``, plants on; "" where it plants on none. A call that leaves
    its stream out (stream_left_out) plants on the legacy one. Else the
    stream is the last argument: 0, NULL, nullptr, cudaStreamLegacy or
    cudaStreamPerThread, a cast to cudaStream_t in front or not, and in
    parentheses or not: every layer of the two is taken off, and "" is
    returned where what is left is none of them."""
    if args is None:
        return ""
    if stream_left_out(name, args):
        return "0"
    stream = args[-1].strip()
    while True:
        bare = STREAM_CAST.sub("", stream).strip()
        if bare.startswith("(") and bare.endswith(")"):
            bare = bare[1:-1].strip()
        if bare == stream:
            break
        stream = bare
    return stream if stream in DEFAULT_STREAMS else ""


def function_header(header: str) -> bool:
    """Whether the header of a brace block is a function's (FUNCTION_HEADER
    says which) and not a class's with a base clause (CLASS_HEAD says
    which): every parenthesized group of it is one character first, so
    that parentheses nested in a trailing return type are no obstacle."""
    if CLASS_HEAD.search(header):
        return False
    flat = header
    while True:
        again = INNER_GROUP.sub("@", flat)
        if again == flat:
            break
        flat = again
    return FUNCTION_HEADER.search(flat) is not None


def segments(code: str) -> list[tuple[int, int]]:
    """(start, end) of the functions of a file as the checker sees them:
    every brace block whose header is a function's, at the top level of
    the file and inside the blocks that hold functions (a function body, a
    macro's), and every run of text between them. In file order; together
    they cover the file."""
    out: list[tuple[int, int]] = []

    def walk(lo: int, hi: int) -> None:
        i = lo
        prev = lo
        while i < hi:
            if code[i] != "{":
                i += 1
                continue
            depth = 1
            end = i + 1
            while end < hi and depth:
                if code[end] == "{":
                    depth += 1
                elif code[end] == "}":
                    depth -= 1
                end += 1
            out.append((prev, i))
            # The header of the block is all that stands before it since
            # the previous block: only how it ends is read.
            if function_header(code[prev:i]):
                out.append((i, end))
            else:
                walk(i + 1, end)
            prev = end
            i = end
        out.append((prev, hi))

    walk(0, len(code))
    return [(a, b) for a, b in out if a < b]


def plants_in(code: str) -> list[tuple[int, str, bool, int]]:
    """(line, what, join after, function end) for every plant of a text
    in its code-only form: the synchronous copies and memsets that are not
    read-backs, the Async ones on a default stream, and every naming of
    one that is not a call. ``join after`` says whether a join call stands
    after the plant and before the end of the plant's function
    (``segments``): a wait of the stream the plant was made on, or of the
    device."""
    spans = segments(code)
    out = []
    for match, name, call in forms_in(code):
        join = JOIN_LEGACY
        if call is None:
            what = name + NOT_CALLED
        elif name.endswith(ASYNC_SUFFIX):
            args = arguments(code, call.end() - 1)
            stream = default_stream_at(name, args)
            if not stream:
                continue
            if stream == PER_THREAD_STREAM:
                join = JOIN_PER_THREAD
            how = STREAM_LEFT_OUT if stream_left_out(name, args) else "a default stream"
            what = f"{name}(..., {how})"
        elif read_back_at(code, match, call):
            continue
        else:
            what = f"{name}(...)"
        end = next((b for a, b in spans if a <= match.start() < b), len(code))
        joined = join.search(code, match.end(), end) is not None
        out.append((code.count("\n", 0, match.start()) + 1, what, joined, end))
    return out


def plants_of(path: str, text: str) -> list[tuple[int, str, bool]]:
    """(line, what, join after) for every plant of a file."""
    return [(line, what, joined)
            for line, what, joined, _end in plants_in(code_only(text))]


def read_backs_of(path: str, text: str) -> list[tuple[int, str]]:
    code = code_only(text)
    out = []
    for match, _name, call in forms_in(code):
        if call is not None and read_back_at(code, match, call):
            out.append((code.count("\n", 0, match.start()) + 1, "read-back"))
    return out


def check(files: dict[str, str], whole_tree: bool) -> tuple[list[str], list[str]]:
    """(errors, summary lines) for the files given by path and text. A
    whole-tree check also reports a stale helper and an empty exemption."""
    errors = []
    summary = []
    in_helpers: dict[str, int] = {}
    read_backs = 0
    exempt = 0
    for path, text in sorted(files.items()):
        if path in HELPERS:
            # Every plant is joined by a join of its own that stands after
            # it in its function: one after the last plant joins every
            # plant of the same default stream there, and none of another.
            # A naming is an error as it is anywhere else, join or no join.
            found = plants_in(code_only(text))
            in_helpers[path] = len(found)
            read_backs += len(read_backs_of(path, text))
            for line, what, join_after, _end in found:
                if what.endswith(NOT_CALLED):
                    errors.append("a helper names one of the families without "
                                  f"calling it: {path}:{line}: {what}")
                elif not join_after:
                    errors.append("a function of a helper plants and does not "
                                  f"join after its plant: {path}:{line}: {what}")
            continue
        if path.startswith(LEGACY_STREAM_TESTS):
            exempt += len(plants_of(path, text))
            read_backs += len(read_backs_of(path, text))
            if NON_BLOCKING in code_only(text):
                errors.append(
                    f"{path} names a non-blocking stream: {LEGACY_STREAM_TESTS} "
                    "is exempt as legacy-stream tests only, plant through a helper")
            if PER_THREAD_STREAM in code_only(text):
                errors.append(
                    f"{path} names the per-thread default stream: {LEGACY_STREAM_TESTS} "
                    "is exempt as legacy-stream tests only, plant through a helper")
            continue
        read_backs += len(read_backs_of(path, text))
        for line, what, _join_after in plants_of(path, text):
            errors.append(
                f"plant outside the joined helpers ({', '.join(HELPERS)}): "
                f"{path}:{line}: {what}")
    if whole_tree:
        for path in HELPERS:
            if path not in files:
                errors.append(f"the helper file is not in the tree: {path}")
            elif not in_helpers[path]:
                errors.append(f"the helper file plants nothing: {path}")
        if not any(p.startswith(LEGACY_STREAM_TESTS) for p in files):
            errors.append(f"the exempt directory is not in the tree: {LEGACY_STREAM_TESTS}")
    summary.append("plants in the joined helpers: "
                   + ", ".join(f"{p} {in_helpers[p]}" for p in HELPERS if p in in_helpers))
    summary.append(f"read-backs left as direct calls: {read_backs}")
    summary.append(f"plants in the legacy-stream tests ({LEGACY_STREAM_TESTS}): {exempt}")
    return errors, summary


def listing(files: dict[str, str]) -> None:
    for path, text in sorted(files.items()):
        for line, what, join_after in plants_of(path, text):
            where = ("helper" if path in HELPERS
                     else "legacy-stream test" if path.startswith(LEGACY_STREAM_TESTS)
                     else "NOT IN A HELPER")
            print(f"{path}:{line}: {what} [join after: {join_after}] -> {where}")
        for line, _what in read_backs_of(path, text):
            print(f"{path}:{line}: read-back")


def self_test() -> int:
    """The classifier on snippets, the rules of a file and of a tree, and the
    command itself on trees of its own; returns the number of failures."""
    forms = ["cudaMemcpy3DToArray", "cudaMemcpy3DFromArray", "cudaMemcpy2DToArray",
             "cudaMemcpy2DFromArray", "cudaMemcpy2DArrayToArray",
             "cudaMemcpyArrayToArray", "cudaMemcpyToSymbol", "cudaMemcpyFromSymbol",
             "cudaMemcpy3DPeer", "cudaMemcpyPeer", "cudaMemcpyToArray",
             "cudaMemcpyFromArray", "cudaMemcpy3D", "cudaMemcpy2D",
             "cudaMemset3D", "cudaMemset2D"]
    cases = [
        ("a read-back", "int v;\ncudaMemcpy(&v, d, 4, cudaMemcpyDeviceToHost);\n", []),
        ("a read-back in a macro call", "CU(cudaMemcpy(h, d, n, cudaMemcpyDeviceToHost));\n", []),
        ("an asynchronous copy", "cudaMemcpyAsync(d, h, n, cudaMemcpyHostToDevice, s);\n", []),
        ("a host-to-device copy", "cudaMemcpy(d, h, n, cudaMemcpyHostToDevice);\n", [(1, "cudaMemcpy(...)")]),
        ("a device-to-device copy", "cudaMemcpy(d1, d2, n, cudaMemcpyDeviceToDevice);\n", [(1, "cudaMemcpy(...)")]),
        ("a copy whose kind is a variable", "cudaMemcpy(d, h, n, kind);\n", [(1, "cudaMemcpy(...)")]),
        ("a copy between host buffers, reported as well", "cudaMemcpy(h1, h2, n, cudaMemcpyHostToHost);\n", [(1, "cudaMemcpy(...)")]),
        ("a memset", "cudaMemset(d, 0, n);\n", [(1, "cudaMemset(...)")]),
        ("an asynchronous memset", "cudaMemsetAsync(d, 0, n, s);\n", []),
        ("an asynchronous copy that leaves its stream out",
         "cudaMemcpyAsync(d, h, n, cudaMemcpyHostToDevice);\n",
         [(1, "cudaMemcpyAsync(..., the stream left out)")]),
        ("an asynchronous memset that leaves its stream out",
         "cudaMemsetAsync(d, 0, n);\n", [(1, "cudaMemsetAsync(..., the stream left out)")]),
        ("every form of the table that leaves its stream out, with one argument less",
         "".join(f"{name}({', '.join(['a'] * (arity - 1))});\n"
                 for name, arity in sorted(ASYNC_ARITY.items())),
         [(i + 1, f"{name}(..., the stream left out)")
          for i, (name, _arity) in enumerate(sorted(ASYNC_ARITY.items()))]),
        ("a copy into a symbol that leaves its kind and its stream out",
         "cudaMemcpyToSymbolAsync(sym, src, n, 0);\n",
         [(1, "cudaMemcpyToSymbolAsync(..., the stream left out)")]),
        ("an asynchronous copy that leaves its stream out after an argument holding a template's comma",
         "cudaMemcpyAsync(Foo<int, long>::ptr, h, n, cudaMemcpyHostToDevice);\n",
         [(1, "cudaMemcpyAsync(..., the stream left out)")]),
        ("the same copy, with its stream",
         "cudaMemcpyAsync(Foo<int, long>::ptr, h, n, cudaMemcpyHostToDevice, s);\n", []),
        ("an asynchronous memset that leaves its stream out, its count a template's call",
         "cudaMemsetAsync(d, 0, std::max<int, long>(a, b));\n",
         [(1, "cudaMemsetAsync(..., the stream left out)")]),
        ("a template within a template, before a comma of the outer list",
         "cudaMemcpyAsync(Foo<Bar<int, long>, long>::ptr, h, n, cudaMemcpyHostToDevice);\n",
         [(1, "cudaMemcpyAsync(..., the stream left out)")]),
        ("a template after a name ending in a digit, and one after a name ending in an underscore",
         "cudaMemcpyAsync(Foo2<int, long>::ptr, h, n, cudaMemcpyHostToDevice);\n"
         "cudaMemcpyAsync(Foo_<int, long>::ptr, h, n, cudaMemcpyHostToDevice);\n",
         [(1, "cudaMemcpyAsync(..., the stream left out)"),
          (2, "cudaMemcpyAsync(..., the stream left out)")]),
        ("an arrow within a template's list, before a comma of it",
         "cudaMemcpyAsync(Foo<b->x, long>::ptr, h, n, cudaMemcpyHostToDevice);\n",
         [(1, "cudaMemcpyAsync(..., the stream left out)")]),
        ("a >= within a template's list, before a comma of it",
         "cudaMemcpyAsync(Foo<a >= b, long>::ptr, h, n, cudaMemcpyHostToDevice);\n",
         [(1, "cudaMemcpyAsync(..., the stream left out)")]),
        ("a comparison written with no space about its <, and a > after the call: no template",
         "cudaMemsetAsync(d, 0, n<m ? n : m, s);\nx = a > b;\n", []),
        ("comparisons written with spaces, a comma between the < of one and the > of the next: no template",
         "cudaMemcpyAsync(d, h, n < m ? n : m, cudaMemcpyHostToDevice, s > t ? s : t);\n", []),
        ("two comparisons written with no space, the > of the second before a word character: no template",
         "cudaMemcpyAsync(a<b, c>d, n, cudaMemcpyHostToDevice, s);\n", []),
        ("a comparison and a shift written with no space about their <, a > with spaces later in the call: no template",
         "cudaMemcpyAsync(d, h, n<=m ? n : m, cudaMemcpyHostToDevice, x > y ? x : y);\n"
         "cudaMemcpyAsync(d, h, n<<m, cudaMemcpyHostToDevice, x > y ? x : y);\n", []),
        ("a > within a bracket of a template's list, before a comma of it",
         "cudaMemcpyAsync(Foo<decltype(a > b), long>::ptr, h, n, cudaMemcpyHostToDevice);\n",
         [(1, "cudaMemcpyAsync(..., the stream left out)")]),
        ("an asynchronous form the table does not name, called with one argument",
         "cudaMemcpy9DAsync(a);\n", []),
        ("a 2D copy", "cudaMemcpy2D(d, dp, h, sp, w, hh, cudaMemcpyHostToDevice);\n", [(1, "cudaMemcpy2D(...)")]),
        ("every synchronous form of the two families",
         "".join(f"{name}(a);\n" for name in forms),
         [(i + 1, f"{name}(...)") for i, name in enumerate(forms)]),
        ("a form of the families that no list names", "cudaMemcpy9D(a);\n", [(1, "cudaMemcpy9D(...)")]),
        ("no asynchronous form of them",
         "".join(f"{name}({', '.join(['a'] * (ASYNC_ARITY.get(name, 1) - 1) + ['s'])});\n"
                 for name in [f + "Async" for f in forms if "Peer" not in f]
                 + ["cudaMemcpyBatchAsync", "cudaMemcpy3DBatchAsync"]), []),
        ("the enumerators of the kinds",
         "int a = cudaMemcpyHostToDevice;\nint b = cudaMemcpyDeviceToHost;\n"
         "int c = cudaMemcpyDeviceToDevice;\nint d = cudaMemcpyHostToHost;\n"
         "int e = cudaMemcpyDefault;\ncudaMemcpyKind k;\n", []),
        ("the parameter structures of the families",
         "cudaMemcpy3DParms p;\ncudaMemcpy3DPeerParms q;\ncudaMemsetParams s;\n"
         "cudaMemcpyNodeParams n;\ncudaMemsetParamsV2 v;\n", []),
        ("the flags, the access orders and the operands of the batched copies",
         "cudaMemcpyFlags f = cudaMemcpyFlagDefault;\n"
         "cudaMemcpyFlags g = cudaMemcpyFlagPreferOverlapWithCompute;\n"
         "cudaMemcpyAttributes a;\ncudaMemcpy3DOperand o;\n"
         "cudaMemcpyOperandTypePointer t;\ncudaMemcpyOperandTypeArray u;\n"
         "cudaMemcpySrcAccessOrder k = cudaMemcpySrcAccessOrderStream;\n"
         "k = cudaMemcpySrcAccessOrderAny;\nk = cudaMemcpySrcAccessOrderDuringApiCall;\n"
         "k = cudaMemcpySrcAccessOrderInvalid;\nk = cudaMemcpySrcAccessOrderMax;\n"
         "cudaMemcpy3DBatchOp b;\ncudaMemcpy3DOperandType y;\n", []),
        ("a multi-line call with nested parentheses and a comment", "if (cudaMemcpy(\n        d, /* plant (1) */\n        h.data(), n,\n        cudaMemcpyHostToDevice) != cudaSuccess)\n{\n}\n", [(1, "cudaMemcpy(...)")]),
        ("plants named in comments only", "// cudaMemcpy(d, h, n, cudaMemcpyHostToDevice)\n/* cudaMemset(d, 0, n); */\nx = 1;\n", []),
        ("plants named in strings only", 'const char *s = "cudaMemset(d, 0, n)";\nchar c = \'/\';\n', []),
        ("a plant after an escaped quote in a string",
         'const char *s = "a \\" b { c";\ncudaMemset(d, 0, n);\n',
         [(2, "cudaMemset(...)")]),
        ("a plant inside a string that holds an escaped quote, and one after it",
         'const char *s = "a \\" b cudaMemset(d, 0, n)";\ncudaMemset(d, 0, n);\n',
         [(2, "cudaMemset(...)")]),
        ("a line comment carried on by a backslash", "// cudaMemcpy(d, h, n, cudaMemcpyHostToDevice) \\\nstill comment cudaMemset(d, 0, n)\nx = 1;\n", []),
        ("a line comment carried on by two backslashes: the next line is the comment still",
         "// cudaMemcpy(d, h, n, cudaMemcpyHostToDevice) \\\\\nstill comment cudaMemset(d, 0, n)\nx = 1;\n", []),
        ("a literal carried on by a backslash: its text on the next line is no plant",
         'const char *s = "a \\\ncudaMemset(d, 0, n); b";\ncudaMemset(d, 0, n);\n',
         [(3, "cudaMemset(...)")]),
        ("a literal carried on by two backslashes, closed on the next line: the plant after it is code",
         'const char *s = "a\\\\\nb"; cudaMemset(d, 0, n);\n',
         [(2, "cudaMemset(...)")]),
        ("a literal carried on by two backslashes: its text on the next line is no plant",
         'const char *s = "a\\\\\ncudaMemset(d, 0, n); b";\ncudaMemset(d, 0, n);\n',
         [(3, "cudaMemset(...)")]),
        ("a literal carried on by three backslashes, closed on the next line: the plant after it is code",
         'const char *t = "c\\\\\\\nd"; cudaMemset(d, 0, n);\n',
         [(2, "cudaMemset(...)")]),
        ("a character literal carried on by two backslashes, closed on the next line: the plant after it is code",
         "char c = 'a\\\\\nb'; cudaMemset(d, 0, n);\n",
         [(2, "cudaMemset(...)")]),
        ("a plant after a digit separator", "auto m = 4'096; cudaMemset(d, 0, n);\n", [(1, "cudaMemset(...)")]),
        ("a plant after a digit separator that opens the text, the text ending in a word character",
         "4'096; cudaMemset(d, 0, n);\nint x", [(1, "cudaMemset(...)")]),
        ("a digit separator after a line continuation: the plant after the number is code",
         "auto m = 4\\\n'096; cudaMemset(d, 0, n);\n", [(2, "cudaMemset(...)")]),
        ("a plant after a hex number with a separator", "auto m = 0xAB'CD; cudaMemset(d, 0, n);\n", [(1, "cudaMemset(...)")]),
        ("a plant after a character literal with a prefix",
         "a = u8'x'; cudaMemset(d, 0, n);\nb = u'y'; cudaMemset(d, 0, n);\n"
         "c = U'z'; cudaMemset(d, 0, n);\nd = L'w'; cudaMemset(d, 0, n);\n",
         [(i, "cudaMemset(...)") for i in (1, 2, 3, 4)]),
        ("a sync name that is not called", "auto *f = cudaMemcpy;\n", [(1, "cudaMemcpy, not called")]),
        ("a call after a quoted bracket", 'if (x == \')\') { cudaMemset(d, 0, n); }\n', [(1, "cudaMemset(...)")]),
        ("a read-back with a templated argument",
         "cudaMemcpy(Foo<int, long>::ptr, h, n, cudaMemcpyDeviceToHost);\n", []),
        ("a 2D read-back",
         "cudaMemcpy2D(h, hp, d, dp, w, hh, cudaMemcpyDeviceToHost);\n", []),
        ("a read-back from a symbol, with its kind named",
         "cudaMemcpyFromSymbol(&v, sym, 4, 0, cudaMemcpyDeviceToHost);\n", []),
        ("a copy from a symbol whose kind is left to its default",
         "cudaMemcpyFromSymbol(&v, sym, 4);\n", [(1, "cudaMemcpyFromSymbol(...)")]),
        ("a read-back that is asynchronous, and so no read-back",
         "cudaMemcpyAsync(h, d, n, cudaMemcpyDeviceToHost, s);\n", []),
        ("an asynchronous memset on the legacy stream", "cudaMemsetAsync(d, 0, n, 0);\n",
         [(1, "cudaMemsetAsync(..., a default stream)")]),
        ("an asynchronous form on a default stream, spelled otherwise",
         "cudaMemcpyAsync(d, h, n, cudaMemcpyHostToDevice, NULL);\n"
         "cudaMemcpyAsync(d, h, n, cudaMemcpyHostToDevice, nullptr);\n"
         "cudaMemsetAsync(d, 0, n, cudaStreamLegacy);\n"
         "cudaMemsetAsync(d, 0, n, cudaStreamPerThread);\n"
         "cudaMemcpyAsync(d, h, n, cudaMemcpyHostToDevice, (cudaStream_t)0);\n"
         "cudaMemcpyAsync(d, h, n, cudaMemcpyHostToDevice, ( cudaStream_t ) nullptr);\n"
         "cudaMemcpyAsync(d, h, n, cudaMemcpyHostToDevice, (cudaStream_t)(0));\n"
         "cudaMemcpyAsync(d, h, n, cudaMemcpyHostToDevice, ((cudaStream_t)0));\n"
         "cudaMemcpyAsync(d, h, n, cudaMemcpyHostToDevice, (0));\n"
         "cudaMemcpyAsync(d, h, n, cudaMemcpyHostToDevice, ((cudaStream_t)((0))));\n"
         "cudaMemcpyAsync(d, h, n, cudaMemcpyHostToDevice, ( (cudaStream_t) (0) ));\n",
         [(1, "cudaMemcpyAsync(..., a default stream)"),
          (2, "cudaMemcpyAsync(..., a default stream)"),
          (3, "cudaMemsetAsync(..., a default stream)"),
          (4, "cudaMemsetAsync(..., a default stream)"),
          (5, "cudaMemcpyAsync(..., a default stream)"),
          (6, "cudaMemcpyAsync(..., a default stream)"),
          (7, "cudaMemcpyAsync(..., a default stream)"),
          (8, "cudaMemcpyAsync(..., a default stream)"),
          (9, "cudaMemcpyAsync(..., a default stream)"),
          (10, "cudaMemcpyAsync(..., a default stream)"),
          (11, "cudaMemcpyAsync(..., a default stream)")]),
        ("an asynchronous form on a stream cast to the type of a lane's",
         "cudaMemcpyAsync(d, h, n, cudaMemcpyHostToDevice, (cudaStream_t)lane);\n", []),
        ("an asynchronous form whose stream is a call of its own",
         "cudaMemsetAsync(d, 0, n, (f(g())));\n", []),
        ("a name that ends like a plant's and is not one",
         "mycudaMemset(d, 0, n);\nx_cudaMemcpy(d, h, n, cudaMemcpyHostToDevice);\n", []),
        ("plants named in a raw string only, and one after it",
         'auto s = R"x(cudaMemset(d, 0, n); " } { )x";\ncudaMemset(d, 0, n);\n',
         [(2, "cudaMemset(...)")]),
        ("a raw string with each prefix of a literal, and a plant after it",
         'auto a = u8R"x(cudaMemset(d, 0, n))x";\nauto b = uR"(cudaMemset(d, 0, n))";\n'
         'auto c = UR"(cudaMemset(d, 0, n))";\nauto d = LR"(cudaMemset(d, 0, n))";\n'
         'cudaMemset(d, 0, n);\n',
         [(5, "cudaMemset(...)")]),
        ("an identifier that ends in R, before a string of the ordinary kind, and a plant after it",
         'auto s = MY_R"(x);\ncudaMemset(d, 0, n);\n', [(2, "cudaMemset(...)")]),
        ("a raw string with a quote in its body and a plant after that quote inside it",
         'cudaMemset(d, 0, n);\nauto s = R"x(a " b cudaMemset(e, 0, n); c )x";\n',
         [(1, "cudaMemset(...)")]),
        ("a raw string with each prefix of a literal, a quote in its body and a plant after the quote",
         'auto a = u8R"x(p " q cudaMemset(d, 0, n); r )x";\n'
         'auto b = uR"x(p " q cudaMemset(d, 0, n); r )x";\n'
         'auto c = UR"x(p " q cudaMemset(d, 0, n); r )x";\n'
         'auto d = LR"x(p " q cudaMemset(d, 0, n); r )x";\n',
         []),
        ("a raw string with a delimiter of sixteen characters, a quote in its body and a plant after the quote",
         'auto s = R"abcdefghijklmnop(p " q cudaMemset(d, 0, n); r )abcdefghijklmnop";\n'
         'cudaMemset(e, 0, n);\n',
         [(2, "cudaMemset(...)")]),
        ("a read-back with blanks before its closing parenthesis, and one with a comment there",
         "cudaMemcpy(h, d, n, cudaMemcpyDeviceToHost );\ncudaMemcpy(h, d, n, cudaMemcpyDeviceToHost /* read */);\n",
         []),
        ("a copy into a symbol that names the kind of a read-back, and a read from a symbol",
         "cudaMemcpyToSymbol(sym, src, n, 0, cudaMemcpyDeviceToHost);\n"
         "cudaMemcpyFromSymbol(dst, sym, n, 0, cudaMemcpyDeviceToHost);\n",
         [(1, "cudaMemcpyToSymbol(...)")]),
    ]
    failures = 0
    for name, code, expected in cases:
        got = [(line, what) for line, what, _joined in plants_of("t.cc", code)]
        if got != expected:
            failures += 1
            print(f"self-test failed, {name}: expected {expected}, got {got}")
    # The files the rule reads (the suffix in any case: a.C and a.CC are
    # C++ to GCC).
    wanted = ["a.c", "b.cc", "c.cpp", "d.cu", "e.cuh", "f.h", "g.hh", "i.hpp",
              "o.C", "p.CC"]
    got = source_files(wanted + ["j.txt", "k.py", "l.md", "m.cmake", "n.cxx",
                                 "external/n.cc"])
    if got != wanted:
        failures += 1
        print(f"self-test failed, the source files: expected {wanted}, got {got}")
    # The rules of a file: every plant of a helper is joined after it, in
    # its function, by a wait of the stream it was made on or of the
    # device, and a non-helper must not plant at all.
    helper = HELPERS[0]
    joined = "int b() {\ncudaMemcpy(d, h, n, cudaMemcpyHostToDevice);\nreturn cudaStreamSynchronize(0);\n}\n"
    rule_cases = [
        ("a joined helper", {helper: "int a() {\ncudaMemset(d, 0, n);\nif (cudaStreamSynchronize(0)) {}\nreturn 0;\n}\n"}, []),
        ("a helper whose last plant has no join", {helper: "cudaMemcpy(d, h, n, cudaMemcpyHostToDevice);\ncudaStreamSynchronize(0);\ncudaMemset(d, 0, n);\n"}, ["does not join"]),
        ("a helper that joins only before its plant", {helper: "cudaStreamSynchronize(0);\ncudaMemset(d, 0, n);\n"}, ["does not join"]),
        ("a helper joined with a stream of its own, not the legacy stream", {helper: "int a() {\ncudaMemset(d, 0, n);\ncudaStreamSynchronize(lane);\nreturn 0;\n}\n"}, ["does not join"]),
        ("a helper joined with NULL, with nullptr, and by the device", {helper: "int a() {\ncudaMemset(d, 0, n);\nreturn cudaStreamSynchronize(NULL);\n}\nint b() {\ncudaMemset(d, 0, n);\ncudaStreamSynchronize(nullptr);\nreturn 0;\n}\nint c() {\ncudaMemset(d, 0, n);\ncudaDeviceSynchronize();\nreturn 0;\n}\n"}, []),
        ("a helper whose function lost its join to a later function's", {helper: "int a() {\nreturn cudaMemset(d, 0, n);\n}\n" + joined}, ["does not join"]),
        ("two plants that one join follows", {helper: "int a() {\ncudaMemset(d, 0, n);\ncudaMemcpy(d, h, n, cudaMemcpyHostToDevice);\nreturn cudaStreamSynchronize(0);\n}\n"}, []),
        ("a helper whose plant on the per-thread stream is followed by a legacy plant and a wait of the legacy stream",
         {helper: "int a() {\ncudaMemsetAsync(d, 0, n, cudaStreamPerThread);\ncudaMemset(e, 0, n);\nreturn cudaStreamSynchronize(0);\n}\n"},
         ["does not join after its plant: " + helper + ":2: cudaMemsetAsync(..., a default stream)"]),
        ("a helper whose legacy plant is followed by a plant on the per-thread stream and its wait",
         {helper: "int a() {\ncudaMemset(d, 0, n);\ncudaMemsetAsync(e, 0, n, cudaStreamPerThread);\nreturn cudaStreamSynchronize(cudaStreamPerThread);\n}\n"},
         ["does not join after its plant: " + helper + ":2: cudaMemset(...)"]),
        ("a helper with a plant on each default stream and a wait of the device",
         {helper: "int a() {\ncudaMemsetAsync(d, 0, n, cudaStreamPerThread);\ncudaMemset(e, 0, n);\nreturn cudaDeviceSynchronize();\n}\n"},
         []),
        ("a helper whose function plants twice and joins neither: both plants are named",
         {helper: "int a() {\ncudaMemset(d, 0, n);\ncudaMemset(e, 0, n);\nreturn 0;\n}\n"},
         ["does not join after its plant: " + helper + ":2: cudaMemset(...)",
          "does not join after its plant: " + helper + ":3: cudaMemset(...)"]),
        ("two functions, the first of which does not plant", {helper: joined + "int a() {\nreturn 0;\n}\n"}, []),
        ("a helper whose plant stands in a block of a lambda marked mutable or constexpr, joined after the block",
         {helper: "auto a = []() mutable {\nif (x) {\ncudaMemset(d, 0, n);\n}\ncudaStreamSynchronize(0);\n};\n"
                  "auto b = []() constexpr {\nif (x) {\ncudaMemset(d, 0, n);\n}\ncudaStreamSynchronize(0);\n};\n"},
         []),
        ("a helper in a namespace, whose first function lost its join", {helper: "namespace w {\nint a() {\nreturn cudaMemset(d, 0, n);\n}\n" + joined + "}\n"}, ["does not join"]),
        ("a helper in a class, whose member function joins", {helper: "struct W {\nint a() {\ncudaMemset(d, 0, n);\nreturn cudaStreamSynchronize(0);\n}\n};\n"}, []),
        ("a helper in a class, whose member function lost its join", {helper: "struct W {\nint a() {\ncudaMemset(d, 0, n);\n}\nint b() {\ncudaMemcpy(d, h, n, cudaMemcpyHostToDevice);\nreturn cudaStreamSynchronize(0);\n}\n};\n"}, ["does not join"]),
        ("a helper in a class whose base clause is a macro's call, whose member function joins",
         {helper: "struct W : BASES(A) {\nint a() {\ncudaMemset(d, 0, n);\nreturn cudaStreamSynchronize(0);\n}\n};\n"}, []),
        ("a helper in a class whose base clause is a macro's call, whose member function lost its join",
         {helper: "struct W : BASES(A, B) {\nint a() {\ncudaMemset(d, 0, n);\n}\nint b() {\ncudaMemcpy(d, h, n, cudaMemcpyHostToDevice);\nreturn cudaStreamSynchronize(0);\n}\n};\n"},
         ["does not join"]),
        ("a helper in a class whose base clause is a decltype, whose member function lost its join",
         {helper: "struct W : decltype(f()) {\nint a() {\ncudaMemset(d, 0, n);\n}\n" + joined + "};\n"},
         ["does not join"]),
        ("a helper in a class marked final, whose base clause is a macro's call, whose member function lost its join",
         {helper: "struct W final : BASES(A) {\nint a() {\ncudaMemset(d, 0, n);\n}\n" + joined + "};\n"},
         ["does not join"]),
        ("a helper in a class defined out of line, whose base clause is a macro's call, whose member function lost its join",
         {helper: "struct W::N : BASES(A) {\nint a() {\ncudaMemset(d, 0, n);\n}\n" + joined + "};\n"},
         ["does not join"]),
        ("a helper in a class with an attribute before its name, whose base clause is a macro's call, whose member function lost its join",
         {helper: "struct alignas(4) W : BASES(A) {\nint a() {\ncudaMemset(d, 0, n);\n}\n" + joined + "};\n"},
         ["does not join"]),
        ("a helper in a class with a square-bracket attribute before its name, whose base clause is a macro's call, whose member function lost its join",
         {helper: "struct [[deprecated]] W : BASES(A) {\nint a() {\ncudaMemset(d, 0, n);\n}\n" + joined + "};\n"},
         ["does not join"]),
        ("a helper in a class template's explicit specialization, whose base clause is a macro's call, whose member function lost its join",
         {helper: "template <>\nstruct W<int> : BASES(A) {\nint a() {\ncudaMemset(d, 0, n);\n}\n" + joined + "};\n"},
         ["does not join"]),
        ("a helper whose function is written with digraph braces", {helper: "int a() <%\ncudaMemset(d, 0, n);\nreturn cudaStreamSynchronize(0);\n%>\n"}, []),
        ("a helper whose digraph-braced function lost its join", {helper: "int a() <%\ncudaMemset(d, 0, n);\n%>\n"}, ["does not join"]),
        ("a helper whose digraph-braced function lost its join to a later digraph one's",
         {helper: "int a() <%\ncudaMemset(d, 0, n);\n%>\nint b() <%\ncudaMemcpy(d, h, n, cudaMemcpyHostToDevice);\nreturn cudaStreamSynchronize(0);\n%>\n"},
         ["does not join"]),
        ("a helper whose function is a template over a class, with a nested block",
         {helper: "template <class T>\nint a(T *d) {\nif (d) {\ncudaMemset(d, 0, n);\n}\nreturn cudaStreamSynchronize(0);\n}\n"},
         []),
        ("a helper whose function is a template over a class and lost its join",
         {helper: "template <class T>\nint a(T *d) {\nif (d) {\ncudaMemset(d, 0, n);\n}\nreturn 0;\n}\n"},
         ["does not join"]),
        ("a helper whose function returns a type spelled with its keyword",
         {helper: "struct S f() {\ncudaMemset(d, 0, n);\nreturn cudaStreamSynchronize(0);\n}\n"}, []),
        ("a helper whose function returns a pointer to a type spelled with its keyword, and lost its join",
         {helper: "struct S *f() {\ncudaMemset(d, 0, n);\nreturn 0;\n}\n" + joined},
         ["does not join"]),
        ("a helper whose function has a trailing return type with parentheses nested in it, with a nested block",
         {helper: "template <class T>\nauto a(T x) -> decltype(x.f())::type {\nif (d) {\ncudaMemset(d, 0, n);\n}\nreturn cudaStreamSynchronize(0);\n}\n"},
         []),
        ("a helper whose function has a trailing return type naming a template argument in parentheses",
         {helper: "auto a(F f) -> std::result_of<F(int)>::type {\ncudaMemset(d, 0, n);\nreturn cudaStreamSynchronize(0);\n}\n"},
         []),
        ("a helper whose constructor initialises a member through a call, with a nested block",
         {helper: "W::W() : x_(1), y_(f(2)) {\nif (d) {\ncudaMemset(d, 0, n);\n}\ncudaStreamSynchronize(0);\n}\n"},
         []),
        ("a helper whose constructor initialises a member through a call and lost its join",
         {helper: "W::W() : x_(1) {\ncudaMemset(d, 0, n);\n}\n" + joined},
         ["does not join"]),
        ("a helper in a class whose header names a template argument in parentheses, whose member lost its join",
         {helper: "template <class T>\nstruct W : public B<f(1)> {\nint a() {\ncudaMemset(d, 0, n);\n}\nint b() {\ncudaMemcpy(d, h, n, cudaMemcpyHostToDevice);\nreturn cudaStreamSynchronize(0);\n}\n};\n"},
         ["does not join"]),
        ("a helper whose function has a trailing return type in parentheses alone",
         {helper: "auto a() -> decltype(f()) {\ncudaMemset(d, 0, n);\nreturn cudaStreamSynchronize(0);\n}\n"},
         []),
        ("a helper in an inline namespace, whose first function lost its join",
         {helper: "inline namespace w {\nint a() {\ncudaMemset(d, 0, n);\n}\n" + joined + "}\n"},
         ["does not join"]),
        ("a helper in a class defined through a typedef, whose member lost its join",
         {helper: "typedef struct {\nint a() {\ncudaMemset(d, 0, n);\n}\nint b() {\ncudaMemcpy(d, h, n, cudaMemcpyHostToDevice);\nreturn cudaStreamSynchronize(0);\n}\n} W;\n"},
         ["does not join"]),
        ("a helper in a class template, whose member lost its join",
         {helper: "template <class T>\nstruct W {\nint a() {\ncudaMemset(d, 0, n);\n}\nint b() {\ncudaMemcpy(d, h, n, cudaMemcpyHostToDevice);\nreturn cudaStreamSynchronize(0);\n}\n};\n"},
         ["does not join"]),
        ("a helper in a namespace a macro opens, whose first function lost its join",
         {helper: "#define NS_BEGIN(x) namespace x {\nNS_BEGIN(w)\nint a() {\ncudaMemset(d, 0, n);\n}\n" + joined + "}\n"},
         ["does not join"]),
        ("a helper with a plant at file scope, which a later function's join does not join",
         {helper: "const bool x = (cudaMemset(d, 0, n), true);\n" + joined}, ["does not join"]),
        ("a helper that joins the legacy stream by its name",
         {helper: "int a() {\ncudaMemset(d, 0, n);\nreturn cudaStreamSynchronize(cudaStreamLegacy);\n}\n"}, []),
        ("a helper that joins the legacy stream spelled with its type",
         {helper: "int a() {\ncudaMemset(d, 0, n);\nreturn cudaStreamSynchronize((cudaStream_t)0);\n}\n"}, []),
        ("a helper that plants on the per-thread default stream and joins it",
         {helper: "int a() {\ncudaMemsetAsync(d, 0, n, cudaStreamPerThread);\nreturn cudaStreamSynchronize(cudaStreamPerThread);\n}\n"},
         []),
        ("a helper that plants on the per-thread default stream and joins another stream",
         {helper: "int a() {\ncudaMemsetAsync(d, 0, n, cudaStreamPerThread);\nreturn cudaStreamSynchronize(lane);\n}\n"},
         ["does not join"]),
        ("a helper that plants on the per-thread default stream and joins the legacy stream",
         {helper: "int a() {\ncudaMemsetAsync(d, 0, n, cudaStreamPerThread);\nreturn cudaStreamSynchronize(0);\n}\n"},
         ["does not join"]),
        ("a helper that plants synchronously and joins the per-thread default stream alone",
         {helper: "int a() {\ncudaMemset(d, 0, n);\nreturn cudaStreamSynchronize(cudaStreamPerThread);\n}\n"},
         ["does not join"]),
        ("a helper that plants on the per-thread default stream and joins the device",
         {helper: "int a() {\ncudaMemsetAsync(d, 0, n, cudaStreamPerThread);\nreturn cudaDeviceSynchronize();\n}\n"},
         []),
        ("a helper that joins the legacy stream as a cast of an operand in parentheses",
         {helper: "int a() {\ncudaMemset(d, 0, n);\nreturn cudaStreamSynchronize((cudaStream_t)(0));\n}\n"}, []),
        ("a helper that joins the per-thread default stream spelled with its type",
         {helper: "int a() {\ncudaMemsetAsync(d, 0, n, cudaStreamPerThread);\nreturn cudaStreamSynchronize((cudaStream_t)cudaStreamPerThread);\n}\n"},
         []),
        ("a helper that joins the per-thread default stream as an operand in parentheses",
         {helper: "int a() {\ncudaMemsetAsync(d, 0, n, cudaStreamPerThread);\nreturn cudaStreamSynchronize((cudaStreamPerThread));\n}\n"},
         []),
        ("a helper that joins the per-thread default stream as a cast of an operand in parentheses",
         {helper: "int a() {\ncudaMemsetAsync(d, 0, n, cudaStreamPerThread);\nreturn cudaStreamSynchronize((cudaStream_t)(cudaStreamPerThread));\n}\n"},
         []),
        ("a helper that joins the legacy stream as a cast in parentheses",
         {helper: "int a() {\ncudaMemset(d, 0, n);\nreturn cudaStreamSynchronize(((cudaStream_t)0));\n}\n"},
         []),
        ("a helper that joins the legacy stream as a cast in parentheses of an operand in parentheses",
         {helper: "int a() {\ncudaMemset(d, 0, n);\nreturn cudaStreamSynchronize(((cudaStream_t)(0)));\n}\n"},
         []),
        ("a helper that joins the per-thread default stream as a cast in parentheses",
         {helper: "int a() {\ncudaMemsetAsync(d, 0, n, cudaStreamPerThread);\nreturn cudaStreamSynchronize(((cudaStream_t)cudaStreamPerThread));\n}\n"},
         []),
        ("a helper whose function returns a type spelled with its keyword and joins in a nested block",
         {helper: "struct S f() {\nif (d) {\ncudaMemset(d, 0, n);\n}\ncudaStreamSynchronize(0);\n}\n"},
         []),
        ("a helper that plants on the legacy stream with its type in front and lost its join",
         {helper: "int a() {\ncudaMemsetAsync(d, 0, n, (cudaStream_t)0);\nreturn 0;\n}\n"},
         ["does not join"]),
        ("a helper that plants on the legacy stream, the cast in parentheses of its own, and joins",
         {helper: "int a() {\ncudaMemsetAsync(d, 0, n, ((cudaStream_t)(0)));\nreturn cudaStreamSynchronize(0);\n}\n"},
         []),
        ("a helper that plants so and lost its join",
         {helper: "int a() {\ncudaMemsetAsync(d, 0, n, ((cudaStream_t)(0)));\nreturn 0;\n}\n"},
         ["does not join"]),
        ("an asynchronous plant on the per-thread default stream outside a helper",
         {"t.cc": "cudaMemcpyAsync(d, h, n, cudaMemcpyHostToDevice, cudaStreamPerThread);\n"},
         ["outside the joined helpers"]),
        ("a helper in an extern \"C\" block, whose function lost its join",
         {helper: 'extern "C" {\nint a() {\nreturn cudaMemset(d, 0, n);\n}\n' + joined + "}\n"},
         ["does not join"]),
        ("a helper in a namespace that follows include directives, whose first function lost its join",
         {helper: "#include <x>\n#include <y>\n\nnamespace w {\nint a() {\ncudaMemset(d, 0, n);\n}\n"
          + joined + "}\n"},
         ["does not join"]),
        ("a helper whose functions have qualifiers after their parameter lists, with nested blocks",
         {helper: "int a() noexcept {\nif (d) {\ncudaMemset(d, 0, n);\n}\nreturn cudaStreamSynchronize(0);\n}\n"
          "int b() const & -> int {\nif (d) {\ncudaMemset(d, 0, n);\n}\nreturn cudaStreamSynchronize(0);\n}\n"},
         []),
        ("a helper whose qualified function lost its join",
         {helper: "int a() noexcept {\nif (d) {\ncudaMemset(d, 0, n);\n}\nreturn 0;\n}\n" + joined},
         ["does not join"]),
        ("a helper whose member functions end in override, in final and in a reference qualifier of their own, with nested blocks",
         {helper: "struct W {\nint a() override {\nif (d) {\ncudaMemset(d, 0, n);\n}\nreturn cudaStreamSynchronize(0);\n}\n"
                  "int b() final {\nif (d) {\ncudaMemset(d, 0, n);\n}\nreturn cudaStreamSynchronize(0);\n}\n"
                  "int c() && {\nif (d) {\ncudaMemset(d, 0, n);\n}\nreturn cudaStreamSynchronize(0);\n}\n};\n"},
         []),
        ("a helper whose function names one of the families without calling it",
         {helper: "int a() {\nauto *f = cudaMemcpy;\nreturn 0;\n}\n"},
         ["names one of the families without calling it: " + helper + ":2: cudaMemcpy, not called"]),
        ("a helper whose function names one of the families without calling it, and joins after",
         {helper: "int a() {\nauto *f = cudaMemcpy;\nreturn cudaStreamSynchronize(0);\n}\n"},
         ["names one of the families without calling it"]),
        ("a helper whose extern \"C\" function joins",
         {helper: 'extern "C" int a() {\ncudaMemset(d, 0, n);\nreturn cudaStreamSynchronize(0);\n}\n'},
         []),
        ("a helper whose join is written with a space before the parenthesis",
         {helper: "int a() {\ncudaMemset(d, 0, n);\nreturn cudaStreamSynchronize (0);\n}\n"}, []),
        ("a helper that joins the device with a space before the parenthesis",
         {helper: "int a() {\ncudaMemset(d, 0, n);\nreturn cudaDeviceSynchronize ();\n}\n"}, []),
        ("a helper whose join is another function's by its name",
         {helper: "int a() {\ncudaMemset(d, 0, n);\nreturn my_cudaStreamSynchronize(0);\n}\n"},
         ["does not join"]),
        ("a helper that joins an asynchronous plant on the legacy stream",
         {helper: "int a() {\ncudaMemsetAsync(d, 0, n, 0);\nreturn cudaStreamSynchronize(0);\n}\n"}, []),
        ("a helper whose asynchronous plant on the legacy stream lost its join",
         {helper: "int a() {\ncudaMemsetAsync(d, 0, n, 0);\nreturn 0;\n}\n"}, ["does not join"]),
        ("an asynchronous plant on the legacy stream outside a helper",
         {"t.cc": "cudaMemcpyAsync(d, h, n, cudaMemcpyHostToDevice, 0);\n"},
         ["outside the joined helpers"]),
        ("a helper that plants without naming the stream, and joins",
         {helper: "int a() {\ncudaMemsetAsync(d, 0, n);\nreturn cudaStreamSynchronize(0);\n}\n"}, []),
        ("a helper that plants without naming the stream, and does not join",
         {helper: "int a() {\ncudaMemcpyAsync(d, h, n, cudaMemcpyHostToDevice);\nreturn 0;\n}\n" + joined},
         ["does not join after its plant: " + helper + ":2: cudaMemcpyAsync(..., the stream left out)"]),
        ("a helper whose wait of the legacy stream precedes its plant that leaves the stream out",
         {helper: "int a() {\ncudaStreamSynchronize(0);\ncudaMemsetAsync(d, 0, n);\n}\n"}, ["does not join"]),
        ("an asynchronous plant that leaves its stream out, outside a helper",
         {"t.cc": "cudaMemcpyAsync(d, h, n, cudaMemcpyHostToDevice);\n"}, ["outside the joined helpers"]),
        ("a helper that plants without naming the stream, after an argument holding a template's comma, and joins",
         {helper: "int a() {\ncudaMemcpyAsync(Foo<int, long>::ptr, h, n, cudaMemcpyHostToDevice);\nreturn cudaStreamSynchronize(0);\n}\n"},
         []),
        ("a helper that plants without naming the stream, after an argument holding a template's comma, and does not join",
         {helper: "int a() {\ncudaMemcpyAsync(Foo<int, long>::ptr, h, n, cudaMemcpyHostToDevice);\nreturn 0;\n}\n" + joined},
         ["does not join after its plant: " + helper + ":2: cudaMemcpyAsync(..., the stream left out)"]),
        ("an asynchronous plant that leaves its stream out after an argument holding a template's comma, outside a helper",
         {"t.cc": "cudaMemcpyAsync(Foo<int, long>::ptr, h, n, cudaMemcpyHostToDevice);\n"},
         ["outside the joined helpers"]),
        ("a helper whose member function is volatile, and one whose noexcept names its expression, with nested blocks",
         {helper: "struct W {\nint a() volatile {\nif (d) {\ncudaMemset(d, 0, n);\n}\nreturn cudaStreamSynchronize(0);\n}\n};\n"
                  "int b() noexcept(false) {\nif (d) {\ncudaMemset(d, 0, n);\n}\ncudaStreamSynchronize(0);\n}\n"},
         []),
        ("a read-back outside a helper", {"t.cc": "cudaMemcpy(h, d, n, cudaMemcpyDeviceToHost);\n"}, []),
        ("a plant outside a helper", {"t.cc": "cudaMemcpy(d, h, n, cudaMemcpyHostToDevice);\n"}, ["outside the joined helpers"]),
        ("a plant in a legacy-stream test", {LEGACY_STREAM_TESTS + "t.cc": "cudaMemset(d, 0, n);\ncudaStreamCreate(&s);\n"}, []),
        ("a non-blocking stream in a legacy-stream test", {LEGACY_STREAM_TESTS + "t.cc": "cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);\n"}, ["names a non-blocking stream"]),
        ("a legacy-stream test that names a non-blocking stream in a comment and in a string only",
         {LEGACY_STREAM_TESTS + "t.cc": '// cudaStreamNonBlocking\nconst char *s = "cudaStreamNonBlocking";\ncudaStreamCreate(&s);\n'},
         []),
        ("a legacy-stream test that names the per-thread default stream",
         {LEGACY_STREAM_TESTS + "t.cc": "cudaMemsetAsync(d, 0, n, cudaStreamPerThread);\n"},
         ["names the per-thread default stream"]),
        ("a legacy-stream test that names a non-blocking stream and the per-thread default stream",
         {LEGACY_STREAM_TESTS + "t.cc": "cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);\n"
                                        "cudaMemsetAsync(d, 0, n, cudaStreamPerThread);\n"},
         ["names a non-blocking stream", "names the per-thread default stream"]),
        ("a legacy-stream test that names the per-thread default stream in a comment and in a string only",
         {LEGACY_STREAM_TESTS + "t.cc": '// cudaStreamPerThread\nconst char *s = "cudaStreamPerThread";\ncudaStreamCreate(&s);\n'},
         []),
    ]
    # Each error says a text expected, and each text expected is said by
    # an error.
    for name, files, expected in rule_cases:
        errors, _summary = check(files, whole_tree=False)
        if (len(errors) != len(expected)
                or not all(any(e in err for e in expected) for err in errors)
                or not all(any(e in err for err in errors) for e in expected)):
            failures += 1
            print(f"self-test failed, {name}: expected errors containing {expected}, got {errors}")
    # The rules of a whole tree: both helpers are there and plant, and
    # the exempt directory is there.
    helpers = {HELPERS[0]: joined, HELPERS[1]: joined}
    tree_cases = [
        ("a tree with both helpers and the exempt directory",
         dict(helpers, **{LEGACY_STREAM_TESTS + "t.cc": "cudaMemset(d, 0, n);\n", "x.cc": "int x;\n"}), []),
        ("a helper missing from the tree",
         {HELPERS[1]: joined, LEGACY_STREAM_TESTS + "t.cc": "int x;\n"}, ["is not in the tree"]),
        ("a helper that plants nothing",
         dict(helpers, **{HELPERS[0]: "int a() {\nreturn 0;\n}\n", LEGACY_STREAM_TESTS + "t.cc": "int x;\n"}),
         ["plants nothing"]),
        ("the exempt directory missing from the tree", dict(helpers), ["is not in the tree"]),
    ]
    for name, files, expected in tree_cases:
        errors, _summary = check(files, whole_tree=True)
        if (len(errors) != len(expected)
                or not all(any(e in err for e in expected) for err in errors)
                or not all(any(e in err for err in errors) for e in expected)):
            failures += 1
            print(f"self-test failed, {name}: expected errors containing {expected}, got {errors}")
    # The command itself, on trees of its own under the temporary directory
    # of the system: the exit status, the modes, and the rules of the tree
    # that only a run without paths applies. (A path argument is the file
    # of the case's tree, under PATH:; ABOVE: names a file outside every
    # tree, under the temporary root. The last field is the directory of
    # the tree the command runs in, "" for its root; None makes the tree no
    # repository and runs in its root.)
    script = os.path.abspath(__file__)
    plant = "cudaMemcpy(d, h, n, cudaMemcpyHostToDevice);\n"
    read_back = "cudaMemcpy(h, d, n, cudaMemcpyDeviceToHost);\n"
    sound = dict(helpers, **{LEGACY_STREAM_TESTS + "t.cc": "cudaMemset(d, 0, n);\n"})
    here = "read-backs left as direct calls: 0"
    command_cases = [
        ("a tree that plants outside a helper", [], dict(sound, **{"t.cc": plant}),
         1, ["STDERR:outside the joined helpers"], ""),
        ("a tree that holds the rule", [], sound, 0,
         ["STDOUT:" + here,
          "STDOUT:plants in the joined helpers: " + HELPERS[0] + " 1, " + HELPERS[1] + " 1",
          f"STDOUT:plants in the legacy-stream tests ({LEGACY_STREAM_TESTS}): 1"], ""),
        ("a tree that holds the rule and a read-back outside the helpers", [],
         dict(sound, **{"t.cc": read_back}), 0, ["STDOUT:read-backs left as direct calls: 1"], ""),
        ("a tree whose helper and legacy-stream test hold a read-back: the summary counts them",
         [], dict(sound, **{HELPERS[0]: joined + read_back,
                            LEGACY_STREAM_TESTS + "t.cc": read_back}), 0,
         ["STDOUT:read-backs left as direct calls: 2"], ""),
        ("a tree without the helpers", [], {LEGACY_STREAM_TESTS + "t.cc": "int x;\n"},
         1, ["STDERR:is not in the tree"], ""),
        ("a plant given as a path", ["PATH:t.cc"], {"t.cc": plant}, 1,
         ["STDERR:outside the joined helpers"], ""),
        ("one helper given as a path: the tree is not checked", ["PATH:" + helper],
         {helper: joined}, 0, ["STDOUT:" + here], ""),
        ("an unjoined helper given as a path", ["PATH:" + helper],
         {helper: "int a() {\ncudaMemset(d, 0, n);\nreturn 0;\n}\n"}, 1, ["STDERR:does not join"], ""),
        ("a plant listed", ["--list", "PATH:t.cc"], {"t.cc": plant}, 0, ["STDOUT:NOT IN A HELPER"], ""),
        ("a read-back listed", ["--list", "PATH:t.cc"], {"t.cc": read_back}, 0,
         ["STDOUT:t.cc:1: read-back"], ""),
        ("a helper given as a path and listed: its plants are a helper's",
         ["--list", "PATH:" + helper], {helper: joined}, 0,
         ["STDOUT:[join after: True] -> helper"], ""),
        ("a legacy-stream test listed", ["--list", "PATH:" + LEGACY_STREAM_TESTS + "t.cc"],
         {LEGACY_STREAM_TESTS + "t.cc": "cudaMemset(d, 0, n);\n"}, 0,
         ["STDOUT:[join after: False] -> legacy-stream test"], ""),
        ("a tree read from a directory of it", [], dict(sound, **{"tools/keep.txt": "x\n"}),
         0, ["STDOUT:" + here], "tools"),
        ("a tree that plants in a tree the rule does not read",
         [], dict(sound, **{"external/e.cc": plant}), 0, ["STDOUT:" + here], ""),
        ("a tree that plants in a file of a suffix the rule does not read",
         [], dict(sound, **{"t.cxx": plant}), 0, ["STDOUT:" + here], ""),
        ("a tree that plants in a tree whose name begins as the skipped one does",
         [], dict(sound, **{"externalize/t.cc": plant}), 1,
         ["STDERR:outside the joined helpers", "STDERR:externalize/t.cc"], ""),
        ("no repository around", [], sound, 1, ["STDERR:check_sync_plants: no tracked file to read"], None),
        ("a repository that tracks no file", [], {}, 1, ["STDERR:check_sync_plants: no tracked file to read"], ""),
        ("a repository that tracks no file, in the listing mode", ["--list"], {}, 1,
         ["STDERR:check_sync_plants: no tracked file to read"], ""),
        ("a file outside the tree given as a path", ["ABOVE:outside.cc"], sound, 1,
         ["STDERR:outside the joined helpers", "STDERR:{ROOT}/outside.cc"], ""),
        ("a path that cannot be read", ["PATH:nope.cc"], sound, 1,
         ["STDERR:check_sync_plants: ", "STDERR:nope.cc: No such file or directory"], ""),
        ("paths of which none is a source the rule reads", ["PATH:t.txt"],
         dict(sound, **{"t.txt": "x\n"}), 1,
         ["STDERR:check_sync_plants: none of the paths given is a source file"], ""),
        ("a path that cannot be read, in the listing mode", ["--list", "PATH:nope.cc"],
         sound, 1, ["STDERR:check_sync_plants: ", "STDERR:nope.cc: No such file or directory"], ""),
    ]
    with tempfile.TemporaryDirectory() as root:
        with open(os.path.join(root, "outside.cc"), "w") as handle:
            handle.write(plant)
        for name, args, files, code_wanted, texts_wanted, run_from in command_cases:
            where = os.path.join(root, name.replace(" ", "_"))
            os.makedirs(os.path.join(where, LEGACY_STREAM_TESTS))
            for path, text in files.items():
                full = os.path.join(where, path)
                os.makedirs(os.path.dirname(full), exist_ok=True)
                with open(full, "w") as handle:
                    handle.write(text)
            if not args and run_from is not None:
                # Tracked files, as the checkout of a job has them.
                subprocess.run(["git", "init", "-q", where], check=True)
                subprocess.run(["git", "-C", where, "add", "."], check=True)
            real_args = [os.path.join(where, arg[5:]) if arg.startswith("PATH:")
                         else os.path.join(root, arg[6:]) if arg.startswith("ABOVE:")
                         else arg
                         for arg in args]
            done = subprocess.run([sys.executable, script, *real_args],
                                  cwd=os.path.join(where, run_from or ""),
                                  text=True, capture_output=True)
            # {ROOT} stands for the temporary root, which the case cannot
            # name. A text wanted names its stream, STDERR: or STDOUT: in
            # front, and is to be on that one alone: an error goes to the
            # standard error, a summary or a listing to the standard
            # output, and the other stream is empty.
            wanted = [t.replace("{ROOT}", root) for t in texts_wanted]
            to_stderr = [t.removeprefix("STDERR:") for t in wanted if t.startswith("STDERR:")]
            to_stdout = [t.removeprefix("STDOUT:") for t in wanted if t.startswith("STDOUT:")]
            if (done.returncode != code_wanted
                    or len(to_stderr) + len(to_stdout) != len(wanted)
                    or not all(t in done.stderr for t in to_stderr)
                    or not all(t in done.stdout for t in to_stdout)
                    or (to_stderr and done.stdout) or (to_stdout and done.stderr)):
                failures += 1
                print(f"self-test failed, the command on {name}: expected exit {code_wanted} "
                      f"with {texts_wanted}, got exit {done.returncode}, "
                      f"stdout {done.stdout!r} and stderr {done.stderr!r}")
    if failures:
        print(f"check_sync_plants: {failures} self-test case(s) failed", file=sys.stderr)
        return 1
    print(f"check_sync_plants: {len(cases) + 1 + len(rule_cases) + len(tree_cases) + len(command_cases)} "
          "self-test cases passed")
    return 0


def main(argv: list[str]) -> int:
    if argv and argv[0] == "--self-test":
        return self_test()
    paths = argv[1:] if argv and argv[0] == "--list" else argv
    listing_mode = argv[:1] == ["--list"]
    # A path given is read where it stands and named by its path from the
    # root of the repository where it is in it, as the tracked files are (a
    # helper is known by that name); one outside it, by the path as given.
    root = repo_root()
    listed = []
    if not paths:
        listed = tracked(root)
        if not listed:
            print("check_sync_plants: no tracked file to read: run it inside "
                  "a repository that has tracked files, or name the files to "
                  "check", file=sys.stderr)
            return 1
    files = {}
    for path in paths or [os.path.join(root, p) for p in listed]:
        name = os.path.relpath(os.path.abspath(path), root)
        if name.startswith(os.pardir + os.sep):
            name = path
        if name not in source_files([name]):
            continue
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as handle:
                files[name] = handle.read()
        except OSError as error:
            print(f"check_sync_plants: {path}: {error.strerror or error}",
                  file=sys.stderr)
            return 1
    if paths and not files:
        print("check_sync_plants: none of the paths given is a source file "
              "the rule reads", file=sys.stderr)
        return 1
    if listing_mode:
        listing(files)
        return 0
    errors, summary = check(files, whole_tree=not argv)
    if errors:
        for error in errors:
            print(error, file=sys.stderr)
        return 1
    for line in summary:
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
