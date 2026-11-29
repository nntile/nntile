# NNTile C++ Style Guide

This document describes the C++ coding style used in the NNTile project. All code contributions should follow these conventions.

## File Headers

Every source file must start with a copyright/license header:

```cpp
/*! @copyright (c) 2022-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *                 2023-present Artificial Intelligence Research Institute
 *                              (AIRI), Russia. All rights reserved.
 *
 * NNTile is software framework for fast training of big neural networks on
 * distributed-memory heterogeneous systems with GPU acceleration.
 *
 * @file path/to/file.hh
 * Brief description of the file
 *
 * @version 2.0.0
 * */
```

For CMakeLists.txt files, use `#` instead of `/*!`:

```cmake
# @copyright (c) 2022-present Skolkovo Institute of Science and Technology
#                              (Skoltech), Russia. All rights reserved.
#                2023-present Artificial Intelligence Research Institute
#                              (AIRI), Russia. All rights reserved.
#
# NNTile is software framework for fast training of big neural networks on
# distributed-memory heterogeneous systems with GPU acceleration.
#
# @file path/to/CMakeLists.txt
# Brief description
#
# @version 2.0.0
```

The header version is the product version: **2.0.0** for every authored
file. Exceptions are limited to vendored dependencies under `external/`,
license files, binary assets, JSON data/config files (which cannot carry
comments), and files that already carry a third-party license plus an
SPDX identifier and the `@version 2.0.0` marker (currently
`cmake/CodeCoverage.cmake`). `tools/check_headers.py` enforces this in CI.

## Includes

- Use quotes for local includes: `#include "nntile/tensor/tensor.hh"`
- Use angle brackets for system/standard library includes: `#include <vector>`
- Group includes logically (system headers, then local headers)

## Namespaces

- Use nested namespace syntax: `namespace nntile::tensor`
- Always close namespaces with a comment: `} // namespace nntile::tensor`
- Use `//!` for namespace documentation comments

## Naming Conventions

- **Functions**: lowercase with underscores (e.g., `gemm_check`, `gemm_async`)
- **Classes/Structs**: PascalCase (e.g., `Tensor`, `TensorTraits`, `TensorGraph`)
- **Enums**: PascalCase for enum name, UPPER_CASE for values (e.g., `enum class OpType { GEMM, GELU }`)
- **Variables**: lowercase with underscores (e.g., `tensor_shape`, `batch_ndim`)
- **Constants**: UPPER_CASE with underscores (e.g., `MAX_DIM`)
- **Template parameters**: Single uppercase letter (e.g., `T`, `U`)

## Formatting

### Braces

- Allman braces: `{` and `}` on their own lines for functions, classes,
  namespaces, and control structures:
```cpp
void function_name()
{
    // code
}

if(condition)
{
    // code
}
```

### Indentation

- Use 4 spaces for indentation (no tabs)
- Continuation lines should align with the opening parenthesis or use 4-space indentation

### Spacing

- Spaces around operators: `a + b`, `a == b`
- Spaces after commas: `func(a, b, c)`
- No space after opening parenthesis or before closing parenthesis: `func(a, b)`
- Spaces around control flow keywords: `if(condition)`, `for(Index i = 0; i < n; ++i)`

### Function Parameters

- Align parameters when they wrap to multiple lines:
```cpp
void gemm(Scalar alpha, const TransOp &transA, const Tensor<T> &A,
        const TransOp &transB, const Tensor<T> &B, Scalar beta,
        const Tensor<T> &C, Index ndim, Index batch_ndim)
```

### Line Length

- Maximum line length is 79 characters
- Break long lines at logical points (operators, commas, etc.)
- Indent continuation lines appropriately
- Prefer BLACK style for function calls that exceed line length:
```cpp
auto x = long_function_name(
    argument_number_1,
    argument_number_2_as_a_function(
        arg1, arg2, arg3
    )
);
```

## Comments

- Use `//!` for documentation comments (Doxygen-style)
- Use `//` for regular comments
- Place documentation comments immediately before the item being documented
- Use `/*! ... */` for multi-line documentation blocks

Example:
```cpp
//! Check if tensors match gemm
void gemm_check(const TransOp &transA, const TensorTraits &A,
        const TransOp &transB, const TensorTraits &B, const TensorTraits &C,
        Index ndim, Index batch_ndim)
```

## Control Flow

- Use braces for all control structures, even single-line bodies
- Prefer `++i` over `i++` in loops
- Use `Index` type for loop indices and dimensions

Example:
```cpp
for(Index i = 0; i < ndim; ++i)
{
    if(condition)
    {
        // code
    }
}
```

## Switch Statements

- Always include a `default` case or comment explaining why it's omitted
- Use `switch(enum_value.value)` pattern when accessing enum values
- Comment out unused cases rather than omitting them:
```cpp
switch(transA.value)
{
    case TransOp::NoTrans:
        // code
        break;
    // This parameter was already checked in gemm_check_opA_opB
    //case TransOp::Trans:
    default:
        // code
        break;
}
```

## Error Handling

- Use `std::runtime_error` or `std::invalid_argument` for errors
- Provide descriptive error messages
- Check preconditions at function entry

Example:
```cpp
if(ndim < 0)
{
    throw std::runtime_error("ndim < 0");
}
```

## Template Instantiations

- Place explicit template instantiations at the end of `.cc` files
- Use consistent formatting:
```cpp
// Explicit instantiation
template
void gemm<fp32_t>(Scalar alpha, const TransOp &transA,
        const Tensor<fp32_t> &A,
        const TransOp &transB, const Tensor<fp32_t> &B, Scalar beta,
        const Tensor<fp32_t> &C, Index ndim, Index batch_ndim);
```

## Data Types

- Use NNTile type aliases: `fp32_t`, `fp64_t`, `fp16_t`, `bf16_t`, `Index`, `Scalar`
- Support all standard data types when implementing operations (FP32, FP64, FP32_FAST_TF32, FP32_FAST_FP16, FP32_FAST_BF16, FP16, BF16)

## NNHaul Integration

- **Never use raw pointers** for data that NNHaul manages
- Use NNHaul handles and tile acquisition/release patterns
- Operations are asynchronous by default; provide both `*_async` and blocking versions

Example:
```cpp
auto &tile = runtime.get_tile<fp32_t>(node);
auto tile_local = tile.acquire(ACCESS_W);
// ... use tile_local ...
tile_local.release();
```

## GEMM Operations

- Use `gemm` (not `matmul`) for matrix multiplication operations
- Follow BLAS convention: `C = alpha * op(A) * op(B) + beta * C`
- Always include `alpha` and `beta` parameters
- Use `ndim` and `batch_ndim` parameters from the logical graph, don't hardcode them

## Code Organization

- Separate interface (`.hh`) and implementation (`.cc`) files
- Group related functions together
- Use static helper functions for internal operations
- Keep functions focused and single-purpose

## CMake Style

- Use `#` for comments in CMakeLists.txt
- Include license header at the top
- Use consistent indentation (4 spaces)
- Group related targets together


## Canonical formatting (clang-format and review checklist)

`.clang-format` at the repository root is the canonical profile. The rules
below are what reviewers enforce; keep `.clang-format` and this section
aligned when either changes.

- **Line length**: at most **79 characters**, including comments and
  punctuation.
- **Indentation**: 4 spaces per level; no tabs. Continuation expressions
  indent one level past the start of the statement, and must not mix styles
  within a file.
- **Braces**: Allman for `if`, `for`, `while`, `else`, `switch`, `try`,
  `struct`, `class`, `enum class`, namespaces, and functions.
- **Includes**: associated header first in a `.cpp`, then project headers,
  third-party headers, standard library; `#pragma once` as the tree uses.
- **Classes/structs**: access order `public` -> `protected` -> `private`
  (omit empty); within a section: nested types/aliases, static constants,
  constructors/destructor/assignment, methods (overloads grouped), static
  methods, data members.
- **const**: prefer east const (`T const`, `T const&`, `T const*`); keep `*`
  and `&` spacing consistent within the file.
- **Long calls**: keep `(` on the callee line, put the first argument on the
  next line indented one level, and if needed one argument per line with a
  trailing comma and `)` on its own line.
- **Long conditions**: break before `&&` / `||`, so the continuation starts
  with the operator.
- **Constructor initializer lists**: `:` after the parameter list, one
  initializer per line with a trailing comma, then the Allman `{`.
- **Files end with a newline**; no trailing whitespace.

Checklist before finishing an edit:

- [ ] No line longer than 79 characters.
- [ ] 4-space indent, no tabs.
- [ ] Allman braces and wrapped calls/conditions as above.
- [ ] Includes grouped and ordered.
- [ ] Class member order and east const followed.
- [ ] File ends with a newline.
