/*! @copyright (c) 2022-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *
 * @file include/nntile/nnhaul/codelet.hh
 * NNHaul codelet wrapper and ``nnhaul::insert`` helpers.
 * @version 2.0.0
 */

#pragma once

#include <nntile/base_types.hh>
#include <nntile/data_access.hh>
#include <nntile/defs.h>

#include <nnhaul/nnhaul.hh>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace nntile::nnhaul
{

inline std::uint64_t fnv1a(
    void const *data,
    std::size_t size,
    std::uint64_t hash) noexcept
{
    unsigned char const *bytes =
        static_cast<unsigned char const *>(data);
    for (std::size_t i = 0; i < size; ++i)
    {
        hash ^= static_cast<std::uint64_t>(bytes[i]);
        hash *= 1099511628211ull;
    }
    return hash;
}

template<typename T>
T *buf_as(void **buffers, int index) noexcept
{
    return static_cast<::nnhaul::Buffer *>(buffers[index])->get_ptr<T>();
}

/*! Chunked view of one NNHaul buffer for flat (elementwise) kernels.
 *
 * A flat kernel that maps a function over the first nelems elements of
 * a buffer can be decomposed into per-chunk kernel calls: chunk i
 * holds elems(i) contiguous elements at flat element offset
 * i * elems(0). An unchunked buffer is the degenerate single-chunk
 * case, so the same code serves both layouts.
 * */
template<typename T>
struct BufChunks
{
    ::nnhaul::Buffer *buf = nullptr;
    std::size_t chunk = 0; //!< Current chunk of the flat piece walk.
    std::size_t used = 0; //!< Elements consumed inside the current chunk.

    explicit BufChunks(::nnhaul::Buffer *buf_): buf(buf_)
    {
    }

    //! Number of device chunks (1 for an unchunked buffer).
    std::size_t count() const
    {
        return buf->chunk_count();
    }

    //! Typed view of chunk i's device memory.
    T *ptr(std::size_t i) const
    {
        return buf->get_chunk_ptr<T>(i);
    }

    //! Contiguous elements held by chunk i (the tail may be shorter).
    std::size_t elems(std::size_t i) const
    {
        return buf->chunk_bytes(i) / sizeof(T);
    }

    //! Elements still unread in the current chunk of the piece walk.
    std::size_t remain() const
    {
        return elems(chunk) - used;
    }

    //! Typed view of the walk's current position (chunk start + used).
    T *cur() const
    {
        return ptr(chunk) + used;
    }

    //! Consume n elements of the current chunk, stepping to the next
    //! chunk when this one is exhausted.
    void bump(std::size_t n)
    {
        used += n;
        if (used >= elems(chunk) && chunk + 1 < count())
        {
            ++chunk;
            used = 0;
        }
    }
};

//! Chunked view of codelet buffer index (see BufChunks).
template<typename T>
BufChunks<T> buf_chunks(void **buffers, int index) noexcept
{
    return BufChunks<T>(static_cast<::nnhaul::Buffer *>(buffers[index]));
}

/*! Split the first nelems flat elements of every buffer into pieces
 * that each fit inside a single chunk of every buffer, and invoke
 * f(n, ptrs...) per piece with the piece length n and one pointer per
 * buffer at the piece's flat offset.
 *
 * This is the transitional driver path for families without a one-launch
 * chunked kernel. It issues one contiguous kernel launch per piece, so a
 * multi-chunk tile becomes many small launches; that adds driver/launch
 * traffic and limits async queue depth. Prefer a dedicated chunked kernel
 * (one launch with chunk pointer tables) for hot families.
 *
 * Buffers may be chunked with different tables (mixed dtypes give
 * different chunk boundaries); the walk splits at every boundary it
 * crosses. The NNHaul-backend guarantee is structural, not checked here: on
 * this backend a nnhaul::Handle always decomposes into chunks of the one
 * class, and NNHAUL_CHUNK_TILES=0 is refused, so an unchunked buffer
 * cannot exist. A single-chunk operand is exactly one piece.
 * */
template<typename F, typename... Ts>
void for_each_flat_piece(std::size_t nelems, F &&f, BufChunks<Ts> &...bufs)
{
    std::size_t done = 0;
    while (done < nelems)
    {
        std::size_t n = nelems - done;
        ((n = n < bufs.remain() ? n : bufs.remain()), ...);
        if (n == 0)
        {
            // A buffer ran out before nelems: the handle sizes do not
            // match the launch. Abort instead of returning a partially
            // written result (these bodies are noexcept, so a throw
            // would terminate anyway).
            std::fprintf(stderr,
                "nntile: for_each_flat_piece: operand shorter than %zu "
                "elements\n", nelems);
            std::abort();
        }
        f(n, bufs.cur()...);
        (bufs.bump(n), ...);
        done += n;
    }
}

inline ::nnhaul::Access access_from_mode(int mode)
{
    if (mode == ACCESS_R)
    {
        return ::nnhaul::Access::Read;
    }
    if (mode == ACCESS_W)
    {
        return ::nnhaul::Access::Write;
    }
    if (mode == ACCESS_RW)
    {
        return ::nnhaul::Access::ReadWrite;
    }
    throw std::runtime_error("unsupported data access mode");
}

struct BufSpec
{
    int mode = 0;
    ::nnhaul::Handle *handle = nullptr;
};

struct ValSpec
{
    void const *ptr = nullptr;
    std::size_t size = 0;
};

inline void insert_task(
    ::nnhaul::Codelet &codelet,
    int worker,
    std::vector<BufSpec> const &bufs,
    void const *cl_args,
    std::size_t cl_arg_size)
{
    // NNTile 2.0 creates exactly one compute worker (the Context refuses
    // any other inventory). A worker hint must name a compute node. The
    // host node is not one: it carries acquires and transfers, and a
    // task placed on it would run a CPU reference kernel, which the
    // product does not support. This is one of the single-worker limits
    // the modular-workers plan keeps, each with one owner: "the host
    // node is not a compute node", owned here; the CPU worker lifts it.
    if (worker >= 0 && !::nnhaul::is_compute_node(worker))
    {
        // Before an init no id names a node. That is NNHaul's own
        // refusal to report, not a verdict on the hint.
        (void) ::nnhaul::host_worker();
        throw std::runtime_error(
            "NNTile schedules one compute worker; worker hint " +
            std::to_string(worker) +
            " names no compute node (the host node carries acquires and "
            "transfers; it becomes a compute node with the CPU worker)");
    }
    std::vector<::nnhaul::BufferUse> uses;
    uses.reserve(bufs.size());
    for (BufSpec const &buf : bufs)
    {
        uses.push_back(
            ::nnhaul::BufferUse{buf.handle, access_from_mode(buf.mode)});
    }
    ::nnhaul::WorkerId const id = worker < 0
        ? ::nnhaul::worker_unspecified
        : worker;
    switch (uses.size())
    {
    case 0:
        ::nnhaul::insert(codelet, {}, cl_args, cl_arg_size, id);
        break;
    case 1:
        ::nnhaul::insert(
            codelet, {uses[0]}, cl_args, cl_arg_size, id);
        break;
    case 2:
        ::nnhaul::insert(
            codelet, {uses[0], uses[1]}, cl_args, cl_arg_size, id);
        break;
    case 3:
        ::nnhaul::insert(
            codelet,
            {uses[0], uses[1], uses[2]},
            cl_args,
            cl_arg_size,
            id);
        break;
    case 4:
        ::nnhaul::insert(
            codelet,
            {uses[0], uses[1], uses[2], uses[3]},
            cl_args,
            cl_arg_size,
            id);
        break;
    case 5:
        ::nnhaul::insert(
            codelet,
            {uses[0], uses[1], uses[2], uses[3], uses[4]},
            cl_args,
            cl_arg_size,
            id);
        break;
    case 6:
        ::nnhaul::insert(
            codelet,
            {uses[0], uses[1], uses[2], uses[3], uses[4], uses[5]},
            cl_args,
            cl_arg_size,
            id);
        break;
    case 7:
        ::nnhaul::insert(
            codelet,
            {uses[0], uses[1], uses[2], uses[3], uses[4], uses[5],
                uses[6]},
            cl_args,
            cl_arg_size,
            id);
        break;
    case 8:
        ::nnhaul::insert(
            codelet,
            {uses[0], uses[1], uses[2], uses[3], uses[4], uses[5],
                uses[6], uses[7]},
            cl_args,
            cl_arg_size,
            id);
        break;
    case 9:
        ::nnhaul::insert(
            codelet,
            {uses[0], uses[1], uses[2], uses[3], uses[4], uses[5],
                uses[6], uses[7], uses[8]},
            cl_args,
            cl_arg_size,
            id);
        break;
    case 10:
        ::nnhaul::insert(
            codelet,
            {uses[0], uses[1], uses[2], uses[3], uses[4], uses[5],
                uses[6], uses[7], uses[8], uses[9]},
            cl_args,
            cl_arg_size,
            id);
        break;
    case 11:
        ::nnhaul::insert(
            codelet,
            {uses[0], uses[1], uses[2], uses[3], uses[4], uses[5],
                uses[6], uses[7], uses[8], uses[9], uses[10]},
            cl_args,
            cl_arg_size,
            id);
        break;
    case 12:
        ::nnhaul::insert(
            codelet,
            {uses[0], uses[1], uses[2], uses[3], uses[4], uses[5],
                uses[6], uses[7], uses[8], uses[9], uses[10], uses[11]},
            cl_args,
            cl_arg_size,
            id);
        break;
    default:
        throw std::runtime_error(
            "too many NNHaul buffers: " + std::to_string(uses.size()));
    }
}

inline void insert_values(
    ::nnhaul::Codelet &codelet,
    int worker,
    std::vector<ValSpec> const &vals,
    std::vector<BufSpec> const &bufs)
{
    std::vector<unsigned char> packed;
    int const nargs = static_cast<int>(vals.size());
    packed.resize(sizeof(int));
    std::memcpy(packed.data(), &nargs, sizeof(int));
    for (ValSpec const &val : vals)
    {
        std::size_t const at = packed.size();
        packed.resize(at + sizeof(std::size_t) + val.size);
        std::memcpy(packed.data() + at, &val.size, sizeof(std::size_t));
        if (val.size > 0)
        {
            std::memcpy(
                packed.data() + at + sizeof(std::size_t),
                val.ptr,
                val.size);
        }
    }
    insert_task(
        codelet,
        worker,
        bufs,
        packed.empty() ? nullptr : packed.data(),
        packed.size());
}

class Codelet
{
public:
    ::nnhaul::Codelet raw;

    /*! @param[in] runs_on_cuda: false for a codelet that is not meant
     *   for CUDA devices at all. Every NNTile codelet has a CUDA body
     *   whenever CUDA bodies are built, so the default declares the CUDA
     *   kind in a build that has none of the bodies. */
    Codelet(
        std::string const &name,
        ::nnhaul::Codelet::Kernel cpu,
        ::nnhaul::Codelet::Kernel cuda,
        ::nnhaul::Codelet::FootprintFn footprint,
        bool runs_on_cuda = true):
        raw(name, cpu, cuda, footprint)
    {
        (void) runs_on_cuda;
#ifndef NNTILE_USE_CUDA
        // A build without CUDA kernels receives every codelet's CUDA
        // body as null: the codelet units' guard gives nothing else.
        // The kind is declared all the same, so the codelet is runnable
        // in plans on CUDA nodes exactly as in a CUDA build, and the
        // plans and their simulation are the same in both builds.
        if (runs_on_cuda)
        {
            raw.declare_kind(::nnhaul::kind_cuda);
        }
#endif
    }

    Codelet &set_modes_variable()
    {
        return *this;
    }

    template<typename Mode, std::size_t N>
    Codelet &set_modes_fixed(std::array<Mode, N> const &)
    {
        return *this;
    }
};

template<typename... Ts>
class CodeletTyped: public Codelet
{
public:
    static std::string get_name(std::string const &base_name)
    {
        return base_name + "_" + ::nntile::type_postfix<Ts...>();
    }

    CodeletTyped(
        std::string const &base_name,
        ::nnhaul::Codelet::Kernel cpu,
        ::nnhaul::Codelet::Kernel cuda,
        ::nnhaul::Codelet::FootprintFn footprint):
        Codelet(get_name(base_name), cpu, cuda, footprint)
    {
    }
};

template<template<typename> typename Operation, typename... Ts>
class OperationPack: public Operation<Ts>...
{
public:
    OperationPack():
        Operation<Ts>()...
    {
    }

    template<typename T, typename... Args>
    void submit(Args &&...args)
    {
        static_cast<Operation<T> &>(*this).submit(
            std::forward<Args>(args)...);
    }
};

} // namespace nntile::nnhaul
