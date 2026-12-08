/*! @copyright (c) 2022-present Skolkovo Institute of Science and Technology
 *                              (Skoltech), Russia. All rights reserved.
 *                 2023-2026    Artificial Intelligence Research Institute
 *                              (AIRI), Russia. All rights reserved.
 *
 * NNTile is software framework for fast training of big neural networks on
 * distributed-memory heterogeneous systems with GPU acceleration.
 *
 * @file nntile/src/phase_session.cc
 * One remote session: replay PhaseIR, seal, lower, compile, bind staged
 * ingress, execute, gather, invalidate and compact (S-1..S-10).
 *
 * @version 2.0.0
 * */

#include <nntile/phase_session.hh>

#include <nntile/base_types.hh>
#include <nntile/remote_execution_driver.hh>
#include <nntile/dtype.hh>
#include <nntile/runtime.hh>
#include <nntile/tensor/graph.hh>
#include <nntile/tensor/phase_codec.hh>
#include <nntile/tensor/tensor_graph_tiling.hh>
#include <nntile/tensor/tensor_ref.hh>
#include <nntile/tile/append_tensor_graph_phase.hh>
#include <nntile/tile/compiler.hh>
#include <nntile/tile/graph.hh>
#include <nntile/tile/lowering_context.hh>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <unordered_map>
#include <unordered_set>

namespace nntile
{

namespace
{

//! W-2's payload cap (one definition, in the wire header).
constexpr std::size_t kMaxPayload = kWireMaxPayload;

using SteadyClock = std::chrono::steady_clock;

double seconds_since(SteadyClock::time_point start)
{
    return std::chrono::duration<double>(
        SteadyClock::now() - start).count();
}

bool starts_with(std::string const &text, char const *prefix)
{
    return text.rfind(prefix, 0) == 0;
}

std::size_t tensor_nelems(TensorGraph::TensorNode const *node)
{
    std::size_t nelems = 1;
    for(Index dim: node->shape())
    {
        if(dim < 0)
        {
            throw PhaseSessionError("Internal", "negative tensor dimension");
        }
        std::size_t const extent = static_cast<std::size_t>(dim);
        if(extent != 0 && nelems > kMaxPayload / extent)
        {
            // Any single tensor this large already exceeds the payload cap.
            throw PhaseSessionError("Limit", "tensor exceeds the 2 GiB cap");
        }
        nelems *= extent;
    }
    return nelems;
}

std::string op_name_of(nlohmann::json const &op)
{
    if(!op.is_object())
    {
        return {};
    }
    auto const it = op.find("op_name");
    if(it == op.end() || !it->is_string())
    {
        return {};
    }
    return it->get<std::string>();
}

std::vector<std::int64_t> op_ids(
    nlohmann::json const &op, char const *field)
{
    std::vector<std::int64_t> ids;
    auto const it = op.find(field);
    if(it == op.end())
    {
        return ids;
    }
    if(!it->is_array())
    {
        throw std::invalid_argument(
            std::string("PhaseIR '") + field + "' is not an array");
    }
    ids.reserve(it->size());
    for(auto const &entry: *it)
    {
        ids.push_back(entry.get<std::int64_t>());
    }
    return ids;
}

template<typename T>
void append_scalar(std::vector<std::uint8_t> &out, T value)
{
    std::uint8_t bytes[sizeof(T)];
    std::memcpy(bytes, &value, sizeof(T));
    out.insert(out.end(), bytes, bytes + sizeof(T));
}

void widen_fp16(
    std::vector<std::uint8_t> const &bytes, std::vector<float> &out)
{
    out.resize(bytes.size() / sizeof(std::uint16_t));
    for(std::size_t i = 0; i < out.size(); ++i)
    {
        fp16_t value;
        std::memcpy(&value.value, bytes.data() + 2 * i, 2);
        out[i] = static_cast<float>(value);
    }
}

void widen_bf16(
    std::vector<std::uint8_t> const &bytes, std::vector<float> &out)
{
    out.resize(bytes.size() / sizeof(std::uint16_t));
    for(std::size_t i = 0; i < out.size(); ++i)
    {
        bf16_t value;
        std::memcpy(&value.value, bytes.data() + 2 * i, 2);
        out[i] = static_cast<float>(value);
    }
}

void narrow_fp16(std::vector<float> const &values,
    std::vector<std::uint8_t> &out)
{
    for(float entry: values)
    {
        fp16_t const value(entry);
        std::uint8_t bytes[2];
        std::memcpy(bytes, &value.value, 2);
        out.insert(out.end(), bytes, bytes + 2);
    }
}

void narrow_bf16(std::vector<float> const &values,
    std::vector<std::uint8_t> &out)
{
    for(float entry: values)
    {
        bf16_t const value(entry);
        std::uint8_t bytes[2];
        std::memcpy(bytes, &value.value, 2);
        out.insert(out.end(), bytes, bytes + 2);
    }
}

//! W-4: bind a payload as values of the node's dtype. FP16 and BF16 are
//! widened to float first; every other dtype is already its host type.
void bind_bytes(Runtime &runtime, TensorGraph::TensorNode const *node,
    std::vector<std::uint8_t> const &bytes)
{
    DataType const dtype = node->dtype();
    std::size_t const size = dtype_size(dtype);
    if(size == 0 || bytes.size() % size != 0)
    {
        throw std::runtime_error("payload size is not a multiple of the dtype");
    }
    switch(dtype)
    {
    case DataType::FP32:
    {
        std::vector<float> values(bytes.size() / sizeof(float));
        std::memcpy(values.data(), bytes.data(), bytes.size());
        runtime.bind_data<float>(node, values);
        break;
    }
    case DataType::FP64:
    {
        std::vector<double> values(bytes.size() / sizeof(double));
        std::memcpy(values.data(), bytes.data(), bytes.size());
        runtime.bind_data<double>(node, values);
        break;
    }
    case DataType::INT64:
    {
        std::vector<std::int64_t> values(
            bytes.size() / sizeof(std::int64_t));
        std::memcpy(values.data(), bytes.data(), bytes.size());
        runtime.bind_data<std::int64_t>(node, values);
        break;
    }
    case DataType::BOOL:
    {
        // Never reinterpret bytes as bool: bool has its own value
        // representation. Convert explicitly (any non-zero byte is true).
        std::unique_ptr<bool[]> values(new bool[bytes.size()]);
        for(std::size_t i = 0; i < bytes.size(); ++i)
        {
            values[i] = bytes[i] != 0;
        }
        runtime.bind_data<bool>(node, values.get(), bytes.size());
        break;
    }
    case DataType::FP16:
    {
        std::vector<float> values;
        widen_fp16(bytes, values);
        runtime.bind_data<float>(node, values);
        break;
    }
    case DataType::BF16:
    {
        std::vector<float> values;
        widen_bf16(bytes, values);
        runtime.bind_data<float>(node, values);
        break;
    }
    default:
        throw std::runtime_error(
            "unsupported dtype for staged ingress");
    }
}

//! W-4/W-13: append a node's values as its wire dtype.
void gather_into(Runtime &runtime, TensorGraph::TensorNode const *node,
    std::vector<std::uint8_t> &payload)
{
    switch(node->dtype())
    {
    case DataType::FP32:
        for(float value: runtime.get_output<float>(node))
        {
            append_scalar(payload, value);
        }
        break;
    case DataType::FP64:
        for(double value: runtime.get_output<double>(node))
        {
            append_scalar(payload, value);
        }
        break;
    case DataType::INT64:
        for(std::int64_t value: runtime.get_output<std::int64_t>(node))
        {
            append_scalar(payload, value);
        }
        break;
    case DataType::BOOL:
        for(bool value: runtime.get_output<bool>(node))
        {
            append_scalar<std::uint8_t>(payload, value ? 1 : 0);
        }
        break;
    case DataType::FP16:
        narrow_fp16(runtime.get_output<float>(node), payload);
        break;
    case DataType::BF16:
        narrow_bf16(runtime.get_output<float>(node), payload);
        break;
    default:
        throw std::runtime_error("unsupported dtype for gather");
    }
}

} // namespace

struct PhaseSession::Impl
{
    TensorGraph graph{"remote_phase_session"};
    tensor::PhaseNodeMap refs;
    std::shared_ptr<TensorGraphTiling> tiling;
    std::unique_ptr<TileGraph> tile_graph;
    TileGraphIncrementalState inc_state;
    TensorNodeToTileMap tile_map;
    std::unique_ptr<Runtime> runtime;
    std::unordered_map<std::int64_t, std::vector<std::uint8_t>> staged;

    //! Tile-op index already submitted (S-8 resets it to 0 after a flush,
    //! because the whole execution history is dropped then).
    std::size_t executed_op_end = 0;

    //! Set by any throw out of flush(); the session is then only good for
    //! teardown, because the seal cursor or the lowering may have moved.
    bool failed = false;

    std::size_t last_ops = 0;
    std::size_t last_bytes = 0;
    double last_compile_ms = 0;
    double last_run_ms = 0;

    Impl()
    {
        tile_graph = std::make_unique<TileGraph>("remote_phase_session_tile");
        runtime = std::make_unique<Runtime>(*tile_graph);
    }

    TensorGraph::TensorNode *held(std::int64_t id) const
    {
        auto const it = refs.find(id);
        return it == refs.end() ? nullptr : it->second.get();
    }

    void release(std::int64_t id)
    {
        staged.erase(id);
        auto const it = refs.find(id);
        if(it == refs.end())
        {
            return;
        }
        // S-7: releasing a held node must not record UNREGISTER; the op
        // would be sealed into the next phase, which never sent it.
        bool const alive = tensor_nodes_alive();
        set_tensor_nodes_alive(false);
        refs.erase(it);
        set_tensor_nodes_alive(alive);
    }

    void compact()
    {
        graph.drop_all_ops();
        if(runtime->drop_fully_executed_history())
        {
            tile_graph->clear_ops();
            executed_op_end = 0;
        }
        std::vector<TensorGraph::TensorNode *> dead =
            graph.collect_dead_data_nodes();
        // Remaining tile ops (when the history was not dropped) still point
        // at these logicals; keep them, as the recorder's GC does.
        std::unordered_set<TensorGraph::TensorNode const *> keep;
        for(auto const &op: tile_graph->ops())
        {
            if(op == nullptr)
            {
                continue;
            }
            auto note_tile = [&keep](TileGraph::TileNode const *tile)
            {
                if(tile == nullptr)
                {
                    return;
                }
                auto const *desc = tile->tensor_descriptor();
                if(desc != nullptr && desc->source_node != nullptr)
                {
                    keep.insert(desc->source_node);
                }
            };
            for(auto const *tile: op->inputs())
            {
                note_tile(tile);
            }
            for(auto const *tile: op->outputs())
            {
                note_tile(tile);
            }
        }
        dead.erase(
            std::remove_if(dead.begin(), dead.end(),
                [&keep](TensorGraph::TensorNode *node)
                {
                    return keep.count(node) != 0;
                }),
            dead.end());
        for(TensorGraph::TensorNode *node: dead)
        {
            tile_map.erase(node);
            inc_state.tensor_to_tiles.erase(node);
            inc_state.tensor_layout_fp.erase(node);
            if(tiling != nullptr)
            {
                tiling->erase(node);
            }
            runtime->forget_logical(node);
            tile_graph->erase_source_tensor(node);
        }
        graph.destroy_data_nodes(dead);
    }
};

PhaseSession::PhaseSession(): impl_(std::make_unique<Impl>())
{
}

PhaseSession::~PhaseSession()
{
    teardown();
}

void PhaseSession::stage_ingress(
    std::int64_t node_id, std::vector<std::uint8_t> bytes)
{
    impl_->staged[node_id] = std::move(bytes);
}

std::vector<std::uint8_t> PhaseSession::flush(
    nlohmann::json const &phase_ir,
    std::vector<std::int64_t> const &gather_ids,
    std::vector<std::int64_t> const &invalidate_ids)
{
    Impl &d = *impl_;
    if(d.failed)
    {
        throw PhaseSessionError("Internal",
            "the session failed earlier and must be torn down");
    }
    struct FailureGuard
    {
        bool done = false;
        bool &failed;
        explicit FailureGuard(bool &f): failed(f) {}
        ~FailureGuard()
        {
            if(!done)
            {
                failed = true;
            }
        }
    } failure_guard(d.failed);
    d.last_ops = 0;
    d.last_bytes = 0;
    d.last_compile_ms = 0;
    d.last_run_ms = 0;

    // W-12: ids the client no longer holds are dropped before the replay.
    for(std::int64_t id: invalidate_ids)
    {
        d.release(id);
    }

    nlohmann::json nodes;
    std::vector<nlohmann::json> ops;
    // S-1: a phase with no ops only gathers. Skip decode/parse/reconcile
    // entirely so a gather-only flush can never touch a held node's spec.
    bool phase_empty = false;
    if(phase_ir.is_object())
    {
        auto const op_it = phase_ir.find("ops");
        phase_empty = op_it == phase_ir.end() || op_it->is_null() ||
            (op_it->is_array() && op_it->empty());
    }
    // An unknown op name is UnknownOp with its index; decode_phase checks
    // the same allowlist but without an index.
    if(!phase_empty)
    try
    {
        if(phase_ir.is_object())
        {
            // Validate the container types before decode_phase, which
            // would otherwise report a non-array 'ops' as UnknownOp.
            auto const nodes_it = phase_ir.find("nodes");
            if(nodes_it != phase_ir.end() && !nodes_it->is_null() &&
                !nodes_it->is_array())
            {
                throw PhaseSessionError("InvalidPhase",
                    "PhaseIR 'nodes' is not an array");
            }
            auto const op_it = phase_ir.find("ops");
            if(op_it != phase_ir.end() && !op_it->is_null())
            {
                if(!op_it->is_array())
                {
                    throw PhaseSessionError("InvalidPhase",
                        "PhaseIR 'ops' is not an array");
                }
                for(std::size_t index = 0; index < op_it->size(); ++index)
                {
                    std::string const name = op_name_of((*op_it)[index]);
                    if(!tensor::is_v1_phase_op(name))
                    {
                        throw PhaseSessionError("UnknownOp",
                            "op " + std::to_string(index) + " (" + name +
                            "): UnknownOp:" + name);
                    }
                }
            }
        }
        auto decoded = tensor::decode_phase(phase_ir);
        nodes = std::move(decoded.first);
        if(!decoded.second.is_array())
        {
            throw std::invalid_argument("PhaseIR 'ops' is not an array");
        }
        ops.reserve(decoded.second.size());
        for(auto const &op: decoded.second)
        {
            ops.push_back(op);
        }
    }
    catch(PhaseSessionError const &)
    {
        throw;
    }
    catch(std::exception const &err)
    {
        std::string const what = err.what();
        throw PhaseSessionError(
            starts_with(what, "UnknownOp:") ? "UnknownOp" : "InvalidPhase",
            what);
    }

    // S-2: the replay is apply_phase's own loop, unwound here only so an
    // error can name the op index. S-1 skips all of it for an empty phase.
    if(!phase_empty)
    {
        tensor::PhaseNodeSpecs specs;
        try
        {
            tensor::parse_phase_nodes(nodes, specs);
            // W-10: a held id must keep its first-declared shape/dtype;
            // reconcile throws InvalidPhase naming the id on a mismatch.
            tensor::reconcile_phase_nodes(d.refs, specs);
        }
        catch(std::exception const &err)
        {
            // An unknown node dtype is the library's "UnknownOp:" throw, the
            // same classification the op loop below uses; everything else
            // here (a W-10 shape/dtype mismatch) is InvalidPhase.
            std::string const what = err.what();
            throw PhaseSessionError(
                starts_with(what, "UnknownOp:")
                    ? "UnknownOp" : "InvalidPhase",
                what);
        }
        for(std::size_t index = 0; index < ops.size(); ++index)
        {
            std::string const name = op_name_of(ops[index]);
            try
            {
                for(std::int64_t id: op_ids(ops[index], "inputs"))
                {
                    if(d.refs.count(id) == 0)
                    {
                        tensor::ensure_phase_node(
                            d.graph, d.refs, specs, id);
                    }
                }
                tensor::record_phase_op(d.graph, ops[index], d.refs, specs);
            }
            catch(std::exception const &err)
            {
                std::string const what = err.what();
                std::string const message = "op " + std::to_string(index) +
                    " (" + name + "): " + what;
                throw PhaseSessionError(
                    starts_with(what, "UnknownOp:")
                        ? "UnknownOp" : "InvalidPhase",
                    message);
            }
        }
    }

    // S-2: resolve the gathers and their total size before anything is
    // lowered, so a bad gather never costs a compilation.
    std::size_t gather_bytes = 0;
    for(std::int64_t id: gather_ids)
    {
        TensorGraph::TensorNode const *node = d.held(id);
        if(node == nullptr)
        {
            throw PhaseSessionError("Internal",
                "gather id " + std::to_string(id) + " is not held");
        }
        std::size_t const elem = dtype_size(node->dtype());
        if(elem == 0)
        {
            throw PhaseSessionError("Internal",
                "gather id " + std::to_string(id) +
                " has an unsupported dtype");
        }
        std::size_t const nelems = tensor_nelems(node);
        if(nelems > (kMaxPayload - gather_bytes) / elem)
        {
            throw PhaseSessionError("Limit",
                "gathered payload exceeds the 2 GiB cap");
        }
        gather_bytes += nelems * elem;
    }
    if(gather_bytes > kMaxPayload)
    {
        throw PhaseSessionError("Limit",
            "gathered payload of " + std::to_string(gather_bytes) +
            " bytes exceeds the 2 GiB cap");
    }

    // S-1: an empty phase only gathers.
    std::unordered_set<std::int64_t> dropped_by_op;
    if(!ops.empty())
    {
        d.last_ops = ops.size();

        // S-3: seal exactly the replayed range.
        TensorGraph::PhaseSnapshot const phase = d.graph.seal_phase();

        // S-4: lower and compile.
        if(d.tiling == nullptr)
        {
            d.tiling = std::make_shared<TensorGraphTiling>();
        }
        // The compiler is asked for apart from the lowering's try: one
        // that cannot be had (an unfit plugin named by the knob) is no
        // fault of the phase, and is reported as the engine's own.
        compiler::TensorToTileCompiler const *selected = nullptr;
        try
        {
            selected = &compiler::compiler();
        }
        catch(std::exception const &err)
        {
            throw PhaseSessionError("Internal", err.what());
        }
        try
        {
            // Through the compiler seam: the tiling first, since it
            // outlives the phase, then the phase's tiles. What the
            // compiler throws on a phase is the phase's fault, by the
            // seam's contract (compiler.hh).
            selected->choose_tiling(d.graph, phase, *d.tiling);
            selected->compile_phase(
                d.graph,
                phase,
                d.tiling,
                *d.tile_graph,
                d.inc_state,
                d.tile_map);
        }
        catch(std::exception const &err)
        {
            throw PhaseSessionError("InvalidPhase", err.what());
        }
        catch(...)
        {
            throw PhaseSessionError("InvalidPhase",
                "the compiler threw a value that is not a std::exception");
        }
        std::size_t const compile_begin = d.executed_op_end;
        SteadyClock::time_point const compile_start = SteadyClock::now();
        try
        {
            d.runtime->compile();
        }
        catch(std::exception const &err)
        {
            throw PhaseSessionError("InvalidPhase", err.what());
        }
        std::size_t const compile_end = d.runtime->execution_op_count();
        d.last_compile_ms = 1000 * seconds_since(compile_start);

        // S-5: bind every staged entry whose SCATTER this phase replays,
        // then erase it.
        std::unordered_set<std::int64_t> scattered;
        try
        {
            for(auto const &op: ops)
            {
                std::string const name = op_name_of(op);
                if(name == "SCATTER")
                {
                    // 8.2: the Ingress id is the staging node, and the
                    // recorder records scatter(staging, logical), so the
                    // staged bytes belong to the op's input.
                    for(std::int64_t id: op_ids(op, "inputs"))
                    {
                        scattered.insert(id);
                    }
                }
                else if(name == "INVALIDATE" || name == "UNREGISTER")
                {
                    for(std::int64_t id: op_ids(op, "inputs"))
                    {
                        dropped_by_op.insert(id);
                    }
                }
            }
        }
        catch(std::exception const &err)
        {
            throw PhaseSessionError("InvalidPhase", err.what());
        }
        if(!d.staged.empty())
        {
            std::vector<std::int64_t> bound;
            for(auto const &entry: d.staged)
            {
                if(scattered.count(entry.first) == 0)
                {
                    continue;
                }
                TensorGraph::TensorNode const *node =
                    d.held(entry.first);
                if(node == nullptr)
                {
                    continue;
                }
                try
                {
                    bind_bytes(*d.runtime, node, entry.second);
                }
                catch(std::exception const &err)
                {
                    // The census can fire while binding staged ingress
                    // (the bind allocates tiles); it is the same latched
                    // NoMemory fault as under execution.
                    std::string const what = err.what();
                    throw PhaseSessionError(
                        starts_with(what, "plan-time census:")
                            ? "NoMemory" : "Internal",
                        "bind node " + std::to_string(entry.first) +
                        ": " + what);
                }
                bound.push_back(entry.first);
            }
            for(std::int64_t id: bound)
            {
                d.staged.erase(id);
            }
        }

        // S-5: submit and join.
        SteadyClock::time_point const run_start = SteadyClock::now();
        try
        {
            if(compile_end > compile_begin)
            {
                d.runtime->execute_range(compile_begin, compile_end);
            }
            d.runtime->wait();
        }
        catch(std::exception const &err)
        {
            std::string const what = err.what();
            throw PhaseSessionError(
                starts_with(what, "plan-time census:")
                    ? "NoMemory" : "Internal",
                what);
        }
        d.executed_op_end = compile_end;
        d.last_run_ms = 1000 * seconds_since(run_start);
    }

    // S-6: gather in gather_ids order.
    std::vector<std::uint8_t> payload;
    payload.reserve(gather_bytes);
    for(std::int64_t id: gather_ids)
    {
        TensorGraph::TensorNode const *node = d.held(id);
        try
        {
            gather_into(*d.runtime, node, payload);
        }
        catch(std::exception const &err)
        {
            throw PhaseSessionError("Internal",
                "gather node " + std::to_string(id) + ": " + err.what());
        }
    }
    if(payload.size() != gather_bytes)
    {
        throw PhaseSessionError("Internal",
            "gathered " + std::to_string(payload.size()) +
            " bytes but expected " + std::to_string(gather_bytes));
    }
    d.last_bytes = payload.size();

    // S-7: release what this phase dropped, then S-8: compact.
    for(std::int64_t id: dropped_by_op)
    {
        d.release(id);
    }
    d.compact();

    failure_guard.done = true;
    return payload;
}

std::size_t PhaseSession::resident_nodes() const
{
    return impl_->refs.size();
}

std::size_t PhaseSession::last_phase_ops() const
{
    return impl_->last_ops;
}

std::size_t PhaseSession::last_gather_bytes() const
{
    return impl_->last_bytes;
}

double PhaseSession::last_compile_ms() const
{
    return impl_->last_compile_ms;
}

double PhaseSession::last_run_ms() const
{
    return impl_->last_run_ms;
}

void PhaseSession::teardown() noexcept
{
    if(impl_ == nullptr)
    {
        return;
    }
    Impl &d = *impl_;
    try
    {
        if(d.runtime != nullptr)
        {
            d.runtime->wait();
        }
    }
    catch(...)
    {
    }
    d.staged.clear();
    // Releasing a TensorRef records UNREGISTER unless the switch is off
    // (S-10); the graph is about to be dropped anyway.
    bool const alive = tensor_nodes_alive();
    set_tensor_nodes_alive(false);
    d.refs.clear();
    set_tensor_nodes_alive(alive);
    d.failed = false;
    d.runtime.reset();
    d.tile_map.clear();
    d.inc_state = TileGraphIncrementalState{};
    d.tile_graph.reset();
    d.tiling.reset();
}

} // namespace nntile
