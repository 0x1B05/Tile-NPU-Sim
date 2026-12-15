#include "trace/mtrace/mtrace.h"

#include "execute/execute.h"
#include "trace/names.h"
#include "utils/common.h"

namespace tile_npu {
namespace {

TraceEndpoint endpoint(NpuRegister reg, Shape shape, std::string_view part) {
  constexpr std::array kinds{TraceEndpointKind::lt, TraceEndpointKind::rt, TraceEndpointKind::acc,
                             TraceEndpointKind::vec, TraceEndpointKind::matc};
  const bool vector = reg.domain == NpuDomain::vec;
  const auto width = static_cast<std::uint8_t>(element_bytes(reg.domain));
  return {.kind = kinds.at(static_cast<unsigned>(reg.domain)),
          .index = reg.index,
          .bytes = unsigned(shape.rows) * shape.cols * width,
          .elem = width,
          .dims = static_cast<std::uint8_t>(vector ? 1 : 2),
          .shape = vector ? std::array<std::uint8_t, 2>{shape.cols, 0}
                          : std::array{shape.rows, shape.cols},
          .part = part};
}

TraceRegion transfer_region(const AddressSpace &memory, std::span<const std::uint64_t> addresses,
                            Shape shape, unsigned width) {
  const auto region = memory.region(addresses.front(), width);
  for (unsigned row = 0; row < shape.rows; ++row) {
    for (unsigned col = row == 0 ? 1 : 0; col < shape.cols; ++col) {
      if (memory.region(addresses[row * MATRIX_EXTENT + col], width) != region)
        return TraceRegion::unknown;
    }
  }
  return region;
}

TraceEndpoint memory_endpoint(const TraceEndpoint &reg) {
  return {.kind = TraceEndpointKind::memory, .bytes = reg.bytes, .elem = reg.elem};
}

} // namespace

void trace_memory(const MemInstr &op, const ExecContext &ctx, Shape shape,
                  std::span<const std::uint64_t> addresses) {
  const auto stride = bound_stride(ctx.state, op.reg);
  const auto reg = endpoint(op.reg, shape, op.is_store() ? "src" : "dst");
  const auto mem = memory_endpoint(reg);
  TraceEvent event;
  event.op = trace::mnemonic(op);
  event.src[event.src_count++] = op.is_store() ? reg : mem;
  event.dst[event.dst_count++] = op.is_store() ? mem : reg;
  event.mem = {.kind = op.reg.domain == NpuDomain::vec ? TraceMemoryKind::linear
                                                       : TraceMemoryKind::block,
               .region = transfer_region(ctx.memory, addresses, shape, reg.elem),
               .addr = addresses.front(),
               .count = shape.cols,
               .stride = stride,
               .elem = reg.elem,
               .rows = shape.rows,
               .cols = shape.cols,
               .row_stride = stride,
               .col_order = op.is_transposed(),
               .desc_kind = TraceDescriptorKind::md,
               .desc_index = register_binding(ctx.state, op.reg).md_id};
  ctx.trace->emit(std::move(event));
}

void trace_memory(const GatherInstr &op, const ExecContext &ctx, Shape shape,
                  std::span<const std::uint64_t> addresses) {
  const bool vector = op.dest.domain == NpuDomain::vec;
  const Shape chunk{1, vector ? std::uint8_t{1} : shape.cols};
  const auto reg = endpoint(op.dest, chunk, "dst");
  const auto index = endpoint({NpuDomain::vec, op.index_vec}, {1, 1}, "index");
  const auto md_id = register_binding(ctx.state, op.dest).md_id;
  const unsigned groups = vector ? shape.cols : shape.rows;
  for (unsigned i = 0; i < groups; ++i) {
    const auto group = addresses.subspan(vector ? i : i * MATRIX_EXTENT, chunk.cols);
    TraceEvent event;
    event.op = trace::mnemonic(op);
    event.src[event.src_count++] = memory_endpoint(reg);
    event.src[event.src_count++] = index;
    event.dst[event.dst_count++] = reg;
    event.mem = {.kind = TraceMemoryKind::linear,
                 .region = transfer_region(ctx.memory, group, chunk, reg.elem),
                 .addr = group.front(),
                 .count = chunk.cols,
                 .stride = reg.elem,
                 .elem = reg.elem,
                 .desc_kind = TraceDescriptorKind::md,
                 .desc_index = md_id};
    ctx.trace->emit(std::move(event));
  }
}

void trace_npu_dataflow(const DecodedNpuInstr &instr, const State &state, MtraceRecorder &trace) {
  if (std::holds_alternative<MemInstr>(instr) || std::holds_alternative<GatherInstr>(instr)) return;
  TraceEvent event;
  event.type = TraceEventType::compute;
  const auto shape = [&](NpuRegister reg) {
    if (reg.domain != NpuDomain::matc) return bound_shape(state, reg);
    const auto bounds = state.c[reg.index].bounds;
    return Shape{static_cast<std::uint8_t>(bounds.max_row + 1),
                 static_cast<std::uint8_t>(bounds.max_col + 1)};
  };
  const auto src = [&](NpuRegister reg, std::string_view part,
                       std::optional<Shape> slice = std::nullopt) {
    event.src.at(event.src_count++) = endpoint(reg, slice ? *slice : shape(reg), part);
  };
  const auto dst = [&](NpuRegister reg, std::optional<Shape> slice = std::nullopt) {
    event.dst.at(event.dst_count++) = endpoint(reg, slice ? *slice : shape(reg), "dst");
  };
  std::visit([&](const auto &op) { event.op = trace::mnemonic(op); }, instr);
  std::visit(
      Overloaded{
          [&](const FillInstr &op) {
            event.type = TraceEventType::move;
            dst(op.dest);
          },
          [&](const CopyInstr &op) {
            event.type = TraceEventType::move;
            src(op.src, "src");
            dst(op.dest);
          },
          [&](const RowLaneInstr &op) {
            event.type = TraceEventType::move;
            if (const auto *reg = std::get_if<NpuRegister>(&op.src))
              src(*reg, "src",
                  Shape{1,
                        op.op == RowLaneOp::broadcast_lane ? std::uint8_t{1} : shape(*reg).cols});
            dst(op.dest,
                Shape{1, op.op == RowLaneOp::insert_lane ? std::uint8_t{1} : shape(op.dest).cols});
          },
          [&](const EbinInstr &op) {
            src(op.lhs, "a");
            if (const auto *b = std::get_if<NpuRegister>(&op.rhs)) src(*b, "b");
            dst(op.dest);
          },
          [&](const BcastInstr &op) {
            src(op.matrix, "matrix");
            src(op.vector, "vector");
            dst(op.dest);
          },
          [&](const EunInstr &op) {
            src(op.src, "src");
            dst(op.dest);
          },
          [&](const FmaInstr &op) {
            src(op.lhs, "a");
            src(op.rhs, "b");
            src(op.addend, "addend");
            dst(op.dest);
            const auto d = shape(op.dest);
            event.macs = d.rows * d.cols;
          },
          [&](const MaskInstr &op) {
            src(op.src, "src");
            dst(op.dest);
          },
          [&](const ReduceInstr &op) {
            src(op.src, "src");
            dst(op.dest);
          },
          [&](const ArgmaxInstr &op) {
            src(op.src, "src");
            dst(op.index_dest);
            dst(op.value_dest);
          },
          [&](const MmaInstr &op) {
            auto a = shape(op.lhs);
            if (op.lhs_row) a.rows = 1;
            src(op.lhs, "lhs", a);
            src(op.rhs, "rhs");
            if (op.accumulate) src(op.dest, "accumulator");
            dst(op.dest);
            event.macs = a.rows * a.cols * shape(op.rhs).rows;
          },
          [&](const DrainInstr &op) {
            src(op.src, "accumulator");
            src(op.row_scale, "row_scale", Shape{1, shape(op.dest).rows});
            src(op.col_scale, "col_scale");
            if (op.add) src(op.dest, "addend");
            dst(op.dest);
          },
          [&](const QuantInstr &op) {
            src(op.src, "src");
            src(op.scale, "scale");
            dst(op.dest);
          },
          [](const GatherInstr &) { unreachable("memory trace uses the transfer addresses"); },
          [](const MemInstr &) { unreachable("memory trace uses the transfer addresses"); }},
      instr);
  trace.emit(std::move(event));
}
} // namespace tile_npu
