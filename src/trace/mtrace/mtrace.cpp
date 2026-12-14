#include "mtrace.h"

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
} // namespace

void trace_memory(const MemInstr &op, const State &state, Shape shape,
                  std::span<const std::uint64_t> addresses, MtraceRecorder &trace) {
  const bool vector = op.reg.domain == NpuDomain::vec;
  const bool gather = op.op == MemOp::gather;
  const auto stride = bound_stride(state, op.reg);
  const unsigned groups = gather ? (vector ? shape.cols : shape.rows) : 1;
  const Shape chunk = gather ? Shape{1, vector ? std::uint8_t{1} : shape.cols} : shape;
  for (unsigned i = 0; i < groups; ++i) {
    TraceEvent event;
    event.op = trace::mnemonic(op);
    const auto reg = endpoint(op.reg, chunk, op.store() ? "src" : "dst");
    const TraceEndpoint mem{
        .kind = TraceEndpointKind::memory, .bytes = reg.bytes, .elem = reg.elem};
    event.src[event.src_count++] = op.store() ? reg : mem;
    if (gather)
      event.src[event.src_count++] = endpoint({NpuDomain::vec, op.gather_index}, {1, 1}, "index");
    event.dst[event.dst_count++] = op.store() ? mem : reg;
    event.mem = {.kind = vector || gather ? TraceMemoryKind::linear : TraceMemoryKind::block,
                 .addr = addresses[i * (vector ? 1 : MATRIX_EXTENT)],
                 .count = chunk.cols,
                 .stride = gather ? reg.elem : stride,
                 .elem = reg.elem,
                 .rows = shape.rows,
                 .cols = shape.cols,
                 .row_stride = stride,
                 .col_order = op.transpose(),
                 .desc_kind = TraceDescriptorKind::md,
                 .desc_index = register_binding(state, op.reg).md_id};
    trace.emit(std::move(event));
  }
}

void trace_npu_dataflow(const DecodedNpuInstr &instr, const State &state, MtraceRecorder &trace) {
  if (std::holds_alternative<MemInstr>(instr)) return;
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
      Overloaded{[&](const FillInstr &op) {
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
                         Shape{1, op.op == RowLaneOp::broadcast_lane ? std::uint8_t{1}
                                                                     : shape(*reg).cols});
                   dst(op.dest, Shape{1, op.op == RowLaneOp::insert_lane ? std::uint8_t{1}
                                                                         : shape(op.dest).cols});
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
                 [](const MemInstr &) { unreachable("memory trace uses the transfer addresses"); }},
      instr);
  trace.emit(std::move(event));
}
} // namespace tile_npu
