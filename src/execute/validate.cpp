#include "execute/execute.h"

#include "execute/operand.h"
#include "utils/common.h"

namespace tile_npu {
namespace {

using enum NpuDomain;

bool valid_matc(const State &state, NpuRegister reg, Shape shape) {
  const auto &c = state.c[reg.index];
  return c.valid && c.bounds.max_row + 1 == shape.rows && c.bounds.max_col + 1 == shape.cols;
}

} // namespace

bool valid_operands(const DecodedNpuInstr &instr, const State &state) {
  const auto shape = [&](NpuRegister reg) { return bound_shape(state, reg); };
  return std::visit(
      Overloaded{
          [&](const CopyInstr &op) { return shape(op.dest) == shape(op.src); },
          [&](const RowLaneInstr &op) {
            const auto d = shape(op.dest);
            const auto idx = resolve_index(op.index, state.scalar);
            if (op.op == RowLaneOp::insert_lane) return idx < d.cols;
            const auto s = shape(std::get<NpuRegister>(op.src));
            switch (op.op) {
            case RowLaneOp::insert_row: return idx < d.rows && d.cols == s.cols;
            case RowLaneOp::extract_row: return idx < s.rows && d.cols == s.cols;
            case RowLaneOp::broadcast_lane: return idx < s.cols;
            case RowLaneOp::insert_lane: break;
            }
            unreachable("unknown row/lane operation");
          },
          [&](const EbinInstr &op) {
            const auto d = shape(op.dest);
            const auto *rhs = std::get_if<NpuRegister>(&op.rhs);
            return d == shape(op.lhs) && (!rhs || d == shape(*rhs));
          },
          [&](const BcastInstr &op) {
            const auto d = shape(op.dest);
            return d == shape(op.matrix) && shape(op.vector).cols == (op.by_col ? d.cols : d.rows);
          },
          [&](const EunInstr &op) { return shape(op.dest) == shape(op.src); },
          [&](const FmaInstr &op) {
            const auto d = shape(op.dest);
            return d == shape(op.lhs) && d == shape(op.rhs) && d == shape(op.addend);
          },
          [&](const MaskInstr &op) { return shape(op.dest) == shape(op.src); },
          [&](const ReduceInstr &op) {
            return op.src.domain == vec || shape(op.dest).cols == shape(op.src).rows;
          },
          [&](const ArgmaxInstr &op) {
            if (op.src.domain == vec) return true;
            const auto rows = shape(op.src).rows;
            return shape(op.index_dest).cols == rows && shape(op.value_dest).cols == rows;
          },
          [&](const MmaInstr &op) {
            const auto a = shape(op.lhs);
            const auto b = shape(op.rhs);
            const Shape output{op.lhs_row ? std::uint8_t{1} : a.rows, b.rows};
            return a.cols == b.cols && (!op.lhs_row || *op.lhs_row < a.rows) &&
                   (!op.accumulate || valid_matc(state, op.dest, output));
          },
          [&](const DrainInstr &op) {
            const auto d = shape(op.dest);
            return valid_matc(state, op.src, d) && shape(op.col_scale).cols == d.cols &&
                   (op.dest.domain == vec || shape(op.row_scale).cols == d.rows);
          },
          [&](const QuantInstr &op) {
            const auto d = shape(op.dest);
            return d == shape(op.src) && shape(op.scale).cols == d.rows;
          },
          [](const FillInstr &) { return true; },
          [](const MemInstr &) -> bool { unreachable("memory validation uses the address space"); },
          [](const GatherInstr &) -> bool {
            unreachable("memory validation uses the address space");
          },
      },
      instr);
}
} // namespace tile_npu
