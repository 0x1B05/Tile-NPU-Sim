#include "execute.h"
#include "operand.h"
#include "utils/common.h"
#include <algorithm>

namespace tile_npu {
namespace {

using enum NpuDomain;

bool valid_matc(const State &state, NpuRegister reg, Shape shape) {
  const auto &c = state.c[reg.index];
  return c.valid && c.bounds.max_row + 1 == shape.rows && c.bounds.max_col + 1 == shape.cols;
}

} // namespace

bool valid_structure(const DecodedNpuInstr &instr) {
  const auto reg = [](NpuRegister r, NpuDomain domain) {
    return r.domain == domain && r.index < register_count(domain);
  };
  const auto fp = [&](NpuRegister r) { return reg(r, acc) || reg(r, vec); };
  const auto x = [](RegisterIndex i) { return i < NUM_SCALAR_REGS; };
  return std::visit(
      Overloaded{
          [&](const MemInstr &op) {
            auto d = op.reg.domain;
            if (d > vec || !reg(op.reg, d) || !x(op.base)) return false;
            if (op.op == MemOp::gather)
              return (d == lt || d == vec) && op.offset == 0 && op.gather_index < NUM_VEC;
            const auto scale = default_stride(d);
            if (op.gather_index || op.offset % scale || op.offset / scale > 1023) return false;
            switch (op.op) {
            case MemOp::load: return true;
            case MemOp::store: return d != rt;
            case MemOp::load_transposed: return d == lt || d == rt;
            case MemOp::store_transposed: return d == lt;
            default: return false;
            }
          },
          [&](const FillInstr &op) {
            return fp(op.dest) && (!std::holds_alternative<ScalarRegister>(op.source) ||
                                   x(std::get<ScalarRegister>(op.source).index));
          },
          [&](const CopyInstr &op) { return fp(op.dest) && reg(op.src, op.dest.domain); },
          [&](const RowLaneInstr &op) {
            if (const auto *i = std::get_if<ScalarRegister>(&op.index);
                i ? !x(i->index) : std::get<std::uint8_t>(op.index) >= 32)
              return false;
            if (op.op == RowLaneOp::insert_lane) {
              const auto *s = std::get_if<ScalarRegister>(&op.src);
              return s && x(s->index) && reg(op.dest, vec);
            }
            const auto *src = std::get_if<NpuRegister>(&op.src);
            if (!src) return false;
            switch (op.op) {
            case RowLaneOp::insert_row: return reg(op.dest, acc) && reg(*src, vec);
            case RowLaneOp::extract_row: return reg(op.dest, vec) && reg(*src, acc);
            case RowLaneOp::broadcast_lane: return reg(op.dest, vec) && reg(*src, vec);
            default: return false;
            }
          },
          [&](const EbinInstr &op) {
            return op.op <= BinaryOp::max && fp(op.dest) && reg(op.lhs, op.dest.domain) &&
                   (std::holds_alternative<ScalarRegister>(op.rhs)
                        ? x(std::get<ScalarRegister>(op.rhs).index)
                        : reg(std::get<NpuRegister>(op.rhs), op.dest.domain));
          },
          [&](const BcastInstr &op) {
            return op.op <= BinaryOp::mul && reg(op.dest, acc) && reg(op.matrix, acc) &&
                   reg(op.vector, vec);
          },
          [&](const EunInstr &op) {
            return op.op <= UnaryOp::rsqrt && fp(op.dest) && reg(op.src, op.dest.domain);
          },
          [&](const FmaInstr &op) {
            const auto d = op.dest.domain;
            return fp(op.dest) && reg(op.lhs, d) && reg(op.rhs, d) && reg(op.addend, d);
          },
          [&](const MaskInstr &op) {
            return fp(op.dest) &&
                   (op.op == MaskOp::tail || (op.op == MaskOp::tril && op.dest.domain == acc)) &&
                   reg(op.src, op.dest.domain) && x(op.bounds) &&
                   std::ranges::find(MASK_FILLS, op.fill) != MASK_FILLS.end();
          },
          [&](const ReduceInstr &op) {
            return fp(op.src) && reg(op.dest, vec) &&
                   op.op <= (op.src.domain == vec ? ReduceOp::argmax : ReduceOp::absmax) &&
                   reg(op.value_dest, vec) &&
                   (op.op == ReduceOp::argmax ? op.dest != op.value_dest
                                              : op.value_dest.index == 0);
          },
          [&](const MmaInstr &op) {
            return reg(op.dest, matc) && reg(op.lhs, lt) && reg(op.rhs, rt) &&
                   (op.vector ? op.row < MATRIX_EXTENT : op.row == 0);
          },
          [&](const DrainInstr &op) {
            return fp(op.dest) && reg(op.src, matc) && reg(op.row_scale, vec) &&
                   reg(op.col_scale, vec);
          },
          [&](const QuantInstr &op) {
            return ((reg(op.dest, lt) && reg(op.src, acc)) ||
                    (reg(op.dest, acc) && reg(op.src, lt))) &&
                   reg(op.scale, vec);
          }},
      instr);
}

bool valid_operands(const DecodedNpuInstr &instr, const State &state) {
  const auto shape = [&](NpuRegister reg) { return bound_shape(state, reg); };
  return std::visit(
      Overloaded{
          [&](const CopyInstr &op) { return shape(op.dest) == shape(op.src); },
          [&](const RowLaneInstr &op) {
            const auto d = shape(op.dest);
            const auto idx = lane_index(op.index, state.scalar);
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
            return d == shape(op.lhs) && (!std::holds_alternative<NpuRegister>(op.rhs) ||
                                          d == shape(std::get<NpuRegister>(op.rhs)));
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
            if (op.src.domain == vec) return true;
            const auto rows = shape(op.src).rows;
            return shape(op.dest).cols == rows &&
                   (op.op != ReduceOp::argmax || shape(op.value_dest).cols == rows);
          },
          [&](const MmaInstr &op) {
            const auto a = shape(op.lhs);
            const auto b = shape(op.rhs);
            const Shape output{op.vector ? std::uint8_t{1} : a.rows, b.rows};
            return a.cols == b.cols && (!op.vector || op.row < a.rows) &&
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
          [](const MemInstr &) {
            unreachable("memory validation uses the address space");
            return false;
          },
      },
      instr);
}
} // namespace tile_npu
