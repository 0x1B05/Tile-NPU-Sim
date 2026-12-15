#include "execute/execute.h"

#include "execute/arithmetic/fp.h"
#include "execute/operand.h"
#include "utils/common.h"

#include <bit>
#include <cmath>

namespace tile_npu {
void execute(const EbinInstr &op, State &state) {
  write_elements(state, op.dest, [&](unsigned i, unsigned j) {
    const auto b =
        std::visit(Overloaded{[&](ScalarRegister x) {
                                return static_cast<std::uint32_t>(state.scalar.read_x(x.index));
                              },
                              [&](NpuRegister r) { return acc_vec_at(state, r, i, j); }},
                   op.rhs);
    return fp_ops::binary(op.op, acc_vec_at(state, op.lhs, i, j), b);
  });
}

void execute(const BcastInstr &op, State &state) {
  write_elements(state, op.dest, [&](unsigned i, unsigned j) {
    return fp_ops::binary(op.op, acc_vec_at(state, op.matrix, i, j),
                          acc_vec_at(state, op.vector, 0, op.by_col ? j : i));
  });
}

void execute(const EunInstr &op, State &state) {
  write_elements(state, op.dest, [&](unsigned i, unsigned j) {
    return fp_ops::unary(op.op, acc_vec_at(state, op.src, i, j));
  });
}

void execute(const FmaInstr &op, State &state) {
  write_elements(state, op.dest, [&](unsigned i, unsigned j) {
    return fp_ops::fp_bits(std::fma(as_f32(acc_vec_at(state, op.lhs, i, j)),
                                    as_f32(acc_vec_at(state, op.rhs, i, j)),
                                    as_f32(acc_vec_at(state, op.addend, i, j))));
  });
}

void execute(const MaskInstr &op, State &state) {
  const auto bounds = state.scalar.read_x(op.bounds);
  write_elements(state, op.dest, [&](unsigned i, unsigned j) {
    bool keep;
    if (op.op == MaskOp::tril)
      keep = static_cast<std::int64_t>(j) - i <= std::bit_cast<std::int64_t>(bounds);
    else if (op.dest.domain == NpuDomain::vec)
      keep = j < bounds;
    else
      keep = i < static_cast<std::uint32_t>(bounds) && j < (bounds >> 32);
    return keep ? acc_vec_at(state, op.src, i, j) : op.fill;
  });
}

} // namespace tile_npu
