#include "execute/execute.h"

#include "execute/arithmetic/fp.h"
#include "execute/arithmetic/quant.h"
#include "execute/operand.h"

#include <bit>

namespace tile_npu {
using enum NpuDomain;

void execute(const MmaInstr &op, State &state) {
  const auto a = bound_shape(state, op.lhs);
  const auto b = bound_shape(state, op.rhs);
  auto &dest = state.c[op.dest.index];
  const auto lhs_tile = matrix_view(state.lt[op.lhs.index].data);
  const auto rhs_tile = matrix_view(state.rt[op.rhs.index].data);
  const auto result = matrix_view(dest.data);
  const Shape output{op.lhs_row ? std::uint8_t{1} : a.rows, b.rows};
  for_elements(output, [&](unsigned i, unsigned j) {
    const auto lhs_row = op.lhs_row ? *op.lhs_row : i;
    auto &out = result.at(i, j);
    std::uint32_t partial = op.accumulate ? out : 0;
    for (unsigned k = 0; k < a.cols; ++k) {
      const auto lhs = std::bit_cast<std::int8_t>(lhs_tile.at(lhs_row, k));
      const auto rhs = std::bit_cast<std::int8_t>(rhs_tile.at(j, k));
      partial += static_cast<std::uint32_t>(lhs * rhs);
    }
    out = partial;
  });
  dest.valid = true;
  dest.bounds = {static_cast<std::uint8_t>(output.rows - 1),
                 static_cast<std::uint8_t>(output.cols - 1)};
}

void execute(const DrainInstr &op, State &state) {
  const auto dest = bound_shape(state, op.dest);
  const auto row = state.v[op.row_scale.index].data;
  const auto col = state.v[op.col_scale.index].data;
  const auto src = matrix_view(state.c[op.src.index].data);
  for_elements(dest, [&](unsigned i, unsigned j) {
    const auto scaled = dequant_matc(src.at(i, j), row[i], col[j]);
    auto &out = acc_vec_at(state, op.dest, i, j);
    out = op.add ? fp_ops::binary(BinaryOp::add, out, scaled) : scaled;
  });
}

void execute(const QuantInstr &op, State &state) {
  const auto dest = bound_shape(state, op.dest);
  const auto &scale = state.v[op.scale.index].data;
  if (op.dest.domain == lt) {
    const auto src = matrix_view(state.a[op.src.index].data);
    const auto tile = matrix_view(state.lt[op.dest.index].data);
    for_elements(
        dest, [&](unsigned i, unsigned j) { tile.at(i, j) = quant_q8s32(src.at(i, j), scale[i]); });
  } else {
    const auto src = matrix_view(state.lt[op.src.index].data);
    const auto accumulator = matrix_view(state.a[op.dest.index].data);
    for_elements(dest, [&](unsigned i, unsigned j) {
      accumulator.at(i, j) = dequant_q8s32(src.at(i, j), scale[i]);
    });
  }
}

} // namespace tile_npu
