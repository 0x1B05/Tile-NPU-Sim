#include "execute.h"

#include "fp.h"
#include "operand.h"

#include <algorithm>
#include <bit>
#include <cmath>

namespace tile_npu {
using enum NpuDomain;

void execute(const MmaInstr &op, State &state) {
  const auto a = bound_shape(state, op.lhs);
  const auto b = bound_shape(state, op.rhs);
  auto &dest = state.c[op.dest.index];
  const auto lhs_tile = matrix_view(state.lt[op.lhs.index].data);
  const auto rhs_tile = matrix_view(state.rt[op.rhs.index].data);
  const auto result = matrix_view(dest.data);
  const Shape output{op.vector ? std::uint8_t{1} : a.rows, b.rows};
  for_elements(output, [&](unsigned i, unsigned j) {
    const auto lhs_row = op.vector ? op.row : i;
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
    const auto value = static_cast<float>(std::bit_cast<std::int32_t>(src.at(i, j)));
    auto &out = acc_vec_at(state, op.dest, i, j);
    const float scaled_row = value * as_f32(row[i]);
    const float scaled = scaled_row * as_f32(col[j]);
    out = fp_ops::fp_bits(op.add ? as_f32(out) + scaled : scaled);
  });
}

void execute(const QuantInstr &op, State &state) {
  const auto dest = bound_shape(state, op.dest);
  const auto &scale = state.v[op.scale.index].data;
  if (op.dest.domain == lt) {
    const auto src = matrix_view(state.a[op.src.index].data);
    const auto tile = matrix_view(state.lt[op.dest.index].data);
    for_elements(dest, [&](unsigned i, unsigned j) {
      const float q = as_f32(src.at(i, j)) / as_f32(scale[i]);
      const float rounded = std::isnan(q) ? 0.0f : std::nearbyint(std::clamp(q, -127.0f, 127.0f));
      tile.at(i, j) = static_cast<std::uint8_t>(static_cast<std::int8_t>(rounded));
    });
  } else {
    const auto src = matrix_view(state.lt[op.src.index].data);
    const auto accumulator = matrix_view(state.a[op.dest.index].data);
    for_elements(dest, [&](unsigned i, unsigned j) {
      const auto value = std::bit_cast<std::int8_t>(src.at(i, j));
      accumulator.at(i, j) = fp_ops::fp_bits(static_cast<float>(value) * as_f32(scale[i]));
    });
  }
}

} // namespace tile_npu
