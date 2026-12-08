#pragma once
#include "config.h"
#include "matrix_view.h"

namespace tile_npu {

inline std::uint64_t lane_index(LaneIndex index, const ScalarState &state) {
  if (const auto *x = std::get_if<ScalarRegister>(&index)) return state.read_x(x->index);
  return std::get<std::uint8_t>(index);
}

template <typename Fn> void for_elements(Shape shape, Fn fn) {
  for (unsigned i = 0; i < shape.rows; ++i)
    for (unsigned j = 0; j < shape.cols; ++j)
      fn(i, j);
}

template <typename S> auto &word(S &state, NpuRegister reg, unsigned row, unsigned col) {
  if (reg.domain == NpuDomain::vec) return state.v[reg.index].data[col];
  return matrix_view(state.a[reg.index].data).at(row, col);
}

template <typename Fn> void write_elements(State &state, NpuRegister dest, Fn value) {
  for_elements(bound_shape(state, dest),
               [&](unsigned i, unsigned j) { word(state, dest, i, j) = value(i, j); });
}
} // namespace tile_npu
