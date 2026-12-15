#pragma once
#include "config.h"
#include "execute/matrix_view.h"
#include "utils/common.h"

namespace tile_npu {

inline std::uint64_t resolve_index(LaneIndex index, const ScalarState &state) {
  if (const auto *x = std::get_if<ScalarRegister>(&index)) return state.read_x(x->index);
  return std::get<std::uint8_t>(index);
}

template <typename Fn> void for_elements(Shape shape, Fn fn) {
  for (unsigned i = 0; i < shape.rows; ++i)
    for (unsigned j = 0; j < shape.cols; ++j)
      fn(i, j);
}

template <typename S> auto &acc_vec_at(S &state, NpuRegister reg, unsigned row, unsigned col) {
  switch (reg.domain) {
  case NpuDomain::acc: return matrix_view(state.a[reg.index].data).at(row, col);
  case NpuDomain::vec: return state.v[reg.index].data[col];
  default: unreachable("expected an Acc or Vec register");
  }
}

template <typename Fn> void write_elements(State &state, NpuRegister dest, Fn value) {
  for_elements(bound_shape(state, dest),
               [&](unsigned i, unsigned j) { acc_vec_at(state, dest, i, j) = value(i, j); });
}
} // namespace tile_npu
