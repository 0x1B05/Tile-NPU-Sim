#include "execute.h"

#include "arithmetic/fp.h"
#include "operand.h"
#include "utils/common.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <span>

namespace tile_npu {
namespace {
using enum NpuDomain;

// The ISA reduction tree combines adjacent pairs at each level; an odd final
// node advances unchanged. The input span is reduced in place.
template <typename T, typename PairOp> T tree_reduce(std::span<T> nodes, PairOp pair_op) {
  if (nodes.empty()) {
    unreachable("tree_reduce requires a non-empty node span");
  }
  while (nodes.size() > 1) {
    std::size_t next = 0;
    for (std::size_t i = 0; i + 1 < nodes.size(); i += 2) {
      nodes[next++] = pair_op(nodes[i], nodes[i + 1]);
    }
    if (nodes.size() % 2 != 0) {
      nodes[next++] = nodes.back();
    }
    nodes = nodes.first(next);
  }
  return nodes.front();
}

struct Reduction {
  std::uint32_t index;
  std::uint32_t bits;
};

Reduction reduce_row(const ReduceInstr &op, const State &state, unsigned row, unsigned cols) {
  std::array<Reduction, VECTOR_LANES> values;
  for (unsigned j = 0; j < cols; ++j) {
    auto bits = acc_vec_at(state, op.src, row, j);
    if (op.op == ReduceOp::sum && std::isnan(as_f32(bits))) bits = fp_ops::CANONICAL_NAN;
    if (op.op == ReduceOp::sumsq) bits = fp_ops::binary(BinaryOp::mul, bits, bits);
    if (op.op == ReduceOp::absmax)
      bits = std::isnan(as_f32(bits)) ? 0 : fp_ops::unary(UnaryOp::abs, bits);
    values[j] = {j, bits};
  }
  return tree_reduce(std::span(values).first(cols), [&](Reduction a, Reduction b) {
    switch (op.op) {
    case ReduceOp::sum:
    case ReduceOp::sumsq: return Reduction{0, fp_ops::binary(BinaryOp::add, a.bits, b.bits)};
    case ReduceOp::max:
    case ReduceOp::absmax:
      if (std::isnan(as_f32(a.bits)) && std::isnan(as_f32(b.bits))) return a;
      return Reduction{0, fp_ops::extremum(a.bits, b.bits, true)};
    case ReduceOp::argmax:
      if (std::isnan(as_f32(b.bits))) return a;
      return std::isnan(as_f32(a.bits)) || as_f32(b.bits) > as_f32(a.bits) ? b : a;
    }
    unreachable("unknown reduction");
  });
}

} // namespace

void execute(const ReduceInstr &op, State &state) {
  const auto src = bound_shape(state, op.src);
  const bool argmax = op.op == ReduceOp::argmax;
  auto &dest = state.v[op.dest.index].data;
  if (op.src.domain == acc) {
    for (unsigned i = 0; i < src.rows; ++i) {
      const auto [index, bits] = reduce_row(op, state, i, src.cols);
      dest[i] = argmax ? index : bits;
      if (argmax) state.v[op.value_dest.index].data[i] = bits;
    }
  } else {
    const auto [index, bits] = reduce_row(op, state, 0, src.cols);
    std::fill_n(dest.begin(), bound_shape(state, op.dest).cols, argmax ? index : bits);
    if (argmax)
      std::fill_n(state.v[op.value_dest.index].data.begin(), bound_shape(state, op.value_dest).cols,
                  bits);
  }
}

} // namespace tile_npu
