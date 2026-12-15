#include "execute/execute.h"

#include "execute/arithmetic/fp.h"
#include "execute/operand.h"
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

std::uint32_t leaf_bits(ReduceOp op, std::uint32_t bits) {
  switch (op) {
  case ReduceOp::sum: return std::isnan(as_f32(bits)) ? fp_ops::CANONICAL_NAN : bits;
  case ReduceOp::sumsq: return fp_ops::binary(BinaryOp::mul, bits, bits);
  case ReduceOp::max: return bits;
  case ReduceOp::absmax: return std::isnan(as_f32(bits)) ? 0u : fp_ops::unary(UnaryOp::abs, bits);
  default: unreachable("unknown reduction");
  }
}

std::uint32_t combine(ReduceOp op, std::uint32_t a, std::uint32_t b) {
  switch (op) {
  case ReduceOp::sum:
  case ReduceOp::sumsq: return fp_ops::binary(BinaryOp::add, a, b);
  case ReduceOp::max:
  case ReduceOp::absmax:
    if (std::isnan(as_f32(a)) && std::isnan(as_f32(b))) return a;
    return fp_ops::extremum(a, b, true);
  default: unreachable("unknown reduction");
  }
}

std::uint32_t reduce_row(const ReduceInstr &op, const State &state, unsigned row, unsigned cols) {
  std::array<std::uint32_t, VECTOR_LANES> values;
  for (unsigned j = 0; j < cols; ++j)
    values[j] = leaf_bits(op.op, acc_vec_at(state, op.src, row, j));
  return tree_reduce(std::span(values).first(cols),
                     [&](std::uint32_t a, std::uint32_t b) { return combine(op.op, a, b); });
}

struct Candidate {
  std::uint32_t index;
  std::uint32_t bits;
};

Candidate argmax_row(const ArgmaxInstr &op, const State &state, unsigned row, unsigned cols) {
  std::array<Candidate, VECTOR_LANES> values;
  for (unsigned j = 0; j < cols; ++j)
    values[j] = {j, acc_vec_at(state, op.src, row, j)};
  return tree_reduce(std::span(values).first(cols), [](Candidate a, Candidate b) {
    if (std::isnan(as_f32(b.bits))) return a;
    return std::isnan(as_f32(a.bits)) || as_f32(b.bits) > as_f32(a.bits) ? b : a;
  });
}

void broadcast(State &state, NpuRegister dest, std::uint32_t bits) {
  std::fill_n(state.v[dest.index].data.begin(), bound_shape(state, dest).cols, bits);
}

} // namespace

void execute(const ReduceInstr &op, State &state) {
  const auto src = bound_shape(state, op.src);
  if (op.src.domain == vec) {
    broadcast(state, op.dest, reduce_row(op, state, 0, src.cols));
    return;
  }
  for (unsigned i = 0; i < src.rows; ++i)
    state.v[op.dest.index].data[i] = reduce_row(op, state, i, src.cols);
}

void execute(const ArgmaxInstr &op, State &state) {
  const auto src = bound_shape(state, op.src);
  if (op.src.domain == vec) {
    const auto [index, bits] = argmax_row(op, state, 0, src.cols);
    broadcast(state, op.index_dest, index);
    broadcast(state, op.value_dest, bits);
    return;
  }
  for (unsigned i = 0; i < src.rows; ++i) {
    const auto [index, bits] = argmax_row(op, state, i, src.cols);
    state.v[op.index_dest.index].data[i] = index;
    state.v[op.value_dest.index].data[i] = bits;
  }
}

} // namespace tile_npu
