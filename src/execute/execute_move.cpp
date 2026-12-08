#include "execute.h"
#include "operand.h"
#include "utils/common.h"
#include <algorithm>

namespace tile_npu {
void execute(const RowLaneInstr &op, State &state) {
  const auto d = bound_shape(state, op.dest);
  const auto index = static_cast<unsigned>(lane_index(op.index, state.scalar));
  switch (op.op) {
  case RowLaneOp::insert_row:
    for (unsigned j = 0; j < d.cols; ++j)
      word(state, op.dest, index, j) = word(state, std::get<NpuRegister>(op.src), 0, j);
    break;
  case RowLaneOp::extract_row:
    for (unsigned j = 0; j < d.cols; ++j)
      word(state, op.dest, 0, j) = word(state, std::get<NpuRegister>(op.src), index, j);
    break;
  case RowLaneOp::insert_lane:
    word(state, op.dest, 0, index) = state.scalar.read_x(std::get<ScalarRegister>(op.src).index);
    break;
  case RowLaneOp::broadcast_lane: {
    const auto value = word(state, std::get<NpuRegister>(op.src), 0, index);
    std::fill_n(state.v[op.dest.index].data.begin(), d.cols, value);
    break;
  }
  }
}

void execute(const FillInstr &op, State &state) {
  const auto bits =
      std::visit(Overloaded{[&](ScalarRegister x) {
                              return static_cast<std::uint32_t>(state.scalar.read_x(x.index));
                            },
                            [](std::uint16_t bf16) { return std::uint32_t{bf16} << 16; }},
                 op.source);
  write_elements(state, op.dest, [bits](unsigned, unsigned) { return bits; });
}

void execute(const CopyInstr &op, State &state) {
  write_elements(state, op.dest, [&](unsigned i, unsigned j) { return word(state, op.src, i, j); });
}

} // namespace tile_npu
