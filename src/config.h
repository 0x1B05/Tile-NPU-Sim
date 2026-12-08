#pragma once

#include "tile_npu/decode.h"
#include "tile_npu/state.h"

#include <optional>

namespace tile_npu {

struct Shape {
  std::uint8_t rows, cols;
  friend bool operator==(Shape, Shape) = default;
};

const RegisterBinding &register_binding(const State &state, NpuRegister reg);
Shape bound_shape(const State &state, NpuRegister reg);
std::uint32_t bound_stride(const State &state, NpuRegister reg);
std::optional<ErrorFlag> apply_config(State &state, const NpuConfigInstr &instr);

} // namespace tile_npu
