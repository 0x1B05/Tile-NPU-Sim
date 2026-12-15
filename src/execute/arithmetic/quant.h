#pragma once

#include "execute/arithmetic/fp.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>

namespace tile_npu {

inline std::uint8_t quant_q8s32(std::uint32_t value, std::uint32_t scale) {
  const float q = as_f32(value) / as_f32(scale);
  if (std::isnan(q)) return 0;
  const float rounded = std::nearbyint(std::clamp(q, -127.0f, 127.0f));
  return static_cast<std::uint8_t>(static_cast<std::int8_t>(rounded));
}

inline std::uint32_t dequant_q8s32(std::uint8_t value, std::uint32_t scale) {
  return fp_ops::fp_bits(static_cast<float>(std::bit_cast<std::int8_t>(value)) * as_f32(scale));
}

inline std::uint32_t dequant_matc(std::uint32_t value, std::uint32_t row_scale,
                                  std::uint32_t col_scale) {
  const float sum = static_cast<float>(std::bit_cast<std::int32_t>(value));
  const float scaled_row = sum * as_f32(row_scale);
  return fp_ops::fp_bits(scaled_row * as_f32(col_scale));
}

} // namespace tile_npu
