#pragma once

#include "tile_npu/instruction.h"
#include "utils/bits.h"
#include "utils/common.h"

#include <cfenv>
#include <cmath>
#include <cstdint>

namespace tile_npu {

// NPU floating-point operations observe the default environment (RNE
// rounding, default subnormal handling) whatever FP state the embedding host
// left active, so execution results depend only on architectural inputs.
class FpEnvGuard {
public:
  FpEnvGuard() {
    std::fegetenv(&saved_);
    std::fesetenv(FE_DFL_ENV);
  }

  ~FpEnvGuard() { std::fesetenv(&saved_); }

  FpEnvGuard(const FpEnvGuard &) = delete;
  FpEnvGuard &operator=(const FpEnvGuard &) = delete;

private:
  std::fenv_t saved_;
};

namespace fp_ops {

inline constexpr std::uint32_t CANONICAL_NAN = 0x7fc00000u;

inline std::uint32_t fp_bits(float value) {
  return std::isnan(value) ? CANONICAL_NAN : as_u32(value);
}

inline std::uint32_t extremum(std::uint32_t a, std::uint32_t b, bool max) {
  const float lhs = as_f32(a), rhs = as_f32(b);
  if (std::isnan(lhs)) return b;
  if (std::isnan(rhs)) return a;
  if (lhs == rhs && lhs == 0.0f) return max ? a & b : a | b;
  return (max ? rhs > lhs : rhs < lhs) ? b : a;
}

inline std::uint32_t binary(BinaryOp op, std::uint32_t a, std::uint32_t b) {
  const float lhs = as_f32(a), rhs = as_f32(b);
  switch (op) {
  case BinaryOp::add: return fp_bits(lhs + rhs);
  case BinaryOp::sub: return fp_bits(lhs - rhs);
  case BinaryOp::mul: return fp_bits(lhs * rhs);
  case BinaryOp::min:
  case BinaryOp::max:
    if (std::isnan(lhs) && std::isnan(rhs)) return CANONICAL_NAN;
    return extremum(a, b, op == BinaryOp::max);
  }
  unreachable("unknown binary operation");
}

inline std::uint32_t unary(UnaryOp op, std::uint32_t bits) {
  const float x = as_f32(bits);
  switch (op) {
  case UnaryOp::abs: return bits & 0x7fffffffu;
  case UnaryOp::neg: return bits ^ 0x80000000u;
  case UnaryOp::exp2: return fp_bits(std::exp2(x));
  case UnaryOp::rcp: return fp_bits(1.0f / x);
  case UnaryOp::rsqrt: return fp_bits(static_cast<float>(1.0 / std::sqrt(static_cast<double>(x))));
  }
  unreachable("unknown unary operation");
}

} // namespace fp_ops

} // namespace tile_npu
