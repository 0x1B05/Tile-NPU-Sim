#pragma once

#include <cstddef>
#include <cstdint>

namespace tile_npu {

inline constexpr std::size_t MATRIX_EXTENT = 32;
inline constexpr std::size_t MATRIX_ELEMENTS = MATRIX_EXTENT * MATRIX_EXTENT;

inline constexpr std::size_t NUM_LT = 32;
inline constexpr std::size_t NUM_RT = 32;
inline constexpr std::size_t NUM_ACC = 16;
inline constexpr std::size_t NUM_VEC = 32;
inline constexpr std::size_t NUM_MATC = 4;
inline constexpr std::size_t NUM_CONFIG_REGS = 8;
inline constexpr std::size_t NUM_SCALAR_REGS = 32;

inline constexpr std::size_t VECTOR_LANES = 32;

inline constexpr std::uint64_t INSTR_BYTES = 4;
inline constexpr std::uint64_t U48_MAX = 0xffffffffffff;
inline constexpr std::uint64_t SPM_BASE = 0x40000000;
inline constexpr std::size_t SPM_SIZE = 16 * 1024;

} // namespace tile_npu
