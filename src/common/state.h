#pragma once

#include "common/constants.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>

namespace tile_npu {

using Tile = std::array<std::uint8_t, MATRIX_ELEMENTS>;
using Acc = std::array<std::uint32_t, MATRIX_ELEMENTS>;
using Vec = std::array<std::uint32_t, VECTOR_LANES>;

struct MatrixConfig {
  std::uint8_t max_row = 31;
  std::uint8_t max_col = 31;
};

struct VectorConfig {
  std::uint8_t max_idx = 31;
};

struct MemoryDescriptor {
  std::uint32_t stride_bytes = 0;
};

struct RegisterBinding {
  std::uint8_t cfg_id = 0;
  std::uint8_t md_id = 0;
};

template <typename Storage> struct BoundRegister {
  Storage data{};
  RegisterBinding binding{};
};

struct MatC {
  // Raw two's-complement i32 bits, allowing unsigned wraparound arithmetic.
  Acc data{};
  MatrixConfig bounds{};
  bool valid = false;
};

class ScalarState {
public:
  std::uint64_t pc = 0;

  std::uint64_t read_x(std::size_t index) const { return x_.at(index); }

  void write_x(std::size_t index, std::uint64_t value) { x_.at(index) = index == 0 ? 0 : value; }

private:
  std::array<std::uint64_t, NUM_SCALAR_REGS> x_{};
};

enum class RunStatus { idle, running, done, fault };

enum class ErrorFlag : std::uint32_t {
  inst_misalign = 1u << 0,
  inst_fault = 1u << 1,
  illegal_inst = 1u << 2,
  scalar_mem_misalign = 1u << 3,
  scalar_mem_fault = 1u << 4,
  ebreak_stop = 1u << 5,
  cfg_value_err = 1u << 8,
  cfg_usage_err = 1u << 9,
  npu_mem_misalign = 1u << 10,
  npu_mem_fault = 1u << 16,
  mxu_err = 1u << 17,
};

struct HostStatus {
  RunStatus status = RunStatus::idle;
  std::uint32_t err_flags = 0;
  // Presence matters internally: address zero is a valid first report.
  std::optional<std::uint64_t> err_pc;
  std::optional<std::uint64_t> err_addr;
};

struct State {
  ScalarState scalar{};
  std::array<BoundRegister<Tile>, NUM_LT> lt{};
  std::array<BoundRegister<Tile>, NUM_RT> rt{};
  std::array<BoundRegister<Acc>, NUM_ACC> a{};
  std::array<BoundRegister<Vec>, NUM_VEC> v{};
  std::array<MatC, NUM_MATC> c{};

  std::array<MatrixConfig, NUM_CONFIG_REGS> mc{};
  std::array<VectorConfig, NUM_CONFIG_REGS> vc{};
  std::array<MemoryDescriptor, NUM_CONFIG_REGS> md{};
  std::uint64_t next_ticket = 1;
  std::uint64_t completed_ticket = 0;
  HostStatus host{};
};

} // namespace tile_npu
