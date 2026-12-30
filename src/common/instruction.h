#pragma once

#include "common/constants.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <variant>

namespace tile_npu {

using RegisterIndex = std::uint8_t;

struct ScalarRegs {
  RegisterIndex dest = 0;
  RegisterIndex src1 = 0;
  RegisterIndex src2 = 0;
};

// clang-format off
enum class ScalarOp {
  // RV64I
  lui,   auipc,  jal,    jalr,                            // U/J
  lb,    lh,     lw,     ld,    lbu,   lhu,   lwu,        // load
  sb,    sh,     sw,     sd,                              // store
  beq,   bne,    blt,    bge,   bltu,  bgeu,              // branch
  addi,  slti,   sltiu,  xori,  ori,   andi,              // op-imm
  slli,  srli,   srai,                                    // op-imm shift
  addiw, slliw,  srliw,  sraiw,                           // op-imm-32
  add,   sub,    sll,    slt,   sltu,  bit_xor,           // op
  srl,   sra,    bit_or, bit_and,
  addw,  subw,   sllw,   srlw,  sraw,                     // op-32
  fence, ebreak,                                         // misc-mem / system
  fence_i,                                                // Zifencei
  cbo_inval, cbo_clean, cbo_flush,                         // Zicbom

  // RV64M
  mul,   mulh,   mulhsu, mulhu, div,   divu,  rem,  remu, // M op
  mulw,  divw,   divuw,  remw,  remuw,                    // M op-32
};

struct ScalarInstr {
  ScalarOp op;
  ScalarRegs regs;
  // Signed offset/value, shift amount, or raw 12-bit FENCE control field.
  std::int32_t imm = 0;
};

// clang-format on
enum class NpuDomain : std::uint8_t {
  lt = 0b00,
  rt = 0b01,
  acc = 0b10,
  vec = 0b11,
  matc = 4, // Not encoded by dom2.
};

struct NpuRegister {
  NpuDomain domain = NpuDomain::lt;
  RegisterIndex index = 0;
  friend bool operator==(NpuRegister, NpuRegister) = default;
};

constexpr std::size_t register_count(NpuDomain domain) {
  switch (domain) {
  case NpuDomain::lt: return NUM_LT;
  case NpuDomain::rt: return NUM_RT;
  case NpuDomain::acc: return NUM_ACC;
  case NpuDomain::vec: return NUM_VEC;
  case NpuDomain::matc: return NUM_MATC;
  }
  return 0;
}

constexpr std::uint32_t element_bytes(NpuDomain domain) {
  return domain == NpuDomain::lt || domain == NpuDomain::rt ? 1 : 4;
}

constexpr std::uint32_t default_stride(NpuDomain domain) {
  return domain == NpuDomain::vec ? element_bytes(domain) : MATRIX_EXTENT * element_bytes(domain);
}

enum class MemOp : std::uint8_t {
  load = 0b000,
  store = 0b001,
  load_transposed = 0b100,
  store_transposed = 0b101,
};

struct MemInstr {
  MemOp op;
  NpuRegister reg;
  RegisterIndex base;
  std::uint32_t offset_bytes;

  bool is_store() const { return op == MemOp::store || op == MemOp::store_transposed; }

  bool is_transposed() const {
    return op == MemOp::load_transposed || op == MemOp::store_transposed;
  }
};

struct GatherInstr {
  NpuRegister dest;
  RegisterIndex base;
  RegisterIndex index_vec;
};

struct ScalarRegister {
  RegisterIndex index;
};

using RegisterSource = std::variant<NpuRegister, ScalarRegister>;
using LaneIndex = std::variant<std::uint8_t, ScalarRegister>;

struct FillInstr {
  NpuRegister dest;
  std::variant<std::uint16_t, ScalarRegister> source; // BF16 bits or scalar low word.
};

struct CopyInstr {
  NpuRegister dest;
  NpuRegister src;
};

enum class RowLaneOp : std::uint8_t {
  insert_row = 0b000,
  extract_row = 0b001,
  insert_lane = 0b010,
  broadcast_lane = 0b011,
};

struct RowLaneInstr {
  RowLaneOp op;
  NpuRegister dest;
  RegisterSource src;
  LaneIndex index;
};

enum class BinaryOp : std::uint8_t {
  add = 0b000,
  sub = 0b001,
  mul = 0b010,
  min = 0b011,
  max = 0b100,
};

struct EbinInstr {
  BinaryOp op;
  NpuRegister dest;
  NpuRegister lhs;
  RegisterSource rhs;
};

struct BcastInstr {
  BinaryOp op;
  NpuRegister dest;
  NpuRegister matrix;
  NpuRegister vector;
  bool by_col;
};

enum class UnaryOp : std::uint8_t {
  abs = 0b000,
  neg = 0b001,
  exp2 = 0b010,
  rcp = 0b011,
  rsqrt = 0b100,
};

struct EunInstr {
  UnaryOp op;
  NpuRegister dest;
  NpuRegister src;
};

struct FmaInstr {
  NpuRegister dest;
  NpuRegister lhs;
  NpuRegister rhs;
  NpuRegister addend;
};

inline constexpr std::array MASK_FILLS{0u, 0x3f800000u, 0xbf800000u, 0x7f800000u, 0xff800000u};

enum class MaskOp : std::uint8_t { tail = 0b000, tril = 0b001 };

struct MaskInstr {
  MaskOp op;
  NpuRegister dest;
  NpuRegister src;
  std::uint32_t fill;
  RegisterIndex bounds;
};

enum class ReduceOp : std::uint8_t {
  sum = 0b000,
  max = 0b001,
  sumsq = 0b010,
  absmax = 0b100,
};

struct ReduceInstr {
  ReduceOp op;
  NpuRegister dest;
  NpuRegister src;
};

struct ArgmaxInstr {
  NpuRegister index_dest;
  NpuRegister value_dest;
  NpuRegister src;
};

struct MmaInstr {
  NpuRegister dest;
  NpuRegister lhs;
  NpuRegister rhs;
  bool accumulate;
  std::optional<std::uint8_t> lhs_row;
};

struct DrainInstr {
  NpuRegister dest;
  NpuRegister src;
  NpuRegister row_scale;
  NpuRegister col_scale;
  bool add;
};

struct QuantInstr {
  NpuRegister dest;
  NpuRegister src;
  NpuRegister scale;
};

enum class ConfigRegType : std::uint8_t { mc = 0b00, vc = 0b01, md = 0b10 };

struct CfgSetiInstr {
  ConfigRegType reg_type;
  RegisterIndex dest;
  std::uint16_t immediate;
};

struct CfgSetxInstr {
  ConfigRegType reg_type;
  RegisterIndex dest;
  RegisterIndex a, b;
};

struct CfgBindInstr {
  NpuRegister first;
  RegisterIndex config_id;
  std::uint8_t last_offset;
  bool memory;
};

enum class SysOp : std::uint8_t {
  fence_mem = 0b000,
  fence_all = 0b001,
  kernel_end = 0b010,
  mark_spm = 0b011,
  wait_spm = 0b100,
};

struct SysInstr {
  SysOp op;
  RegisterIndex reg = 0; // xD for mark.spm, xS for wait.spm.
};

} // namespace tile_npu
