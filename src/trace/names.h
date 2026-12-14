#pragma once

#include "tile_npu/instruction.h"
#include "utils/common.h"
#include <array>
#include <string>

namespace tile_npu::trace {
inline const char *prefix(NpuDomain domain) {
  constexpr std::array names{"lt", "rt", "a", "v", "c"};
  return names.at(static_cast<unsigned>(domain));
}

inline const char *config_reg_name(ConfigRegType reg_type) {
  constexpr std::array names{"mc", "vc", "md"};
  return names.at(static_cast<unsigned>(reg_type));
}

inline const char *binary_name(BinaryOp op) {
  constexpr std::array names{"add", "sub", "mul", "min", "max"};
  return names.at(static_cast<unsigned>(op));
}

inline std::string mnemonic(const MemInstr &op) {
  return std::string(prefix(op.reg.domain)) + (op.is_store() ? "store" : "load") +
         (op.is_transposed() ? ".t" : "");
}

inline std::string mnemonic(const GatherInstr &op) {
  return std::string(prefix(op.dest.domain)) + "load.gather";
}

inline std::string mnemonic(const FillInstr &op) {
  return std::string(prefix(op.dest.domain)) +
         (std::holds_alternative<ScalarRegister>(op.source) ? "fillx" : "fill");
}

inline std::string mnemonic(const CopyInstr &op) {
  return std::string(prefix(op.dest.domain)) + "copy";
}

inline std::string mnemonic(const RowLaneInstr &op) {
  constexpr std::array names{"ainsert.row", "aextract.row", "vinsert", "vbroadcast"};
  return names.at(static_cast<unsigned>(op.op));
}

inline std::string mnemonic(const EbinInstr &op) {
  return std::string(prefix(op.dest.domain)) + binary_name(op.op) +
         (std::holds_alternative<ScalarRegister>(op.rhs) ? "x" : "");
}

inline std::string mnemonic(const BcastInstr &op) {
  return std::string("a") + binary_name(op.op) + (op.by_col ? "v.bycol" : "v.byrow");
}

inline std::string mnemonic(const EunInstr &op) {
  constexpr std::array names{"abs", "neg", "exp2.approx", "rcp.approx", "rsqrt.approx"};
  return std::string(prefix(op.dest.domain)) + names.at(static_cast<unsigned>(op.op));
}

inline std::string mnemonic(const FmaInstr &op) {
  return std::string(prefix(op.dest.domain)) + "fmadd";
}

inline std::string mnemonic(const MaskInstr &op) {
  return std::string(prefix(op.dest.domain)) + (op.op == MaskOp::tril ? "mask.tril" : "mask.tail");
}

inline std::string mnemonic(const ReduceInstr &op) {
  const std::string prefix = op.src.domain == NpuDomain::acc ? "areduce.rows." : "vreduce.";
  switch (op.op) {
  case ReduceOp::sum: return prefix + "sum";
  case ReduceOp::max: return prefix + "max";
  case ReduceOp::sumsq: return prefix + "sumsq";
  case ReduceOp::absmax: return prefix + "absmax";
  default: unreachable("unknown reduction");
  }
}

inline std::string mnemonic(const ArgmaxInstr &op) {
  return op.src.domain == NpuDomain::acc ? "areduce.rows.argmax" : "vreduce.argmax";
}

inline std::string mnemonic(const MmaInstr &op) {
  return std::string(op.lhs_row ? "vmma.nt." : "mma.nt.") + (op.accumulate ? "acc" : "zero");
}

inline std::string mnemonic(const DrainInstr &op) {
  return std::string(prefix(op.dest.domain)) + (op.add ? "drain.add" : "drain");
}

inline std::string mnemonic(const QuantInstr &op) {
  return op.dest.domain == NpuDomain::lt ? "aquant.rows.q8s32" : "ltdequant.rows.f32";
}
} // namespace tile_npu::trace
