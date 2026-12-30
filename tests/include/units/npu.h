#pragma once

#include "common/instruction.h"

namespace tile_npu::test {

constexpr auto code(NpuDomain domain) { return static_cast<unsigned>(domain); }

constexpr std::uint32_t npu_r(unsigned q, unsigned major, unsigned selector, unsigned op,
                              unsigned d = 0, unsigned a = 0, unsigned b = 0, unsigned aux = 0) {
  return major << 28 | selector << 25 | op << 22 | aux << 17 | b << 12 | a << 7 | d << 2 | q;
}

constexpr std::uint32_t npu_i(unsigned q, unsigned major, unsigned selector, unsigned d,
                              unsigned imm) {
  return major << 28 | selector << 26 | imm << 7 | d << 2 | q;
}

constexpr std::uint32_t ebin(NpuDomain domain, BinaryOp op, unsigned d, unsigned lhs,
                             unsigned rhs) {
  return npu_r(0, 0, 2 * code(domain), static_cast<unsigned>(op), d, lhs, rhs);
}

constexpr std::uint32_t ebin_x(NpuDomain domain, BinaryOp op, unsigned d, unsigned lhs,
                               unsigned x) {
  return npu_r(0, 0, 2 * code(domain) + 1, static_cast<unsigned>(op), d, lhs, x);
}

enum class BroadcastAxis { row, column };

constexpr std::uint32_t bcast(BinaryOp op, BroadcastAxis axis, unsigned d, unsigned matrix,
                              unsigned vector) {
  return npu_r(0, 1, static_cast<unsigned>(axis), static_cast<unsigned>(op), d, matrix, vector);
}

constexpr std::uint32_t eun(NpuDomain domain, UnaryOp op, unsigned d, unsigned src) {
  return npu_r(0, 2, 2 * code(domain), static_cast<unsigned>(op), d, src);
}

constexpr std::uint32_t fmadd(NpuDomain domain, unsigned d, unsigned lhs, unsigned rhs,
                              unsigned addend) {
  return npu_r(0, 3, 2 * code(domain), 0, d, lhs, rhs, addend);
}

enum class MaskFill { zero, one, minus_one, pos_inf, neg_inf };

constexpr std::uint32_t mask(NpuDomain domain, MaskOp op, unsigned d, unsigned src, unsigned bounds,
                             MaskFill fill) {
  return npu_r(0, 4, 2 * code(domain), static_cast<unsigned>(op), d, src, bounds,
               static_cast<unsigned>(fill));
}

constexpr std::uint32_t reduce(NpuDomain domain, ReduceOp op, unsigned d, unsigned src) {
  return npu_r(0, 5, 2 * code(domain), static_cast<unsigned>(op), d, src);
}

constexpr std::uint32_t argmax(NpuDomain domain, unsigned index_dst, unsigned value_dst,
                               unsigned src) {
  return npu_r(0, 5, 2 * code(domain), 0b011, index_dst, src, value_dst);
}

constexpr std::uint32_t aquant(unsigned tile, unsigned acc, unsigned scale) {
  return npu_r(2, 2, 0, 0, tile, acc, scale);
}

constexpr std::uint32_t ltdequant(unsigned acc, unsigned tile, unsigned scale) {
  return npu_r(2, 2, 0, 1, acc, tile, scale);
}

constexpr std::uint32_t mem(NpuDomain domain, MemOp op, unsigned d, unsigned base,
                            unsigned uimm10 = 0) {
  return npu_r(1, 0, 2 * code(domain), static_cast<unsigned>(op), d, base, uimm10 & 31,
               uimm10 >> 5);
}

constexpr std::uint32_t gather(NpuDomain domain, unsigned d, unsigned base, unsigned index_vec) {
  return npu_r(1, 0, 2 * code(domain), 0b010, d, base, index_vec);
}

constexpr std::uint32_t fill(NpuDomain domain, unsigned d, unsigned bf16) {
  return npu_i(1, 1, code(domain), d, bf16);
}

constexpr std::uint32_t fillx(NpuDomain domain, unsigned d, unsigned x) {
  return npu_r(1, 2, 2 * code(domain), 0, d, x);
}

constexpr std::uint32_t copy(NpuDomain domain, unsigned d, unsigned s) {
  return npu_r(1, 2, 2 * code(domain), 1, d, s);
}

constexpr std::uint32_t row_lane(RowLaneOp op, unsigned d, unsigned s, unsigned index,
                                 bool scalar_index = false) {
  return npu_r(1, 3, scalar_index, static_cast<unsigned>(op), d, s, index);
}

constexpr std::uint32_t mma(unsigned d, unsigned a, unsigned b, bool accumulate = false) {
  return npu_r(2, 0, 0, accumulate, d, a, b);
}

constexpr std::uint32_t vmma(unsigned d, unsigned a, unsigned b, unsigned row,
                             bool accumulate = false) {
  return npu_r(2, 0, 0, 2 + accumulate, d, a, b, row);
}

constexpr std::uint32_t drain(NpuDomain domain, unsigned d, unsigned c, unsigned row_scale,
                              unsigned col_scale, bool add = false) {
  return npu_r(2, 1, 2 * code(domain), add, d, row_scale, col_scale, c);
}

constexpr std::uint32_t seti(ConfigRegType reg_type, unsigned dest, unsigned imm) {
  return npu_i(2, 4, static_cast<unsigned>(reg_type), dest, imm);
}

constexpr std::uint32_t setx(ConfigRegType reg_type, unsigned dest, unsigned a, unsigned b = 0) {
  return npu_r(2, 5, 2 * static_cast<unsigned>(reg_type), 0, dest, a, b);
}

constexpr std::uint32_t bind_cfg(NpuDomain domain, unsigned first, unsigned config_id,
                                 unsigned last_offset = 0) {
  return npu_r(2, 6, 2 * code(domain), 0, first, config_id, last_offset);
}

constexpr std::uint32_t bind_mem(NpuDomain domain, unsigned first, unsigned config_id,
                                 unsigned last_offset = 0) {
  return npu_r(2, 6, 2 * code(domain) + 1, 0, first, config_id, last_offset);
}

constexpr std::uint32_t sys_instr(SysOp op) {
  return (0x7u << 28) | (static_cast<std::uint32_t>(op) << 22) | 0x2u;
}

constexpr std::uint32_t fence_mem() { return sys_instr(SysOp::fence_mem); }

constexpr std::uint32_t fence_all() { return sys_instr(SysOp::fence_all); }

constexpr std::uint32_t kernel_end() { return sys_instr(SysOp::kernel_end); }

constexpr std::uint32_t mark_spm(unsigned rd) { return sys_instr(SysOp::mark_spm) | (rd << 2); }

constexpr std::uint32_t wait_spm(unsigned rs1) { return sys_instr(SysOp::wait_spm) | (rs1 << 7); }

} // namespace tile_npu::test
