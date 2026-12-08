#include "config.h"
#include "execute.h"
#ifdef CONFIG_MTRACE
#include "trace/mtrace/mtrace.h"
#endif

#include "matrix_view.h"
#include "utils/common.h"
#include "utils/endian.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

namespace tile_npu {
namespace {

struct AccessInfo {
  std::array<std::uint64_t, MATRIX_ELEMENTS> addresses{};
  Shape shape{};
};

std::uint64_t element_address(const MemInstr &op, const State &state, std::uint64_t eff_addr,
                              std::uint64_t stride, unsigned row, unsigned col) {
  const bool is_vec = op.reg.domain == NpuDomain::vec;
  if (op.op == MemOp::gather) {
    const auto &indices = state.v[op.gather_index].data;
    if (is_vec) return eff_addr + indices[col] * stride;
    return eff_addr + indices[row] * stride + col; // LT gather selects a row of bytes.
  }
  if (is_vec) return eff_addr + col * stride;
  const auto elem_bytes = element_bytes(op.reg.domain);
  if (op.transpose()) return eff_addr + col * stride + row * elem_bytes;
  return eff_addr + row * stride + col * elem_bytes;
}

ExecuteResult resolve_access(AccessInfo &access, const MemInstr &op, const State &state,
                             const AddressSpace &memory) {
  access.shape = bound_shape(state, op.reg);
  const bool is_gather = op.op == MemOp::gather;
  if (is_gather) {
    const bool is_vec = op.reg.domain == NpuDomain::vec;
    const auto index_count = bound_shape(state, {NpuDomain::vec, op.gather_index}).cols;
    if (index_count < (is_vec ? access.shape.cols : access.shape.rows))
      return {.error = ErrorFlag::cfg_usage_err};
  }

  const auto eff_addr = state.scalar.read_x(op.base) + op.offset;
  const auto stride = bound_stride(state, op.reg);
  const auto elem_bytes = element_bytes(op.reg.domain);
  if (eff_addr % elem_bytes != 0 || stride % elem_bytes != 0)
    return access_fault(ErrorFlag::npu_mem_misalign, eff_addr);

  const auto addr_view = matrix_view(access.addresses);
  for (unsigned row = 0; row < access.shape.rows; ++row) {
    for (unsigned col = 0; col < access.shape.cols; ++col) {
      const auto addr = element_address(op, state, eff_addr, stride, row, col);
      if (addr > U48_MAX - (elem_bytes - 1) || !memory.contains(addr, elem_bytes))
        return access_fault(ErrorFlag::npu_mem_fault, addr);
      addr_view.at(row, col) = addr;
    }
  }
  return {};
}

template <typename Reg>
ExecuteResult mem_load(const AccessInfo &access, Reg &reg, AddressSpace &memory) {
  using Word = typename Reg::value_type;
  Reg staging;
  const auto staged = matrix_view(staging);
  const auto addr_view = matrix_view(access.addresses);
  for (unsigned row = 0; row < access.shape.rows; ++row) {
    for (unsigned col = 0; col < access.shape.cols; ++col) {
      const auto addr = addr_view.at(row, col);
      std::array<std::byte, sizeof(Word)> bytes{};
      if (!memory.read(addr, bytes)) return access_fault(ErrorFlag::npu_mem_fault, addr);
      staged.at(row, col) = load_le<Word>(bytes);
    }
  }

  const auto data = matrix_view(reg);
  for (unsigned row = 0; row < access.shape.rows; ++row)
    std::copy_n(staged.row(row).begin(), access.shape.cols, data.row(row).begin());
  return {};
}

template <typename Reg>
ExecuteResult mem_store(const AccessInfo &access, const Reg &reg, AddressSpace &memory) {
  using Word = typename Reg::value_type;
  const auto data = matrix_view(reg);
  const auto addr_view = matrix_view(access.addresses);
  for (unsigned row = 0; row < access.shape.rows; ++row) {
    for (unsigned col = 0; col < access.shape.cols; ++col) {
      const auto addr = addr_view.at(row, col);
      std::array<std::byte, sizeof(Word)> bytes{};
      store_le<Word>(data.at(row, col), bytes);
      if (!memory.write(addr, bytes)) return access_fault(ErrorFlag::npu_mem_fault, addr);
    }
  }
  return {};
}

} // namespace

ExecuteResult execute_memory(const MemInstr &op, ExecContext &ctx) {
  // Resolve gather addresses while the index vector still holds its input values.
  AccessInfo access;
  if (const auto result = resolve_access(access, op, ctx.state, ctx.memory); result.error)
    return result;

  const auto access_mem = [&](auto &reg) {
    const auto result = op.store() ? mem_store(access, reg.data, ctx.memory)
                                   : mem_load(access, reg.data, ctx.memory);
#ifdef CONFIG_MTRACE
    if (ctx.trace && !result.error)
      trace_memory(op, ctx.state, access.shape, access.addresses, *ctx.trace);
#endif
    return result;
  };
  switch (op.reg.domain) {
  case NpuDomain::lt: return access_mem(ctx.state.lt[op.reg.index]);
  case NpuDomain::rt: return access_mem(ctx.state.rt[op.reg.index]);
  case NpuDomain::acc: return access_mem(ctx.state.a[op.reg.index]);
  case NpuDomain::vec: return access_mem(ctx.state.v[op.reg.index]);
  default: unreachable("invalid memory register domain");
  }
}

} // namespace tile_npu
