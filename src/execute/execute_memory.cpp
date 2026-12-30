#include "execute/execute.h"

#include "config.h"
#include "execute/matrix_view.h"
#ifdef CONFIG_MTRACE
#include "trace/mtrace/mtrace.h"
#endif
#include "utils/common.h"
#include "utils/endian.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace tile_npu {
namespace {

struct AccessInfo {
  NpuRegister reg;
  Shape shape;
  std::uint64_t base;
  std::uint64_t stride;
  std::array<std::uint64_t, MATRIX_ELEMENTS> addresses{};

  AccessInfo(const State &state, NpuRegister reg, RegisterIndex base,
             std::uint32_t offset_bytes = 0)
      : reg(reg), shape(bound_shape(state, reg)), base(state.scalar.read_x(base) + offset_bytes),
        stride(bound_stride(state, reg)) {}
};

template <typename Offset>
ExecuteResult resolve_addresses(AccessInfo &access, const AddressSpace &memory, Offset offset) {
  const auto elem_bytes = element_bytes(access.reg.domain);
  if (access.base % elem_bytes != 0 || access.stride % elem_bytes != 0)
    return access_fault(ErrorFlag::npu_mem_misalign, access.base);

  const auto addr_view = matrix_view(access.addresses);
  // A gather's base need not itself be accessed. The first effective element
  // selects the region for the whole instruction, before any store or RF write.
  auto region = MemoryRegion::unknown;
  for (unsigned row = 0; row < access.shape.rows; ++row) {
    for (unsigned col = 0; col < access.shape.cols; ++col) {
      const auto addr = access.base + offset(row, col);
      if (addr > U48_MAX - (elem_bytes - 1)) return access_fault(ErrorFlag::npu_mem_fault, addr);
      const auto current = memory.region(addr, elem_bytes);
      if (!is_storage(current) || (region != MemoryRegion::unknown && current != region))
        return access_fault(ErrorFlag::npu_mem_fault, addr);
      region = current;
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

template <typename Instr>
ExecuteResult transfer(const Instr &op, const AccessInfo &access, ExecContext &ctx) {
  bool store = false;
  if constexpr (std::is_same_v<Instr, MemInstr>) store = op.is_store();

  const auto transfer_reg = [&](auto &reg) {
    const auto result =
        store ? mem_store(access, reg.data, ctx.memory) : mem_load(access, reg.data, ctx.memory);
#ifdef CONFIG_MTRACE
    if (ctx.trace && !result.error) trace_memory(op, ctx, access.shape, access.addresses);
#endif
    return result;
  };
  const auto index = access.reg.index;
  switch (access.reg.domain) {
  case NpuDomain::lt: return transfer_reg(ctx.state.lt[index]);
  case NpuDomain::rt: return transfer_reg(ctx.state.rt[index]);
  case NpuDomain::acc: return transfer_reg(ctx.state.a[index]);
  case NpuDomain::vec: return transfer_reg(ctx.state.v[index]);
  default: unreachable("invalid memory register domain");
  }
}

} // namespace

ExecuteResult execute_memory(const MemInstr &op, ExecContext &ctx) {
  AccessInfo access(ctx.state, op.reg, op.base, op.offset_bytes);
  const auto elem_bytes = element_bytes(op.reg.domain);
  const auto result = resolve_addresses(access, ctx.memory, [&](unsigned row, unsigned col) {
    if (op.reg.domain == NpuDomain::vec) return col * access.stride;
    if (op.is_transposed()) std::swap(row, col);
    return row * access.stride + col * elem_bytes;
  });
  if (result.error) return result;
  return transfer(op, access, ctx);
}

ExecuteResult execute_memory(const GatherInstr &op, ExecContext &ctx) {
  AccessInfo access(ctx.state, op.dest, op.base);
  const bool vector = op.dest.domain == NpuDomain::vec;
  const auto index_count = bound_shape(ctx.state, {NpuDomain::vec, op.index_vec}).cols;
  if (index_count < (vector ? access.shape.cols : access.shape.rows))
    return {.error = ErrorFlag::cfg_usage_err};

  // Resolve every address before a load can overwrite the index vector.
  const auto &indices = ctx.state.v[op.index_vec].data;
  const auto result = resolve_addresses(access, ctx.memory, [&](unsigned row, unsigned col) {
    if (vector) return indices[col] * access.stride;
    return indices[row] * access.stride + col;
  });
  if (result.error) return result;
  return transfer(op, access, ctx);
}

} // namespace tile_npu
