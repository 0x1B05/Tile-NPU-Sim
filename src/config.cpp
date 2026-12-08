#include "config.h"
#include "utils/common.h"

#include <limits>

namespace tile_npu {
namespace {

template <typename S> auto &binding(S &state, NpuRegister reg) {
  switch (reg.domain) {
  case NpuDomain::lt: return state.lt.at(reg.index).binding;
  case NpuDomain::rt: return state.rt.at(reg.index).binding;
  case NpuDomain::acc: return state.a.at(reg.index).binding;
  case NpuDomain::vec: return state.v.at(reg.index).binding;
  case NpuDomain::matc: unreachable("MatC has no binding"); break;
  }
}

std::optional<ErrorFlag> set_config(State &state, ConfigPool pool, RegisterIndex slot,
                                    std::uint64_t a, std::uint64_t b) {
  if (slot == 0) return std::nullopt;
  const auto max = pool == ConfigPool::md ? std::numeric_limits<std::uint32_t>::max() : 31u;
  if (a > max || (pool == ConfigPool::mc && b > 31)) return ErrorFlag::cfg_value_err;

  switch (pool) {
  case ConfigPool::mc:
    state.mc.at(slot) = {static_cast<std::uint8_t>(a), static_cast<std::uint8_t>(b)};
    break;
  case ConfigPool::vc: state.vc.at(slot).max_idx = static_cast<std::uint8_t>(a); break;
  case ConfigPool::md: state.md.at(slot).stride_bytes = static_cast<std::uint32_t>(a); break;
  }
  return std::nullopt;
}

} // namespace

const RegisterBinding &register_binding(const State &state, NpuRegister reg) {
  return binding(state, reg);
}

Shape bound_shape(const State &state, NpuRegister reg) {
  const auto cfg_id = binding(state, reg).cfg_id;
  if (reg.domain == NpuDomain::vec)
    return {1, static_cast<std::uint8_t>(state.vc.at(cfg_id).max_idx + 1)};

  const auto [row, col] = state.mc.at(cfg_id);
  return {static_cast<std::uint8_t>(row + 1), static_cast<std::uint8_t>(col + 1)};
}

std::uint32_t bound_stride(const State &state, NpuRegister reg) {
  const auto md_id = binding(state, reg).md_id;
  return md_id == 0 ? default_stride(reg.domain) : state.md.at(md_id).stride_bytes;
}

std::optional<ErrorFlag> apply_config(State &state, const NpuConfigInstr &instr) {
  return std::visit(
      Overloaded{
          [&](CfgSetiInstr op) -> std::optional<ErrorFlag> {
            if (op.pool > ConfigPool::md || op.slot >= NUM_CONFIG_REGS ||
                (op.pool == ConfigPool::mc && (op.immediate & 0xe0e0)) ||
                (op.pool == ConfigPool::vc && op.immediate > 31))
              return ErrorFlag::illegal_inst;
            if (op.pool == ConfigPool::mc)
              return set_config(state, op.pool, op.slot, op.immediate & 31, op.immediate >> 8);
            return set_config(state, op.pool, op.slot, op.immediate, 0);
          },
          [&](CfgSetxInstr op) -> std::optional<ErrorFlag> {
            if (op.pool > ConfigPool::md || op.slot >= NUM_CONFIG_REGS || op.a >= NUM_SCALAR_REGS ||
                op.b >= NUM_SCALAR_REGS || (op.pool != ConfigPool::mc && op.b))
              return ErrorFlag::illegal_inst;
            return set_config(state, op.pool, op.slot, state.scalar.read_x(op.a),
                              state.scalar.read_x(op.b));
          },
          [&](CfgBindInstr op) -> std::optional<ErrorFlag> {
            if (op.first.domain > NpuDomain::vec || op.slot >= NUM_CONFIG_REGS ||
                static_cast<unsigned>(op.first.index + op.additional) >=
                    register_count(op.first.domain))
              return ErrorFlag::illegal_inst;
            for (unsigned i = 0; i <= op.additional; ++i) {
              auto &entry =
                  binding(state, {op.first.domain, static_cast<RegisterIndex>(op.first.index + i)});
              if (op.memory)
                entry.md_id = op.slot;
              else
                entry.cfg_id = op.slot;
            }
            return std::nullopt;
          },
      },
      instr);
}

} // namespace tile_npu
