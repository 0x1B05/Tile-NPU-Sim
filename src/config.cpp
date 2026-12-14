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
  default: unreachable("register domain has no binding");
  }
}

std::optional<ErrorFlag> set_config(State &state, ConfigRegType reg_type, RegisterIndex dest,
                                    std::uint64_t a, std::uint64_t b) {
  if (dest == 0) return std::nullopt;
  const auto max = reg_type == ConfigRegType::md ? std::numeric_limits<std::uint32_t>::max() : 31u;
  if (a > max || (reg_type == ConfigRegType::mc && b > 31)) return ErrorFlag::cfg_value_err;

  switch (reg_type) {
  case ConfigRegType::mc:
    state.mc.at(dest) = {static_cast<std::uint8_t>(a), static_cast<std::uint8_t>(b)};
    break;
  case ConfigRegType::vc: state.vc.at(dest).max_idx = static_cast<std::uint8_t>(a); break;
  case ConfigRegType::md: state.md.at(dest).stride_bytes = static_cast<std::uint32_t>(a); break;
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
            if (op.reg_type == ConfigRegType::mc)
              return set_config(state, op.reg_type, op.dest, op.immediate & 31, op.immediate >> 8);
            return set_config(state, op.reg_type, op.dest, op.immediate, 0);
          },
          [&](CfgSetxInstr op) -> std::optional<ErrorFlag> {
            return set_config(state, op.reg_type, op.dest, state.scalar.read_x(op.a),
                              state.scalar.read_x(op.b));
          },
          [&](CfgBindInstr op) -> std::optional<ErrorFlag> {
            for (unsigned i = 0; i <= op.last_offset; ++i) {
              auto &entry =
                  binding(state, {op.first.domain, static_cast<RegisterIndex>(op.first.index + i)});
              if (op.memory)
                entry.md_id = op.config_id;
              else
                entry.cfg_id = op.config_id;
            }
            return std::nullopt;
          },
      },
      instr);
}

} // namespace tile_npu
