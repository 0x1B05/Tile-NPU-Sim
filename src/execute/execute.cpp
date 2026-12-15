#include "execute/execute.h"

#include "execute/arithmetic/fp.h"
#include "utils/common.h"

namespace tile_npu {

namespace {

constexpr bool is_rv64m(ScalarOp op) { return op >= ScalarOp::mul && op <= ScalarOp::remuw; }

} // namespace

ExecuteResult exec_scalar_instr(const ScalarInstr &instr, ExecContext &ctx) {
  if (is_rv64m(instr.op)) {
    return execute_rv64m(instr, ctx.state.scalar);
  }
  return execute_rv64i(instr, ctx);
}

ExecuteResult exec_npu_instr(const DecodedNpuInstr &instr, ExecContext &ctx) {
  if (const auto *op = std::get_if<MemInstr>(&instr)) return execute_memory(*op, ctx);
  if (const auto *op = std::get_if<GatherInstr>(&instr)) return execute_memory(*op, ctx);
  if (!valid_operands(instr, ctx.state)) return {.error = ErrorFlag::cfg_usage_err};

  const FpEnvGuard environment;
  std::visit(Overloaded{[](const MemInstr &) { unreachable("memory uses the address space"); },
                        [](const GatherInstr &) { unreachable("memory uses the address space"); },
                        [&](const auto &op) { execute(op, ctx.state); }},
             instr);
  return {};
}
} // namespace tile_npu
