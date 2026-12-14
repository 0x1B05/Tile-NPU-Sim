#include "tile_npu/simulator.h"

#include "config.h"
#include "execute/execute.h"
#ifdef CONFIG_MTRACE
#include "trace/mtrace/mtrace.h"
#endif
#include "tile_npu/decode.h"
#include "utils/common.h"
#include "utils/endian.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <variant>

namespace tile_npu {

void Simulator::reset() {
  halt_.reset();
  state_ = State{};
#ifdef CONFIG_MTRACE
  mtrace_recorder_.reset();
#endif
}

void Simulator::reset(std::uint64_t entry_pc) {
  reset();
  state_.scalar.pc = entry_pc;
  state_.host.status = RunStatus::running;
}

StepResult Simulator::step() {
  if (halt_) return *halt_;
  const std::uint64_t pc = state_.scalar.pc;
  if (state_.host.status == RunStatus::idle) return {.status = StepStatus::idle, .pc = pc};
#ifdef CONFIG_MTRACE
  mtrace_recorder_.begin_instruction(pc);
  const bool mtrace_active = mtrace_recorder_.should_trace(pc);
#endif
  std::array<std::byte, 4> instr_bytes{};
  if (pc % INSTR_BYTES)
    return halt({.status = StepStatus::fault, .error = ErrorFlag::inst_misalign, .pc = pc});
  if (pc > U48_MAX || !memory_.read(pc, instr_bytes)) {
    return halt({.status = StepStatus::fault, .error = ErrorFlag::inst_fault, .pc = pc});
  }
  const auto instr = load_le<std::uint32_t>(instr_bytes);

  // decode && execute
#ifdef CONFIG_MTRACE
  ExecContext ctx{state_, memory_, mtrace_active ? &mtrace_recorder_ : nullptr};
#else
  ExecContext ctx{state_, memory_};
#endif
  const auto decoded = decode(instr);
  StepResult result{.status = StepStatus::retired, .pc = pc, .instr = instr};
  ExecuteResult execution;
  if (decoded) {
    execution = std::visit(
        Overloaded{[&ctx](const ScalarInstr &decoded) { return exec_scalar_instr(decoded, ctx); },
                   [&ctx](const NpuConfigInstr &op) -> ExecuteResult {
                     return {.error = apply_config(ctx.state, op)};
                   },
                   [&result](SysInstr op) -> ExecuteResult {
                     if (op.op == SysOp::kernel_end) result.status = StepStatus::done;
                     return {};
                   },
                   [&ctx](const DecodedNpuInstr &decoded) { return exec_npu_instr(decoded, ctx); }},
        *decoded);
  } else {
    execution = {.error = ErrorFlag::illegal_inst};
  }
  if (execution.error) {
    result.status = StepStatus::fault;
    result.error = execution.error;
    result.fault_address = execution.fault_address;
  }
#ifdef CONFIG_MTRACE
  if (result.status == StepStatus::retired && mtrace_active && decoded) {
    if (const auto *npu = std::get_if<DecodedNpuInstr>(&*decoded)) {
      trace_npu_dataflow(*npu, state_, mtrace_recorder_);
    }
  }
#endif
#ifdef CONFIG_ITRACE
  if (itrace_callback_ && itrace_window_.contains(pc)) {
    itrace_callback_(result, decoded);
  }
#endif
  if (result.status == StepStatus::retired) {
    state_.scalar.pc = execution.redirect.value_or(pc + INSTR_BYTES);
  }

  return result.status == StepStatus::retired ? result : halt(result);
}

StepResult Simulator::halt(StepResult result) {
  record_error(state_.host, result);
  state_.host.status = result.status == StepStatus::done ? RunStatus::done : RunStatus::fault;
  halt_ = result;
  return result;
}

} // namespace tile_npu
