#include "tile_npu/step.h"
#include "utils/common.h"

namespace tile_npu {

std::string_view status_name(StepStatus status) {
  switch (status) {
  case StepStatus::retired: return "retired";
  case StepStatus::idle: return "idle";
  case StepStatus::done: return "done";
  case StepStatus::fault: return "fault";
  }
  unreachable("unknown status");
}

std::string_view error_name(ErrorFlag error) {
  switch (error) {
  case ErrorFlag::inst_misalign: return "inst_misalign";
  case ErrorFlag::inst_fault: return "inst_fault";
  case ErrorFlag::illegal_inst: return "illegal_inst";
  case ErrorFlag::scalar_mem_misalign: return "scalar_mem_misalign";
  case ErrorFlag::scalar_mem_fault: return "scalar_mem_fault";
  case ErrorFlag::ebreak_stop: return "ebreak_stop";
  case ErrorFlag::cfg_value_err: return "cfg_value_err";
  case ErrorFlag::cfg_usage_err: return "cfg_usage_err";
  case ErrorFlag::npu_mem_misalign: return "npu_mem_misalign";
  case ErrorFlag::npu_mem_fault: return "npu_mem_fault";
  case ErrorFlag::mxu_err: return "mxu_err";
  }
  unreachable("unknown error");
}

std::string_view result_name(const StepResult &result) {
  return result.error ? error_name(*result.error) : status_name(result.status);
}

void record_error(HostStatus &host, const StepResult &result) {
  const auto flag = result.error;
  if (!flag) return;
  const auto bits = static_cast<std::uint32_t>(*flag);
  host.err_flags |= bits;
  // Asynchronous NPU reports carry no architectural instruction PC.
  if (bits < (1u << 16) && !host.err_pc) host.err_pc = result.pc;
  if (!host.err_addr && result.fault_address &&
      (*flag == ErrorFlag::scalar_mem_misalign || *flag == ErrorFlag::scalar_mem_fault ||
       *flag == ErrorFlag::npu_mem_misalign || *flag == ErrorFlag::npu_mem_fault))
    host.err_addr = result.fault_address;
}

} // namespace tile_npu
