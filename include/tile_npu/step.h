#pragma once

#include "tile_npu/state.h"

#include <optional>
#include <string_view>

namespace tile_npu {

enum class StepStatus { retired, idle, done, fault };

struct StepResult {
  StepStatus status;
  // Present exactly when status is fault.
  std::optional<ErrorFlag> error = std::nullopt;
  std::uint64_t pc;
  std::optional<std::uint32_t> instr = std::nullopt;
  std::optional<std::uint64_t> fault_address = std::nullopt;
};

std::string_view status_name(StepStatus status);
std::string_view error_name(ErrorFlag error);
std::string_view result_name(const StepResult &result);
void record_error(HostStatus &host, const StepResult &result);

} // namespace tile_npu
