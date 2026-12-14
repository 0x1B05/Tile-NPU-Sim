#pragma once

#include "tile_npu/decode.h"
#include "tile_npu/platform/address_space.h"
#include "tile_npu/state.h"

#include <cstdint>
#include <optional>

namespace tile_npu {

#ifdef CONFIG_MTRACE
class MtraceRecorder;
#endif

struct ExecuteResult {
  std::optional<ErrorFlag> error = std::nullopt;
  // Set only by a taken jump/branch; any other retired instruction advances
  // by one instruction word, which the step loop owns.
  std::optional<std::uint64_t> redirect = std::nullopt;
  std::optional<std::uint64_t> fault_address = std::nullopt;
};

struct ExecContext {
  State &state;
  AddressSpace &memory;
#ifdef CONFIG_MTRACE
  MtraceRecorder *trace = nullptr;
#endif
};

inline ExecuteResult access_fault(ErrorFlag error, std::uint64_t address) {
  return {.error = error, .fault_address = address};
}

// Scalar execution
ExecuteResult execute_rv64i(const ScalarInstr &instr, ExecContext &ctx);
ExecuteResult execute_rv64m(const ScalarInstr &instr, ScalarState &scalar);

void execute(const FillInstr &op, State &state);
void execute(const CopyInstr &op, State &state);
void execute(const RowLaneInstr &op, State &state);
void execute(const EbinInstr &op, State &state);
void execute(const BcastInstr &op, State &state);
void execute(const EunInstr &op, State &state);
void execute(const FmaInstr &op, State &state);
void execute(const MaskInstr &op, State &state);
void execute(const ReduceInstr &op, State &state);
void execute(const ArgmaxInstr &op, State &state);
void execute(const MmaInstr &op, State &state);
void execute(const DrainInstr &op, State &state);
void execute(const QuantInstr &op, State &state);

ExecuteResult exec_scalar_instr(const ScalarInstr &instr, ExecContext &ctx);
ExecuteResult exec_npu_instr(const DecodedNpuInstr &instr, ExecContext &ctx);
bool valid_operands(const DecodedNpuInstr &instr, const State &state);
ExecuteResult execute_memory(const MemInstr &op, ExecContext &ctx);
ExecuteResult execute_memory(const GatherInstr &op, ExecContext &ctx);
} // namespace tile_npu
