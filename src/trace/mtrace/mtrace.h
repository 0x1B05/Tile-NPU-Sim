#pragma once
#include "config.h"
#include "trace/mtrace/events.h"
#include <span>

namespace tile_npu {
struct ExecContext;

void trace_npu_dataflow(const DecodedNpuInstr &instr, const State &state, MtraceRecorder &trace);
void trace_memory(const MemInstr &op, const ExecContext &ctx, Shape shape,
                  std::span<const std::uint64_t> addresses);
void trace_memory(const GatherInstr &op, const ExecContext &ctx, Shape shape,
                  std::span<const std::uint64_t> addresses);
} // namespace tile_npu
