#pragma once
#include "config.h"
#include "events.h"
#include <span>

namespace tile_npu {
void trace_npu_dataflow(const DecodedNpuInstr &instr, const State &state, MtraceRecorder &trace);
void trace_memory(const MemInstr &op, const State &state, Shape shape,
                  std::span<const std::uint64_t> addresses, MtraceRecorder &trace);
} // namespace tile_npu
