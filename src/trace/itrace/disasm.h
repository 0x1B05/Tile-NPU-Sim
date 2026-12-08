#pragma once

#include "tile_npu/decode.h"

#include <cstdint>
#include <string>

namespace tile_npu::trace {

// Human-readable assembly form of a decoded instruction. The pc is used only
// for scalar branch/jump targets. NPU operands use architectural names (xN for GPRs).
std::string disassemble(std::uint64_t pc, const std::optional<DecodedInstr> &decoded);

} // namespace tile_npu::trace
