#pragma once

#include "tile_npu/instruction.h"

#include <optional>
#include <variant>

namespace tile_npu {

using NpuConfigInstr = std::variant<CfgSetiInstr, CfgSetxInstr, CfgBindInstr>;

using DecodedNpuInstr =
    std::variant<MemInstr, FillInstr, CopyInstr, RowLaneInstr, EbinInstr, BcastInstr, EunInstr,
                 FmaInstr, MaskInstr, ReduceInstr, MmaInstr, DrainInstr, QuantInstr>;

using DecodedInstr = std::variant<DecodedScalarInstr, SysInstr, DecodedNpuInstr, NpuConfigInstr>;

std::optional<DecodedInstr> decode(std::uint32_t word);

} // namespace tile_npu
