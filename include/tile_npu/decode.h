#pragma once

#include "tile_npu/instruction.h"

#include <optional>
#include <variant>

namespace tile_npu {

using NpuConfigInstr = std::variant<CfgSetiInstr, CfgSetxInstr, CfgBindInstr>;

// clang-format off
using DecodedNpuInstr = std::variant<
    MemInstr, GatherInstr,
    FillInstr, CopyInstr, RowLaneInstr,
    EbinInstr, BcastInstr, EunInstr, FmaInstr, MaskInstr,
    ReduceInstr, ArgmaxInstr,
    MmaInstr, DrainInstr, QuantInstr>;
// clang-format on

using DecodedInstr = std::variant<ScalarInstr, SysInstr, DecodedNpuInstr, NpuConfigInstr>;

std::optional<DecodedInstr> decode(std::uint32_t word);

} // namespace tile_npu
