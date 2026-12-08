#pragma once

#include "tile_npu/decode.h"

namespace tile_npu {
std::optional<DecodedInstr> decode_npu(std::uint32_t word);
}
