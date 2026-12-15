#include "decode/decode.h"

#include "decode/decode_npu.h"
#include "decode/decode_rv64im.h"
#include "decode/encoding.h"

#include <cstdint>

namespace tile_npu {

std::optional<DecodedInstr> decode(std::uint32_t word) {
  if (encoding::field<1, 0>(word) == encoding::QUADRANT_RV64IM) {
    return decode_rv64im(word);
  }
  return decode_npu(word);
}

} // namespace tile_npu
