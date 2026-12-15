#pragma once

#include "platform/address_space.h"
#include "simulator.h"

#include <string>

namespace tile_npu::monitor {

void sdb_loop(Simulator &sim, AddressSpace &memory);

} // namespace tile_npu::monitor
