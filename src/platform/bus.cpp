#include "platform/bus.h"

namespace tile_npu {

SystemBus::SystemBus(AddressSpace &main, std::initializer_list<Device> devices)
    : main_(main), devices_{{&spm_, SPM_BASE, SPM_SIZE}} {
  devices_.insert(devices_.end(), devices);
}

MemoryRegion SystemBus::region(std::uint64_t address, std::size_t size) const {
  const auto *space = route(address, size);
  if (!space) return MemoryRegion::unknown;
  if (space == &spm_) return MemoryRegion::spm;
  return space->region(address, size);
}

bool SystemBus::contains(std::uint64_t address, std::size_t size) const {
  const auto *space = route(address, size);
  return space && space->contains(address, size);
}

bool SystemBus::read(std::uint64_t address, std::span<std::byte> bytes) const {
  const auto *device = route(address, bytes.size());
  return device && device->read(address, bytes);
}

bool SystemBus::write(std::uint64_t address, std::span<const std::byte> bytes) {
  auto *device = route(address, bytes.size());
  return device && device->write(address, bytes);
}

AddressSpace *SystemBus::route(std::uint64_t address, std::size_t size) const {
  // Never let a request spanning a device boundary fall through to RAM.
  for (const auto &device : devices_) {
    if (address < device.base) {
      if (size > device.base - address) return nullptr;
    } else if (address - device.base < device.size) {
      return size <= device.size - (address - device.base) ? device.space : nullptr;
    }
  }
  return &main_;
}

} // namespace tile_npu
