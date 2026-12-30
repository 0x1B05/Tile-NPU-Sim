#pragma once

#include "common/constants.h"
#include "platform/address_space.h"
#include "platform/ram.h"

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <span>
#include <vector>

namespace tile_npu {

// Each hart has one fixed SPM. Device windows must not overlap it or each other.
class SystemBus final : public AddressSpace {
public:
  struct Device {
    AddressSpace *space;
    std::uint64_t base;
    std::size_t size;
  };

  explicit SystemBus(AddressSpace &main, std::initializer_list<Device> devices = {});
  SystemBus(const SystemBus &) = delete;
  SystemBus &operator=(const SystemBus &) = delete;

  MemoryRegion region(std::uint64_t address, std::size_t size) const override;

  bool contains(std::uint64_t address, std::size_t size) const override;
  bool read(std::uint64_t address, std::span<std::byte> bytes) const override;
  bool write(std::uint64_t address, std::span<const std::byte> bytes) override;

private:
  AddressSpace *route(std::uint64_t address, std::size_t size) const;

  AddressSpace &main_;
  Ram spm_{SPM_BASE, SPM_SIZE};
  std::vector<Device> devices_;
};

} // namespace tile_npu
