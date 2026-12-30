#include "framework.h"
#include "guest/guest_image.h"
#include "platform/bus.h"
#include "platform/ram.h"
#include "simulator.h"
#include "utils/endian.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iterator>
#include <source_location>
#include <string>
#include <string_view>
#include <vector>

using namespace tile_npu::test;

namespace {
constexpr std::uint64_t IMAGE_BASE = 0x80000000;

void load_image(tile_npu::Ram &memory, std::string_view name) {
  const auto &directory = guest_image_dir();
  check(!directory.empty(), "guest image directory not set (pass --guest-dir)");
  const std::string path = directory + "/" + std::string(name) + ".bin";
  std::ifstream in(path, std::ios::binary);
  check(in.good(), "open guest image " + path);
  const std::vector<char> bytes{std::istreambuf_iterator<char>(in),
                                std::istreambuf_iterator<char>()};
  const auto *data = reinterpret_cast<const std::byte *>(bytes.data());
  check(!bytes.empty() && memory.write(IMAGE_BASE, {data, bytes.size()}),
        "load guest image " + path);
}

// Steps until the guest stops on its own (any non-retired status), so a
// guest fault surfaces immediately. A hung guest fails with the budget,
// the current PC and the instruction word at PC.
tile_npu::StepResult run_until_stop(tile_npu::Simulator &sim, tile_npu::Ram &memory,
                                    int max_steps = 512) {
  tile_npu::StepResult result{};
  for (int steps = 0; steps < max_steps; ++steps) {
    result = sim.step();
    if (result.status != tile_npu::StepStatus::retired) {
      return result;
    }
  }
  const auto pc = sim.state().scalar.pc;
  std::uint32_t word = 0;
  std::array<std::byte, 4> bytes{};
  if (memory.read(pc, bytes)) {
    word = tile_npu::load_le<std::uint32_t>(bytes);
  }
  tile_npu::test::fail("guest image did not stop within " + std::to_string(max_steps) +
                           " steps (pc=" + to_hex(pc) + ", instr=" + to_hex(word) + ")",
                       std::source_location::current());
}

tile_npu::State run_guest(std::string_view name) {
  tile_npu::Ram memory{IMAGE_BASE, 4096};
  tile_npu::SystemBus bus{memory};
  tile_npu::Simulator sim(bus);
  load_image(memory, name);
  sim.reset(IMAGE_BASE);
  const auto result = run_until_stop(sim, memory);
  check(result.status == tile_npu::StepStatus::done,
        std::string(name) + " stopped at " + to_hex(result.pc) + " with " +
            std::string(tile_npu::result_name(result)));
  check_eq(sim.state().host.status, tile_npu::RunStatus::done, "guest reached DONE");
  return sim.state();
}
} // namespace

TEST_CASE(npu_guest_cfg) {
  const auto s = run_guest("cfg");
  check_eq(s.mc[7].max_col, 2u, "s.mc[7].max_col");
  check_eq(s.md[7].stride_bytes, 65536u, "s.md[7].stride_bytes");
  check_eq(s.lt[30].binding.cfg_id, 7u, "s.lt[30].binding.cfg_id");
  check_eq(s.lt[31].binding.cfg_id, 7u, "s.lt[31].binding.cfg_id");
  check_eq(s.rt[31].binding.md_id, 7u, "s.rt[31].binding.md_id");
  check_eq(s.a[15].binding.cfg_id, 7u, "s.a[15].binding.cfg_id");
  check_eq(s.v[31].binding.cfg_id, 7u, "s.v[31].binding.cfg_id");
  check_eq(s.mc[0].max_row, 31u, "s.mc[0].max_row");
}

TEST_CASE(npu_guest_init) {
  const auto s = run_guest("init");
  check_eq(s.v[31].data[2], 0x7f810000u, "s.v[31].data[2]");
  check_eq(s.a[0].data[1023], UINT32_MAX, "s.a[0].data[1023]");
}

TEST_CASE(npu_guest_rowlane) {
  const auto s = run_guest("rowlane");
  check_eq(s.a[1].data[3 * 32], 0x12345678u, "s.a[1].data[3*32]");
  check_eq(s.v[2].data[31], 0x12345678u, "s.v[2].data[31]");
}

TEST_CASE(npu_guest_ebcast) {
  const auto s = run_guest("ebcast");
  check_eq(s.a[1].data[99], 0x40a00000u, "s.a[1].data[99]");
  check_eq(s.a[2].data[99], 0x41700000u, "s.a[2].data[99]");
}

TEST_CASE(npu_guest_emask) {
  const auto s = run_guest("emask");
  check_eq(s.a[1].data[0], 0xff800000u, "s.a[1].data[0]");
  check_eq(s.a[1].data[32], 0x40000000u, "s.a[1].data[32]");
  check_eq(s.v[0].data[0], 0x3f800000u, "s.v[0].data[0]");
  check_eq(s.v[0].data[1], 0x7f800000u, "s.v[0].data[1]");
}

TEST_CASE(npu_guest_efma) {
  const auto s = run_guest("efma");
  check_eq(s.v[2].data[31], 0x41000000u, "s.v[2].data[31]");
}

TEST_CASE(npu_guest_eun) {
  const auto s = run_guest("eun");
  check_eq(s.v[1].data[0], 0x3f000000u, "s.v[1].data[0]");
  check_eq(s.v[2].data[0], 0x3e800000u, "s.v[2].data[0]");
  check_eq(s.v[3].data[0], 0x41800000u, "s.v[3].data[0]");
}

TEST_CASE(npu_guest_reduce) {
  const auto s = run_guest("reduce");
  check_eq(s.v[1].data[31], 31u, "s.v[1].data[31]");
  check_eq(s.v[2].data[31], 0x40000000u, "s.v[2].data[31]");
  check_eq(s.v[3].data[31], 0xc2000000u, "s.v[3].data[31]");
  check_eq(s.v[4].data[31], 0xbf800000u, "s.v[4].data[31]");
  check_eq(s.v[5].data[31], 0x42000000u, "s.v[5].data[31]");
  check_eq(s.v[6].data[31], 0x3f800000u, "s.v[6].data[31]");
}

TEST_CASE(npu_guest_mem) {
  const auto s = run_guest("mem");
  check_eq(s.rt[31].data[1], 5u, "s.rt[31].data[1]");
  check_eq(s.lt[31].data[0], 5u, "s.lt[31].data[0]");
  check_eq(s.scalar.read_x(11), 0x08070605u, "s.scalar.read_x(11)");
  check_eq(s.scalar.read_x(12), 1u, "s.scalar.read_x(12)");
}

TEST_CASE(npu_guest_mma) {
  const auto s = run_guest("mma");
  check_eq(s.c[3].data[0], 16u, "s.c[3].data[0]");
  check_eq(s.v[2].data[0], 0x41800000u, "s.v[2].data[0]");
  check_eq(s.a[0].data[0], 0x42000000u, "s.a[0].data[0]");
}

TEST_CASE(npu_guest_qnt) {
  const auto s = run_guest("qnt");
  check_eq(s.lt[4].data[0], 254u, "s.lt[4].data[0]");
  check_eq(s.a[3].data[1023], 0xc0800000u, "s.a[3].data[1023]");
}

TEST_CASE(npu_guest_sys) {
  const auto s = run_guest("sys");
  check_eq(s.scalar.read_x(10), 256u, "s.scalar.read_x(10)");
  check_eq(s.host.err_flags, 0u, "s.host.err_flags");
}

TEST_CASE(npu_guest_spm) {
  const auto s = run_guest("spm");
  check_eq(s.scalar.read_x(10), 1u, "first ticket");
  check_eq(s.scalar.read_x(11), 3u, "mark.spm x0 consumes a ticket");
  check_eq(hex(s.scalar.read_x(12)), hex(0x89abcdefu), "SPM gather lane 0");
  check_eq(hex(s.scalar.read_x(13)), hex(0x11223344u), "SPM gather lane 1");
  check_eq(hex(s.scalar.read_x(14)), hex(0x1122334489abcdefull), "main-memory round trip");
}
