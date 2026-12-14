#include "tile_npu/simulator.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>

#include "units/execute_helpers.h"
#include "units/npu.h"

using namespace tile_npu::test;

TEST_CASE(reset_restores_config_and_invalidates_matc) {
  tile_npu::Ram ram(CODE_BASE, 64);
  tile_npu::Simulator sim(ram);
  auto &s = sim.state();
  s.mc[7] = {0, 1};
  s.vc[7] = {2};
  s.md[7] = {128};
  s.v[31].binding = {7, 7};
  s.c[3].valid = true;
  sim.reset();
  check(s.mc[7].max_row == 31 && s.mc[7].max_col == 31, "MC reset shape");
  check_eq(s.vc[7].max_idx, 31u, "VC reset shape");
  check_eq(s.md[7].stride_bytes, 0u, "MD reset stride");
  check(s.v[31].binding.cfg_id == 0 && s.v[31].binding.md_id == 0, "reset unbinds registers");
  check(!s.c[3].valid, "reset invalidates MatC");
}

TEST_CASE(memory_and_step) {
  tile_npu::Ram memory(0x1000, 8);
  const std::array<std::byte, 4> code{std::byte{0x13}, std::byte{0x00}, std::byte{0x00},
                                      std::byte{0x00}};
  const std::array<std::byte, 4> npu_code{std::byte{0x00}, std::byte{0x00}, std::byte{0x00},
                                          std::byte{0xf0}};
  check(memory.write(0x1000, code), "write instruction");
  check(memory.write(0x1004, npu_code), "write NPU-space instruction");
  check(!memory.write(0x1006, code), "reject crossing memory boundary");
  check(!memory.write(0x0fff, code), "reject address below memory base");

  tile_npu::Simulator sim(memory);
  sim.reset(0x1000);
  sim.state().scalar.write_x(1, 9);
  const auto result = sim.step();
  check_eq(result.status, tile_npu::StepStatus::retired, "fetch step status");
  check_eq(hex(result.pc), hex(0x1000), "fetch step pc");
  check_eq(hex(result.instr), hex(std::make_optional(0x00000013u)),
           "fetch a little-endian 32-bit instruction");
  check_eq(hex(sim.state().scalar.pc), hex(0x1004), "addi advances pc");
  check_eq(hex(sim.state().scalar.read_x(1)), hex(9), "addi x0, x0, 0 leaves registers unchanged");

  sim.reset(0x1004);
  const auto npu_result = sim.step();
  check_eq(npu_result.error, tile_npu::ErrorFlag::illegal_inst,
           "NPU-space reserved encoding status");
  check_eq(hex(npu_result.instr), hex(std::make_optional(0xf0000000u)),
           "NPU-space opcode is still fetched as 32 bits");

  sim.reset(0x1008);
  const auto fault = sim.step();
  check_eq(fault.error, tile_npu::ErrorFlag::inst_fault, "fetch fault status");
  check(!fault.instr, "fetch fault reports no instruction");
  check_eq(hex(sim.state().scalar.pc), hex(0x1008), "failed fetch leaves PC unchanged");
}

TEST_CASE(config_pool_aliases_and_zero_slot) {
  using namespace tile_npu;
  using enum NpuDomain;
  Ram ram(CODE_BASE, 64);
  Simulator sim(ram);
  check_eq(sim.step().status, StepStatus::idle, "idle does not fetch");
  check_eq(sim.state().host.err_flags, 0u, "idle does not report a fetch fault");
  sim.reset(CODE_BASE);
  auto &s = sim.state();
  auto step = [&](std::uint32_t word) {
    write_word(ram, s.scalar.pc, word);
    return sim.step();
  };
  s.scalar.write_x(1, UINT64_MAX);
  for (auto reg_type : {ConfigRegType::mc, ConfigRegType::vc, ConfigRegType::md})
    check_eq(step(setx(reg_type, 0, 1)).status, StepStatus::retired,
             "zero slot ignores invalid values");
  check_eq(step(bind_cfg(vec, 29, 7, 2)).status, StepStatus::retired, "bind range");
  check_eq(step(seti(ConfigRegType::vc, 7, 2)).status, StepStatus::retired, "update shared slot");
  for (unsigned i : {29u, 30u, 31u}) {
    check_eq(step(fill(vec, i, 0x3f80)).status, StepStatus::retired, "BF16 fill");
    check_eq(s.v[i].binding.cfg_id, 7u, "bind includes the last register");
    check_eq(s.v[i].data[2], 0x3f800000u, "last active lane");
  }
  // Only the three active lanes fit at the end of RAM.
  s.scalar.write_x(2, CODE_BASE + ram.size() - 3 * sizeof(std::uint32_t));
  check_eq(step(mem(vec, MemOp::store, 31, 2)).status, StepStatus::retired,
           "no inactive lane store");
  check_eq(step(setx(ConfigRegType::md, 7, 1)).error, ErrorFlag::cfg_value_err,
           "high bits rejected");
  check_eq(s.md[7].stride_bytes, 0u, "invalid write preserves MD");
  check_eq(s.host.err_pc.value(), s.scalar.pc, "synchronous error PC");
  check_eq(s.host.err_flags, 1u << 8, "CFG_VALUE_ERR");
  check_eq(s.host.status, RunStatus::fault, "fault lifecycle");
  check_eq(step(kernel_end()).error, ErrorFlag::cfg_value_err, "halt is latched until reset");
  sim.reset(CODE_BASE);
  check_eq(s.host.err_flags, 0u, "restart clears sticky flags");
  check_eq(s.host.status, RunStatus::running, "running after restart");
  check_eq(step(fence_mem()).status, StepStatus::retired, "synchronous memory fence");
  check_eq(step(fence_all()).status, StepStatus::retired, "synchronous global fence");
  s.scalar.write_x(10, 256);
  const auto done = step(kernel_end());
  check_eq(done.status, StepStatus::done, "kernel end");
  check(!done.error, "DONE has no error");
  check_eq(s.host.status, RunStatus::done, "DONE with nonzero a0");
  sim.reset();
  check_eq(s.host.status, RunStatus::idle, "host reset returns to IDLE");
  check_eq(sim.step().status, StepStatus::idle, "reset does not restart the kernel");
}

TEST_CASE(host_error_addresses_and_priority) {
  using namespace tile_npu;
  Ram ram(0, 32);
  Simulator sim(ram);
  auto &s = sim.state();
  auto fault = [&](std::uint32_t word, std::uint64_t addr) {
    write_word(ram, 0, word);
    s.scalar.write_x(5, addr);
    const auto result = sim.step();
    check_eq(result.status, StepStatus::fault, "guest fault");
    return result.error;
  };
  sim.reset(0);
  s.v[1].binding.cfg_id = 1;
  s.vc[1] = {0};
  const auto gather_word = gather(NpuDomain::vec, 2, 5, 1);
  check_eq(fault(gather_word, U48_MAX), ErrorFlag::cfg_usage_err,
           "usage before misalignment and range");
  check(s.host.err_pc == 0 && !s.host.err_addr, "zero PC is a recorded report");
  sim.reset(0);
  check_eq(fault(gather_word, U48_MAX), ErrorFlag::npu_mem_misalign, "alignment before range");
  check(s.host.err_pc == 0 && s.host.err_addr == U48_MAX, "misalignment records base");
  sim.reset(0);
  check_eq(fault(gather_word, U48_MAX + 1), ErrorFlag::npu_mem_fault,
           "aligned out-of-range access");
  check(!s.host.err_pc && s.host.err_addr == U48_MAX + 1,
        "asynchronous fault records address only");
  sim.reset(2);
  check_eq(sim.step().error, ErrorFlag::inst_misalign, "entry alignment");
  check(s.host.err_pc == 2 && !s.host.err_addr, "instruction alignment has no data address");
  HostStatus host{};
  record_error(host, {.status = StepStatus::fault,
                      .error = ErrorFlag::npu_mem_fault,
                      .pc = 20,
                      .fault_address = 0});
  record_error(host, {.status = StepStatus::fault,
                      .error = ErrorFlag::scalar_mem_fault,
                      .pc = 0,
                      .fault_address = 16});
  record_error(host, {.status = StepStatus::fault, .error = ErrorFlag::illegal_inst, .pc = 24});
  check(host.err_pc == 0 && host.err_addr == 0,
        "first reports lock independently, including address zero");
  check_eq(host.err_flags, (1u << 16) | (1u << 4) | (1u << 2), "errors are sticky");
}

TEST_CASE(scalar_physical_address_limit) {
  using namespace tile_npu;
  constexpr auto last_pc = U48_MAX - 3;
  constexpr auto high = last_pc + 4;
  Ram ram(last_pc, 12);
  Simulator sim(ram);
  write_word(ram, high, 0x13u);                        // Platform backing exists beyond u48.
  for (const auto word : {0x0000a103u, 0x0020a023u}) { // lw / sw
    write_word(ram, last_pc, word);
    sim.reset(last_pc);
    sim.state().scalar.write_x(1, high);
    check_eq(sim.step().error, ErrorFlag::scalar_mem_fault, "aligned scalar access outside u48");
    check_eq(sim.state().host.err_addr.value(), high, "preserve full effective address");
  }
  write_word(ram, last_pc, 0x13u);
  sim.reset(last_pc);
  check_eq(sim.step().status, StepStatus::retired, "last aligned instruction inside u48");
  check_eq(sim.step().error, ErrorFlag::inst_fault, "fetch cannot cross physical limit");
  check_eq(sim.state().host.err_pc.value(), high, "out-of-range fetch PC");
}
