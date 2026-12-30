#include "platform/bus.h"
#include "platform/serial.h"
#include "units/execute_helpers.h"
#include "units/npu.h"

#include <array>
#include <sstream>

using namespace tile_npu;
using namespace tile_npu::test;

TEST_CASE(spm_ticket_order_and_restart) {
  Ram ram(CODE_BASE, 64);
  SystemBus bus(ram);
  Simulator sim(bus);
  const std::array program{wait_spm(0),  mark_spm(31), mark_spm(0), mark_spm(1),
                           wait_spm(31), wait_spm(31), wait_spm(1), wait_spm(2)};
  for (unsigned i = 0; i < program.size(); ++i)
    write_word(ram, CODE_BASE + i * INSTR_BYTES, program[i]);

  for (std::uint64_t future : {4ull, 0x8000000000000001ull}) {
    sim.reset(CODE_BASE);
    auto &s = sim.state();
    check_eq(s.next_ticket, 1u, "start resets allocation");
    check_eq(s.completed_ticket, 0u, "start resets completion");
    s.scalar.write_x(2, future);
    for (unsigned i = 0; i < program.size() - 1; ++i)
      check_eq(sim.step().status, StepStatus::retired, "allocated and repeated waits retire");
    check_eq(s.scalar.read_x(31), 1u, "first mark");
    check_eq(s.scalar.read_x(0), 0u, "x0 stays zero");
    check_eq(s.scalar.read_x(1), 3u, "mark to x0 consumes a ticket");
    check_eq(s.completed_ticket, 3u, "empty marks complete in program order");
    check_eq(sim.step().error, ErrorFlag::cfg_usage_err, "unsigned future ticket");
    check_eq(hex(s.host.err_pc), hex(CODE_BASE + 7 * INSTR_BYTES), "wait PC");
    check(!s.host.err_addr, "no memory address for a bad ticket");
    check_eq(s.next_ticket, 4u, "wait never allocates");
  }
}

TEST_CASE(spm_and_mmio_are_not_executable) {
  Ram ram(CODE_BASE, 64);
  std::ostringstream out;
  SerialConsole serial(out);
  SystemBus bus(ram, {{&serial, SerialConsole::BASE, SerialConsole::SIZE}});
  Simulator sim(bus);
  for (auto pc : {SPM_BASE, SerialConsole::BASE}) {
    sim.reset(pc);
    check_eq(sim.step().error, ErrorFlag::inst_fault, "non-executable region");
    check_eq(hex(sim.state().host.err_pc), hex(pc), "faulting PC");
    sim.reset(pc + 2);
    check_eq(sim.step().error, ErrorFlag::inst_misalign, "alignment wins");
  }
  for (auto op : {MemOp::load, MemOp::store}) {
    load_one(sim, ram, mem(NpuDomain::lt, op, 0, 1));
    auto &s = sim.state();
    s.scalar.write_x(1, SerialConsole::BASE);
    s.lt[0].binding.cfg_id = 1;
    s.mc[1] = {0, 0};
    s.lt[0].data[0] = 'X';
    check_eq(sim.step().error, ErrorFlag::npu_mem_fault, "MMIO is scalar-only");
    check_eq(s.lt[0].data[0], 'X', "no load side effect");
    check(out.str().empty(), "no serial side effect");
  }
}

TEST_CASE(spm_mixed_transfers_fail_before_first_write) {
  constexpr std::uint64_t base = 0x80000000;
  Ram ram(base, 256);
  SystemBus bus(ram);
  Simulator sim(bus);
  const std::array seed{std::byte{0xaa}};
  check(bus.write(SPM_BASE, seed), "seed SPM");
  for (auto op : {MemOp::load, MemOp::store, MemOp::load_transposed, MemOp::store_transposed}) {
    write_word(ram, base, mem(NpuDomain::lt, op, 0, 1));
    sim.reset(base);
    auto &s = sim.state();
    s.scalar.write_x(1, SPM_BASE);
    s.lt[0].binding = {1, 1};
    s.mc[1] = {1, 1};
    s.md[1].stride_bytes = base - SPM_BASE;
    s.lt[0].data.fill(0xbb);
    check_eq(sim.step().error, ErrorFlag::npu_mem_fault, "cannot span SPM and RAM");
    check_eq(hex(s.host.err_addr), hex(base), "first element in another region");
    check(!s.host.err_pc, "asynchronous memory fault");
    check_eq(s.lt[0].data[0], 0xbbu, "no partial RF update");
    std::array<std::byte, 1> first{};
    check(bus.read(SPM_BASE, first) && first == seed, "no partial SPM update");
  }
}

TEST_CASE(spm_gather_uses_effective_addresses) {
  constexpr std::uint64_t base = 0x80000000;
  Ram ram(base, 256);
  SystemBus bus(ram);
  Simulator sim(bus);
  const auto inst = gather(NpuDomain::vec, 0, 1, 1);
  write_word(ram, base, inst);
  write_word(ram, base + 4, inst);
  write_word(ram, base + 8, 123);
  sim.reset(base);
  auto &s = sim.state();
  s.scalar.write_x(1, SPM_BASE);
  s.v[0].binding.cfg_id = 1;
  s.vc[1] = {1};
  s.v[1].data[0] = s.v[1].data[1] = (base + 8 - SPM_BASE) / 4;
  check_eq(sim.step().status, StepStatus::retired, "both effective addresses are RAM");
  check_eq(s.v[0].data[0], 123u, "RAM contents");
  s.v[1].data[1] = 0;
  s.v[0].data[0] = 456;
  check_eq(sim.step().error, ErrorFlag::npu_mem_fault, "mixed gather");
  check_eq(hex(s.host.err_addr), hex(SPM_BASE), "first conflicting lane");
  check_eq(s.v[0].data[0], 456u, "no partial gather");
}
