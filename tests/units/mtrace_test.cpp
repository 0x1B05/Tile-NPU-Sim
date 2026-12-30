#ifdef CONFIG_MTRACE
#include "platform/bus.h"
#include "platform/serial.h"
#include "units/execute_helpers.h"
#include "units/npu.h"

#include <sstream>
#include <vector>

using namespace tile_npu;
using namespace tile_npu::test;

TEST_CASE(mtrace_gather_alias_uses_original_addresses) {
  Ram ram(CODE_BASE, 512);
  Simulator sim(ram);
  std::vector<TraceEvent> events;
  sim.set_mtrace_callback([&](auto &e) { events.push_back(e); });
  sim.reset(CODE_BASE);
  auto &s = sim.state();
  s.v[0].binding = {1, 2};
  s.vc[1] = {1};
  s.md[2] = {4};
  s.v[0].data = {1, 0};
  s.scalar.write_x(4, CODE_BASE + 128);
  write_word(ram, CODE_BASE, gather(NpuDomain::vec, 0, 4, 0));
  write_word(ram, CODE_BASE + 128, 30);
  write_word(ram, CODE_BASE + 132, 20);
  check_eq(sim.step().status, StepStatus::retired, "gather");
  check_eq(events.size(), std::size_t{2}, "two indexed transfers");
  check_eq(events[0].mem.addr, CODE_BASE + 132, "first address");
  check_eq(events[1].mem.addr, CODE_BASE + 128, "second address");
  check_eq(events[1].mem.desc_index, 2u, "bound MD id");
  check_eq(events[1].src[1].kind, TraceEndpointKind::vec, "index vector read");
  check_eq(s.v[0].data[1], 30u, "aliased destination");
}

TEST_CASE(mtrace_records_spm_and_ram_but_not_faulting_mmio) {
  Ram ram(CODE_BASE, 128);
  std::ostringstream output;
  SerialConsole serial(output);
  SystemBus bus(ram, {{&serial, SerialConsole::BASE, SerialConsole::SIZE}});
  Simulator sim(bus);
  std::vector<TraceRegion> regions;
  sim.set_mtrace_callback([&](const TraceEvent &e) { regions.push_back(e.mem.region); });
  sim.reset(CODE_BASE);
  auto &s = sim.state();
  s.scalar.write_x(1, SPM_BASE);
  s.scalar.write_x(2, CODE_BASE + 64);
  s.scalar.write_x(3, SerialConsole::BASE);
  s.lt[0].binding.cfg_id = 1;
  s.mc[1] = {0, 0};
  s.lt[0].data[0] = 'X';
  s.v[0].binding.cfg_id = 1;
  s.vc[1] = {1};
  s.v[1].data = {1, 0};
  write_word(ram, CODE_BASE, mem(NpuDomain::lt, MemOp::store, 0, 1));
  write_word(ram, CODE_BASE + 4, gather(NpuDomain::vec, 0, 1, 1));
  write_word(ram, CODE_BASE + 8, mem(NpuDomain::vec, MemOp::store, 0, 2));
  write_word(ram, CODE_BASE + 12, mem(NpuDomain::lt, MemOp::store, 0, 3));
  check_eq(sim.step().status, StepStatus::retired, "SPM store");
  check_eq(sim.step().status, StepStatus::retired, "SPM gather");
  check_eq(sim.step().status, StepStatus::retired, "RAM store");
  check(sim.step().error == ErrorFlag::npu_mem_fault, "serial store faults");
  check(output.str().empty(), "faulting store does not reach the serial device");
  check(regions ==
            std::vector{TraceRegion::spm, TraceRegion::spm, TraceRegion::spm, TraceRegion::ram},
        "one event per block or gather lane, none for the faulting store");
}

TEST_CASE(mtrace_matc_accumulate_and_drain_add) {
  Ram ram(CODE_BASE, 64);
  Simulator sim(ram);
  std::vector<TraceEvent> events;
  sim.set_mtrace_callback([&](auto &e) { events.push_back(e); });
  sim.reset(CODE_BASE);
  const std::uint32_t words[]{mma(3, 0, 1), mma(3, 0, 1, true),
                              drain(NpuDomain::acc, 2, 3, 4, 5, true),
                              argmax(NpuDomain::acc, 6, 7, 2)};
  for (unsigned i = 0; i < 4; ++i)
    write_word(ram, CODE_BASE + 4 * i, words[i]);
  sim.set_mtrace_pc_window(CODE_BASE + 4, CODE_BASE + 16);
  for (unsigned i = 0; i < 4; ++i)
    check_eq(sim.step().status, StepStatus::retired, "data flow");
  check_eq(events.size(), std::size_t{3}, "window");
  check_eq(events[0].src[0].kind, TraceEndpointKind::lt, "left matrix");
  check_eq(events[0].src[1].kind, TraceEndpointKind::rt, "right matrix");
  check_eq(events[0].src[2].kind, TraceEndpointKind::matc, "MatC accumulator");
  check_eq(events[0].macs, 32768u, "matrix MACs");
  check_eq(events[1].src_count, 4u, "drain.add reads previous destination");
  check_eq(events[2].dst_count, 2u, "argmax has two destinations");
}
#endif
