#include "difftest/difftest_abi.h"

#include "common/state.h"
#include "framework.h"
#include "platform/serial.h"
#include "units/npu.h"

#include <cstdint>

using namespace tile_npu;
using namespace tile_npu::test;

TEST_CASE(difftest_ref_shared_spm) {
  constexpr std::uint64_t base = 0x80000000;
  constexpr auto last = SPM_BASE + SPM_SIZE - 4;
  check(difftest_npu_init(base, 256, base), "initialize reference");
  std::uint32_t program[] = {
      0x400040b7, // lui x1, 0x40004
      0xffc0a103, // lw x2, -4(x1)
      mark_spm(3), wait_spm(3), kernel_end(),
  };
  std::uint32_t word = 0x12345678;
  check(difftest_npu_memcpy(base, program, sizeof(program), true), "load program");
  check(difftest_npu_memcpy(last, &word, sizeof(word), true), "seed shared memory");
  check(!difftest_npu_memcpy(last + 1, &word, sizeof(word), true), "reject crossing SPM end");
  check(!difftest_npu_memcpy(SerialConsole::BASE, &word, 1, true), "exclude MMIO");
  check_eq(difftest_npu_step(5).status, DIFFTEST_DONE, "wait for ticket");
  std::uint64_t gpr[32], pc;
  DifftestHostStatus host;
  difftest_npu_get_scalar(gpr, &pc, &host);
  check_eq(hex(gpr[2]), hex(word), "scalar and host share SPM");
  check_eq(gpr[3], 1u, "ticket returned through the existing GPR ABI");
  word = 0;
  check(difftest_npu_memcpy(last, &word, sizeof(word), false), "read SPM");
  check_eq(hex(word), hex(0x12345678u), "last SPM word");
}

TEST_CASE(difftest_ref_steps_snapshots_and_drains_serial) {
  constexpr std::uint64_t base = 0x4000;
  check_eq(difftest_npu_abi_version(), 1u, "ABI version");
  check(difftest_npu_init(base, 256, base + 4), "initialize small reference");
  std::uint32_t program[] = {
      0x100000b7, // lui x1, 0x10000
      0x04100113, // addi x2, x0, 'A'
      0x00208023, // sb x2, 0(x1)
      0x00208023, // sb x2, 0(x1)
      fill(NpuDomain::vec, 31, 0x3f80),
      mma(3, 0, 0),
      kernel_end(),
  };
  check(difftest_npu_memcpy(base + 4, program, sizeof(program), true), "load reference program");
  check(!difftest_npu_memcpy(base + 255, program, 2, false), "reject crossing RAM boundary");
  check(!difftest_npu_memcpy(base - 1, program, 4, true), "reject write below RAM");
  check_eq(hex(difftest_npu_step(0).pc), hex(base + 4), "zero budget preserves the entry PC");
  const auto first = difftest_npu_step(4);
  check_eq(first.status, DIFFTEST_RETIRED, "step budget exhausted");
  check_eq(first.retired, 4u, "scalar retirement count");
  check_eq(difftest_npu_take_serial(nullptr, 0), 2u, "query pending serial bytes");
  char byte = 0;
  check_eq(difftest_npu_take_serial(&byte, 1), 1u, "partial drain");
  check_eq(byte, 'A', "serial data");
  check_eq(difftest_npu_take_serial(nullptr, 0), 1u, "one byte remains");

  const auto stop = difftest_npu_step(10);
  check_eq(stop.status, DIFFTEST_DONE, "kernel ends");
  check_eq(stop.retired, 2u, "kernel.end excluded");
  check_eq(hex(stop.instr), hex(kernel_end()), "stop instruction");
  DifftestNpuState state;
  difftest_npu_get_npu_state(&state);
  check_eq(hex(state.vec[31][31]), hex(0x3f800000u), "last vector lane");
  check(state.matc[3].valid && state.matc[3].max_col == 31, "MatC bounds and validity");

  check(difftest_npu_init(base, 256, base), "restart");
  check_eq(difftest_npu_take_serial(nullptr, 0), 0u, "restart clears serial");
  std::uint32_t load = 0x00002083; // lw x1, 0(x0)
  check(difftest_npu_memcpy(base, &load, sizeof(load), true), "load faulting instruction");
  const auto fault = difftest_npu_step(1);
  check_eq(fault.status, DIFFTEST_FAULT, "fault returned to caller");
  check_eq(fault.retired, 0u, "fault does not retire");
  check_eq(fault.error_flag, static_cast<std::uint32_t>(ErrorFlag::scalar_mem_fault), "fault bit");
  check(fault.has_fault_addr && fault.fault_addr == 0, "zero is a valid fault address");
  std::uint64_t gpr[32], pc;
  DifftestHostStatus host;
  difftest_npu_get_scalar(gpr, &pc, &host);
  check_eq(hex(pc), hex(base), "fault PC");
  check_eq(host.err_flags, static_cast<std::uint32_t>(ErrorFlag::scalar_mem_fault), "sticky flag");
  check(host.has_err_pc && host.err_pc == base && host.has_err_addr && host.err_addr == 0,
        "first error report");
}
