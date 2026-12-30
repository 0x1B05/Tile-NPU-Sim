#ifdef CONFIG_ITRACE

#include "simulator.h"
#include "trace/itrace/disasm.h"
#include "units/execute_helpers.h"
#include "units/npu.h"

#include <cstdint>
#include <vector>

using namespace tile_npu::test;

TEST_CASE(itrace_pc_window_filters_callback) {
  tile_npu::Ram memory(CODE_BASE, 16);
  for (std::uint64_t offset = 0; offset < 12; offset += 4) {
    write_word(memory, CODE_BASE + offset, 0x00000013u); // nop
  }

  tile_npu::Simulator sim(memory);
  std::vector<std::uint64_t> pcs;
  sim.set_itrace_callback(
      [&pcs](const tile_npu::StepResult &result, const std::optional<tile_npu::DecodedInstr> &) {
        pcs.push_back(result.pc);
      });
  sim.reset(CODE_BASE);
  sim.set_itrace_pc_window(CODE_BASE + 4, CODE_BASE + 8);

  for (int i = 0; i < 3; ++i) {
    check_eq(sim.step().status, tile_npu::StepStatus::retired, "nop retires");
  }

  check_eq(pcs.size(), std::size_t{1}, "only the in-window instruction is traced");
  check_eq(hex(pcs[0]), hex(CODE_BASE + 4), "traced PC is inside the window");
}

TEST_CASE(itrace_reports_the_fault_of_the_fetched_instruction) {
  using namespace tile_npu;
  Ram memory(CODE_BASE, 4);
  write_word(memory, CODE_BASE, 0x00000073u);
  Simulator sim(memory);
  unsigned callbacks = 0;
  sim.set_itrace_callback(
      [&](const StepResult &result, const std::optional<DecodedInstr> &decoded) {
        ++callbacks;
        check(!decoded, "unsupported system word has no decoded instruction");
        check_eq(result.instr, 0x00000073u, "trace retains the fetched encoding");
        check_eq(result.status, StepStatus::fault, "trace reports fault");
        check(result_name(result) == "illegal_inst", "trace names the architectural error");
      });
  sim.reset(CODE_BASE);
  sim.step();
  sim.step();
  check_eq(callbacks, 1u, "a latched fault does not emit a second trace");
}

TEST_CASE(itrace_isa_v1_assembly) {
  using namespace tile_npu;
  using enum NpuDomain;
  const std::pair<std::uint32_t, const char *> cases[]{
      {mem(rt, MemOp::load_transposed, 31, 7, 32), "rtload.t rt31, 1024(x7)"},
      {gather(vec, 1, 31, 1), "vload.gather v1, (x31), v1"},
      {fill(acc, 1, 0x7fc1), "afill a1, 0x7fc1"},
      {fillx(vec, 31, 7), "vfillx v31, x7"},
      {copy(vec, 0, 2), "vcopy v0, v2"},
      {row_lane(RowLaneOp::insert_row, 2, 7, 8, true), "ainsert.row a2[x8], v7"},
      {row_lane(RowLaneOp::extract_row, 4, 1, 31), "aextract.row v4, a1[31]"},
      {row_lane(RowLaneOp::insert_lane, 0, 31, 5), "vinsert v0[5], x31"},
      {row_lane(RowLaneOp::broadcast_lane, 1, 1, 6), "vbroadcast v1, v1[6]"},
      {ebin_x(acc, BinaryOp::min, 1, 2, 31), "aminx a1, a2, x31"},
      {bcast(BinaryOp::mul, BroadcastAxis::column, 1, 2, 31), "amulv.bycol a1, a2, v31"},
      {eun(vec, UnaryOp::rsqrt, 1, 2), "vrsqrt.approx v1, v2"},
      {fmadd(acc, 1, 2, 3, 4), "afmadd a1, a2, a3, a4"},
      {mask(acc, MaskOp::tril, 1, 2, 3, MaskFill::neg_inf), "amask.tril a1, a2, x3, -inf"},
      {argmax(vec, 1, 3, 2), "vreduce.argmax v1, v3, v2"},
      {vmma(3, 0, 1, 31, true), "vmma.nt.acc c3, lt0[31], rt1"},
      {drain(vec, 1, 3, 2, 5, true), "vdrain.add v1, c3, v2, v5"},
      {ltdequant(1, 2, 3), "ltdequant.rows.f32 a1, lt2, v3"},
      {seti(ConfigRegType::mc, 7, 0x0405), "mc.seti mc7, 5, 4"},
      {setx(ConfigRegType::mc, 7, 5, 4), "mc.setx mc7, x5, x4"},
      {bind_mem(rt, 1, 2, 3), "bind.mem rt1, md2, 3"},
      {fence_mem(), "fence.mem"},
      {fence_all(), "fence.all"},
      {kernel_end(), "kernel.end"},
      {0x70c0002a, "mark.spm x10"},
      {0x71000502, "wait.spm x10"},
      {0x0005200f, "cbo.inval 0(a0)"},
      {0x0015200f, "cbo.clean 0(a0)"},
      {0x0025200f, "cbo.flush 0(a0)"},
      {0xffffffff, "illegal"},
  };
  for (auto [word, expected] : cases)
    check(trace::disassemble(0, decode(word)) == expected, expected);
}
#endif
