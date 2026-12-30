#include "decode/decode.h"
#include "framework.h"
#include "units/npu.h"

using namespace tile_npu;
using namespace tile_npu::test;

TEST_CASE(isa_v1_decode_rejects_reserved_bits_and_operands) {
  using enum NpuDomain;
  constexpr std::uint32_t invalid[] = {
      npu_r(0, 0, 0, 0),
      npu_r(0, 0, 4, 5),
      npu_r(0, 0, 4, 0, 16),
      npu_r(0, 0, 4, 0, 0, 0, 31),
      npu_r(0, 0, 7, 0, 0, 0, 1, 1),
      npu_r(0, 1, 2, 0),
      npu_r(0, 1, 0, 3),
      npu_r(0, 1, 0, 2, 0, 16),
      npu_r(0, 2, 5, 1),
      npu_r(0, 2, 4, 1, 0, 0, 1),
      npu_r(0, 2, 6, 5),
      npu_r(0, 3, 4, 0, 0, 0, 0, 16),
      npu_r(0, 3, 6, 1),
      npu_r(0, 4, 6, 1),
      npu_r(0, 4, 4, 0, 0, 0, 0, 5),
      npu_r(0, 5, 6, 4),
      npu_r(0, 5, 4, 3, 31, 0, 31),
      npu_r(0, 5, 4, 0, 0, 0, 1),
      mem(rt, MemOp::store, 0, 0),
      mem(rt, MemOp::store_transposed, 0, 0),
      mem(acc, MemOp::load_transposed, 0, 0),
      mem(acc, MemOp::load, 16, 0),
      gather(lt, 0, 0, 32),
      gather(rt, 0, 0, 0),
      fill(lt, 0, 0),
      fill(acc, 16, 0),
      fill(vec, 0, 0) | (1u << 23),
      fillx(vec, 0, 0) | (1u << 12),
      copy(acc, 0, 16),
      row_lane(RowLaneOp::insert_row, 16, 0, 0),
      row_lane(RowLaneOp::extract_row, 0, 16, 0),
      row_lane(RowLaneOp::insert_lane, 0, 0, 0) | (1u << 17),
      npu_r(1, 3, 1, 4),
      mma(4, 0, 0),
      mma(0, 0, 0) | (1u << 17),
      vmma(0, 0, 0, 31) | (1u << 25),
      drain(acc, 16, 0, 0, 0),
      drain(vec, 0, 4, 0, 0),
      npu_r(2, 2, 0, 1, 16),
      seti(ConfigRegType::mc, 0, 0x20),
      seti(ConfigRegType::mc, 1, 0x2000),
      seti(ConfigRegType::vc, 1, 32),
      seti(ConfigRegType::md, 8, 0),
      setx(ConfigRegType::vc, 0, 0, 1),
      bind_cfg(acc, 15, 1, 1),
      bind_mem(lt, 20, 1, 20),
      bind_mem(vec, 0, 8),
      kernel_end() | (1u << 2),
      npu_r(2, 7, 0, 3, 0, 1), // mark.spm reserves src1.
      npu_r(2, 7, 0, 4, 1),    // wait.spm reserves dst.
      npu_r(2, 7, 1, 3),
      npu_r(2, 7, 4, 4),
      npu_r(2, 7, 0, 3, 0, 0, 1),
      npu_r(2, 7, 0, 4, 0, 0, 0, 16),
      npu_r(2, 7, 0, 5),
      npu_r(2, 7, 0, 6),
      npu_r(2, 7, 0, 7),
      npu_r(2, 3, 0, 0),
      npu_r(0, 6, 0, 0),
      npu_r(1, 4, 0, 0),
      0xffffffff,
  };

  for (const auto word : invalid)
    check_eq(decode(word).has_value(), false, std::to_string(word));
}

TEST_CASE(isa_v1_decode_accepts_register_and_immediate_boundaries) {
  using enum NpuDomain;
  constexpr std::uint32_t legal[] = {
      ebin_x(acc, BinaryOp::max, 15, 15, 31),
      bcast(BinaryOp::mul, BroadcastAxis::column, 15, 15, 31),
      eun(vec, UnaryOp::rsqrt, 31, 31),
      fmadd(acc, 15, 15, 15, 15),
      mask(acc, MaskOp::tril, 15, 15, 31, MaskFill::neg_inf),
      reduce(acc, ReduceOp::absmax, 31, 15),
      argmax(vec, 31, 30, 31),
      mem(rt, MemOp::load_transposed, 31, 31, 1023),
      mem(lt, MemOp::store_transposed, 31, 31, 1023),
      gather(vec, 31, 31, 31),
      fill(vec, 31, 0xffff),
      fillx(acc, 15, 31),
      copy(acc, 15, 15),
      row_lane(RowLaneOp::broadcast_lane, 31, 31, 31, true),
      vmma(3, 31, 31, 31, true),
      drain(acc, 15, 3, 31, 31, true),
      aquant(31, 15, 31),
      seti(ConfigRegType::mc, 7, 0x1f1f),
      seti(ConfigRegType::vc, 7, 31),
      seti(ConfigRegType::md, 7, 0xffff),
      setx(ConfigRegType::mc, 7, 31, 31),
      bind_cfg(acc, 1, 7, 14),
      bind_mem(rt, 0, 7, 31),
      fence_mem(),
      fence_all(),
      kernel_end(),
      npu_r(2, 7, 0, 3), // mark.spm x0
      npu_r(2, 7, 0, 4), // wait.spm x0
  };
  for (const auto word : legal)
    check_eq(decode(word).has_value(), true, std::to_string(word));
}

TEST_CASE(isa_v1_operand_fields_follow_each_format) {
  using enum NpuDomain;
  const auto data = [](std::uint32_t word) {
    const auto decoded = decode(word);
    check(decoded && std::holds_alternative<DecodedNpuInstr>(*decoded),
          "expected NPU data instruction");
    return std::get<DecodedNpuInstr>(*decoded);
  };
  // Fixed instruction words keep these checks independent of the test encoder's enums.
  const auto max = std::get<EbinInstr>(data(0x0d003104)); // vmax v1, v2, v3
  check(max.op == BinaryOp::max && max.dest == NpuRegister{vec, 1}, "E_BIN funct3 and domain");
  const auto absmax = std::get<ReduceInstr>(data(0x59000104)); // areduce.rows.absmax v1, a2
  check(absmax.op == ReduceOp::absmax && absmax.src == NpuRegister{acc, 2}, "absmax after argmax");
  const auto arg = std::get<ArgmaxInstr>(data(0x5cc03104)); // vreduce.argmax v1, v3, v2
  check(arg.index_dest.index == 1 && arg.value_dest.index == 3 && arg.src.index == 2,
        "argmax destinations");
  const auto row0 = std::get<MmaInstr>(data(0x00803106)); // vmma.nt.zero c1, lt2[0], rt3
  check(row0.lhs_row == 0 && !row0.accumulate, "VMMA row zero is not a full MMA");
  const auto block = std::get<MemInstr>(data(mem(rt, MemOp::load_transposed, 29, 27, 1023)));
  check(block.reg == NpuRegister{rt, 29} && block.base == 27 && block.offset_bytes == 1023 * 32,
        "M uimm10 spans the R aux and B slots");
  const auto immediate = std::get<FillInstr>(data(fill(vec, 31, 0x8001)));
  check_eq(std::get<std::uint16_t>(immediate.source), 0x8001u, "I keeps both ends of imm16");
  const auto indexed =
      std::get<RowLaneInstr>(data(row_lane(RowLaneOp::insert_lane, 3, 0, 31, true)));
  check_eq(std::get<ScalarRegister>(indexed.src).index, 0u, "R src1 reads x0");
  check_eq(std::get<ScalarRegister>(indexed.index).index, 31u, "R src2 reads x31 when IS is set");
  const auto mark = std::get<SysInstr>(decode(0x70c0007e).value()); // mark.spm x31
  const auto wait = std::get<SysInstr>(decode(0x71000f82).value()); // wait.spm x31
  check(mark.op == SysOp::mark_spm && mark.reg == 31, "mark.spm uses R dst");
  check(wait.op == SysOp::wait_spm && wait.reg == 31, "wait.spm uses R src1");
}
