#include "decode/decode_npu.h"

#include "decode/encoding.h"
#include "decode/pattern.h"

namespace tile_npu {
namespace {

using enum NpuDomain;

std::optional<DecodedInstr> decode_ebin(std::uint32_t word) {
  const auto f = encoding::NpuR::from(word);
  const auto dom = static_cast<NpuDomain>(f.sel2);
  const bool bx = f.modifier;
  const RegisterSource rhs =
      bx ? RegisterSource{ScalarRegister{f.src2}} : RegisterSource{NpuRegister{dom, f.src2}};
  return DecodedNpuInstr{EbinInstr{
      .op = static_cast<BinaryOp>(f.funct3),
      .dest = {dom, f.dst},
      .lhs = {dom, f.src1},
      .rhs = rhs,
  }};
}

std::optional<DecodedInstr> decode_bcast(std::uint32_t word) {
  const auto f = encoding::NpuR::from(word);
  return DecodedNpuInstr{BcastInstr{
      .op = static_cast<BinaryOp>(f.funct3),
      .dest = {acc, f.dst},
      .matrix = {acc, f.src1},
      .vector = {vec, f.src2},
      .by_col = f.modifier,
  }};
}

std::optional<DecodedInstr> decode_unary(std::uint32_t word) {
  const auto f = encoding::NpuR::from(word);
  const auto dom = static_cast<NpuDomain>(f.sel2);
  return DecodedNpuInstr{EunInstr{
      .op = static_cast<UnaryOp>(f.funct3),
      .dest = {dom, f.dst},
      .src = {dom, f.src1},
  }};
}

std::optional<DecodedInstr> decode_fma(std::uint32_t word) {
  const auto f = encoding::NpuR::from(word);
  const auto dom = static_cast<NpuDomain>(f.sel2);
  return DecodedNpuInstr{FmaInstr{
      .dest = {dom, f.dst},
      .lhs = {dom, f.src1},
      .rhs = {dom, f.src2},
      .addend = {dom, f.aux5},
  }};
}

std::optional<DecodedInstr> decode_mask(std::uint32_t word) {
  const auto f = encoding::NpuR::from(word);
  const auto fill = f.aux5;
  if (fill >= MASK_FILLS.size()) return std::nullopt;
  const auto dom = static_cast<NpuDomain>(f.sel2);
  return DecodedNpuInstr{MaskInstr{
      .op = static_cast<MaskOp>(f.funct3),
      .dest = {dom, f.dst},
      .src = {dom, f.src1},
      .fill = MASK_FILLS[fill],
      .bounds = f.src2,
  }};
}

std::optional<DecodedInstr> decode_reduce(std::uint32_t word) {
  const auto f = encoding::NpuR::from(word);
  return DecodedNpuInstr{ReduceInstr{
      .op = static_cast<ReduceOp>(f.funct3),
      .dest = {vec, f.dst},
      .src = {static_cast<NpuDomain>(f.sel2), f.src1},
  }};
}

std::optional<DecodedInstr> decode_argmax(std::uint32_t word) {
  const auto f = encoding::NpuR::from(word);
  if (f.dst == f.src2) return std::nullopt;
  return DecodedNpuInstr{ArgmaxInstr{
      .index_dest = {vec, f.dst},
      .value_dest = {vec, f.src2},
      .src = {static_cast<NpuDomain>(f.sel2), f.src1},
  }};
}

std::optional<DecodedInstr> decode_block(std::uint32_t word) {
  const auto f = encoding::NpuM::from(word);
  const auto dom = static_cast<NpuDomain>(f.sel2);
  return DecodedNpuInstr{MemInstr{
      .op = static_cast<MemOp>(f.funct3),
      .reg = {dom, f.dst},
      .base = f.base,
      .offset_bytes = f.uimm10 * default_stride(dom),
  }};
}

std::optional<DecodedInstr> decode_gather(std::uint32_t word) {
  const auto f = encoding::NpuR::from(word);
  return DecodedNpuInstr{GatherInstr{
      .dest = {static_cast<NpuDomain>(f.sel2), f.dst},
      .base = f.src1,
      .index_vec = f.src2,
  }};
}

std::optional<DecodedInstr> decode_fill(std::uint32_t word) {
  const auto f = encoding::NpuI::from(word);
  return DecodedNpuInstr{FillInstr{{static_cast<NpuDomain>(f.sel2), f.dst}, f.imm16}};
}

std::optional<DecodedInstr> decode_fillx(std::uint32_t word) {
  const auto f = encoding::NpuR::from(word);
  return DecodedNpuInstr{
      FillInstr{{static_cast<NpuDomain>(f.sel2), f.dst}, ScalarRegister{f.src1}}};
}

std::optional<DecodedInstr> decode_copy(std::uint32_t word) {
  const auto f = encoding::NpuR::from(word);
  const auto dom = static_cast<NpuDomain>(f.sel2);
  return DecodedNpuInstr{CopyInstr{{dom, f.dst}, {dom, f.src1}}};
}

LaneIndex row_lane_index(const encoding::NpuR &f) {
  const auto index = f.src2;
  if (f.modifier) return ScalarRegister{index}; // IS = 1
  return index;
}

template <RowLaneOp Op, NpuDomain Dest, NpuDomain Src>
std::optional<DecodedInstr> decode_row_lane(std::uint32_t word) {
  const auto f = encoding::NpuR::from(word);
  return DecodedNpuInstr{RowLaneInstr{
      .op = Op,
      .dest = {Dest, f.dst},
      .src = NpuRegister{Src, f.src1},
      .index = row_lane_index(f),
  }};
}

std::optional<DecodedInstr> decode_insert_lane(std::uint32_t word) {
  const auto f = encoding::NpuR::from(word);
  return DecodedNpuInstr{RowLaneInstr{
      .op = RowLaneOp::insert_lane,
      .dest = {vec, f.dst},
      .src = ScalarRegister{f.src1},
      .index = row_lane_index(f),
  }};
}

std::optional<DecodedInstr> decode_mma(std::uint32_t word) {
  const auto f = encoding::NpuR::from(word);
  return DecodedNpuInstr{MmaInstr{
      .dest = {matc, f.dst},
      .lhs = {lt, f.src1},
      .rhs = {rt, f.src2},
      .accumulate = (f.funct3 & 1) != 0,
      .lhs_row = (f.funct3 & 0b010) ? std::optional{f.aux5} : std::nullopt,
  }};
}

std::optional<DecodedInstr> decode_drain(std::uint32_t word) {
  const auto f = encoding::NpuR::from(word);
  return DecodedNpuInstr{DrainInstr{
      .dest = {static_cast<NpuDomain>(f.sel2), f.dst},
      .src = {matc, f.aux5},
      .row_scale = {vec, f.src1},
      .col_scale = {vec, f.src2},
      .add = (f.funct3 & 1) != 0,
  }};
}

template <NpuDomain Dest, NpuDomain Src>
std::optional<DecodedInstr> decode_quant(std::uint32_t word) {
  const auto f = encoding::NpuR::from(word);
  return DecodedNpuInstr{QuantInstr{
      .dest = {Dest, f.dst},
      .src = {Src, f.src1},
      .scale = {vec, f.src2},
  }};
}

std::optional<DecodedInstr> decode_seti(std::uint32_t word) {
  const auto f = encoding::NpuI::from(word);
  return NpuConfigInstr{CfgSetiInstr{
      .reg_type = static_cast<ConfigRegType>(f.sel2),
      .dest = f.dst,
      .immediate = f.imm16,
  }};
}

std::optional<DecodedInstr> decode_setx(std::uint32_t word) {
  const auto f = encoding::NpuR::from(word);
  return NpuConfigInstr{CfgSetxInstr{
      .reg_type = static_cast<ConfigRegType>(f.sel2),
      .dest = f.dst,
      .a = f.src1,
      .b = f.src2,
  }};
}

std::optional<DecodedInstr> decode_bind(std::uint32_t word) {
  const auto f = encoding::NpuR::from(word);
  const auto dom = static_cast<NpuDomain>(f.sel2);
  if (unsigned(f.dst) + f.src2 >= register_count(dom)) return std::nullopt;
  return NpuConfigInstr{CfgBindInstr{
      .first = {dom, f.dst},
      .config_id = f.src1,
      .last_offset = f.src2,
      .memory = f.modifier,
  }};
}

template <SysOp Op> std::optional<DecodedInstr> decode_sys(std::uint32_t word) {
  if constexpr (Op == SysOp::mark_spm) return SysInstr{Op, encoding::NpuR::from(word).dst};
  if constexpr (Op == SysOp::wait_spm) return SysInstr{Op, encoding::NpuR::from(word).src1};
  return SysInstr{Op};
}

// clang-format off
constexpr DecodeEntry NPU_TABLE[] = {
    // R: major4 sel3 funct3 aux5 B5 A5 D5 q. A leading zero in an Acc slot enforces a0..a15.
    // E_BIN: BX selects a GPR for B5, which then has its full five-bit range.
    {"0000 100 0?? 00000 0???? 0???? 0???? 00", decode_ebin},
    {"0000 101 0?? 00000 ????? 0???? 0???? 00", decode_ebin},
    {"0000 11? 0?? 00000 ????? ????? ????? 00", decode_ebin},
    {"0000 100 100 00000 0???? 0???? 0???? 00", decode_ebin},
    {"0000 101 100 00000 ????? 0???? 0???? 00", decode_ebin},
    {"0000 11? 100 00000 ????? ????? ????? 00", decode_ebin},
    // E_BCAST, E_UNARY, E_FMA, E_MASK
    {"0001 00? 00? 00000 ????? 0???? 0???? 00", decode_bcast},
    {"0001 00? 010 00000 ????? 0???? 0???? 00", decode_bcast},
    {"0010 100 0?? 00000 00000 0???? 0???? 00", decode_unary},
    {"0010 110 0?? 00000 00000 ????? ????? 00", decode_unary},
    {"0010 100 100 00000 00000 0???? 0???? 00", decode_unary},
    {"0010 110 100 00000 00000 ????? ????? 00", decode_unary},
    {"0011 100 000 0???? 0???? 0???? 0???? 00", decode_fma},
    {"0011 110 000 ????? ????? ????? ????? 00", decode_fma},
    {"0100 100 00? 00??? ????? 0???? 0???? 00", decode_mask},
    {"0100 110 000 00??? ????? ????? ????? 00", decode_mask},
    // E_RED: B5 is zero for single-destination forms and vVal for argmax.
    {"0101 100 00? 00000 00000 0???? ????? 00", decode_reduce},
    {"0101 110 00? 00000 00000 ????? ????? 00", decode_reduce},
    {"0101 100 010 00000 00000 0???? ????? 00", decode_reduce},
    {"0101 110 010 00000 00000 ????? ????? 00", decode_reduce},
    {"0101 100 011 00000 ????? 0???? ????? 00", decode_argmax},
    {"0101 110 011 00000 ????? ????? ????? 00", decode_argmax},
    {"0101 100 100 00000 00000 0???? ????? 00", decode_reduce},

    // MEM: block forms carry uimm10, gather carries vIdx in B5.
    {"0000 000 ?0? ?????????? ????? ????? 01",  decode_block},   // LT load/store, including transpose
    {"0000 010 ?00 ?????????? ????? ????? 01",  decode_block},   // RT load and load.t
    {"0000 100 00? ?????????? ????? 0???? 01",  decode_block},   // Acc load/store
    {"0000 110 00? ?????????? ????? ????? 01",  decode_block},   // Vec load/store
    {"0000 000 010 00000 ????? ????? ????? 01", decode_gather},  // LT
    {"0000 110 010 00000 ????? ????? ????? 01", decode_gather},  // Vec
    // FILL_IMM (I), REG_MOVE (R)
    {"0001 10 000 ???????????????? 0???? 01",   decode_fill},
    {"0001 11 000 ???????????????? ????? 01",   decode_fill},
    {"0010 100 000 00000 00000 ????? 0???? 01", decode_fillx},
    {"0010 110 000 00000 00000 ????? ????? 01", decode_fillx},
    {"0010 100 001 00000 00000 0???? 0???? 01", decode_copy},
    {"0010 110 001 00000 00000 ????? ????? 01", decode_copy},
    // ROW_LANE_MOVE: IS selects an immediate or GPR index for each form.
    {"0011 00? 000 00000 ????? ????? 0???? 01", decode_row_lane<RowLaneOp::insert_row, acc, vec>},
    {"0011 00? 001 00000 ????? 0???? ????? 01", decode_row_lane<RowLaneOp::extract_row, vec, acc>},
    {"0011 00? 010 00000 ????? ????? ????? 01", decode_insert_lane},
    {"0011 00? 011 00000 ????? ????? ????? 01", decode_row_lane<RowLaneOp::broadcast_lane, vec, vec>},

    // MMA, DRAIN, QNT
    {"0000 000 00? 00000 ????? ????? 000?? 10", decode_mma},     // MMA
    {"0000 000 01? ????? ????? ????? 000?? 10", decode_mma},     // VMMA with row5
    {"0001 100 00? 000?? ????? ????? 0???? 10", decode_drain},
    {"0001 110 00? 000?? ????? ????? ????? 10", decode_drain},
    {"0010 000 000 00000 ????? 0???? ????? 10", decode_quant<lt, acc>},
    {"0010 000 001 00000 ????? ????? 0???? 10", decode_quant<acc, lt>},
    // CFG_SETI, CFG_REG: MC / VC / MD in each group.
    {"0100 00 000 000????? 000????? 00??? 10",  decode_seti},
    {"0100 01 000 00000000000????? 00??? 10",   decode_seti},
    {"0100 10 000 ???????????????? 00??? 10",   decode_seti},
    {"0101 000 000 00000 ????? ????? 00??? 10", decode_setx},
    {"0101 010 000 00000 00000 ????? 00??? 10", decode_setx},
    {"0101 100 000 00000 00000 ????? 00??? 10", decode_setx},
    // CFG_BIND: D5 is the first data register, A5 the config ID and B5 the last offset.
    {"0110 0?? 000 00000 ????? 00??? ????? 10", decode_bind},
    {"0110 10? 000 00000 0???? 00??? 0???? 10", decode_bind},
    {"0110 11? 000 00000 ????? 00??? ????? 10", decode_bind},
    // SYS
    {"0111 000 000 00000 00000 00000 00000 10", decode_sys<SysOp::fence_mem>},
    {"0111 000 001 00000 00000 00000 00000 10", decode_sys<SysOp::fence_all>},
    {"0111 000 010 00000 00000 00000 00000 10", decode_sys<SysOp::kernel_end>},
    {"0111 000 011 00000 00000 00000 ????? 10", decode_sys<SysOp::mark_spm>},
    {"0111 000 100 00000 00000 ????? 00000 10", decode_sys<SysOp::wait_spm>},
};
// clang-format on

static_assert(disjoint(NPU_TABLE), "overlapping NPU encodings");

} // namespace

std::optional<DecodedInstr> decode_npu(std::uint32_t word) { return match(NPU_TABLE, word); }

} // namespace tile_npu
