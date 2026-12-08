#include "execute/execute.h"
#include "units/execute_helpers.h"
#include "units/npu.h"
#include <cfenv>
#include <limits>

using namespace tile_npu;
using namespace tile_npu::test;

namespace {

using enum NpuDomain;

struct ExecutorFixture {
  explicit ExecutorFixture(std::size_t size = 0x100, std::uint64_t base = CODE_BASE)
      : memory(base, size) {}

  State state{};
  Ram memory;
};

std::optional<ErrorFlag> run(ExecutorFixture &f, std::uint32_t word,
                             std::initializer_list<std::pair<unsigned, std::uint64_t>> gprs = {}) {
  const auto decoded = decode(word);
  check(decoded && std::holds_alternative<DecodedNpuInstr>(*decoded),
        "expected a legal NPU data instruction");
  for (auto [index, value] : gprs)
    f.state.scalar.write_x(index, value);
  ExecContext ctx{f.state, f.memory};
  return exec_npu_instr(std::get<DecodedNpuInstr>(*decoded), ctx).error;
}

std::uint32_t read_word(Ram &memory, std::uint64_t addr) {
  std::array<std::byte, 4> bytes{};
  check(memory.read(addr, bytes), "read RAM");
  return load_le<std::uint32_t>(bytes);
}

void setup_matrix(State &s, MatrixConfig dims) {
  s.mc[1] = dims;
  s.lt[0].binding.cfg_id = 1;
  s.rt[0].binding.cfg_id = 1;
  s.a[0].binding.cfg_id = 1;
  s.a[1].binding.cfg_id = 1;
}

void setup_vectors(State &s, VectorConfig dims) {
  s.vc[1] = dims;
  for (auto &reg : s.v)
    reg.binding.cfg_id = 1;
}

} // namespace

TEST_CASE(executor_bf16_fill_copy_and_row_lane_movement) {
  ExecutorFixture f;
  setup_matrix(f.state, {1, 2});
  setup_vectors(f.state, {2});
  check(!run(f, fill(acc, 0, 0x7f81)), "BF16 fill");
  check_eq(f.state.a[0].data[32], 0x7f810000u, "BF16 extends raw NaN bits");

  auto &dst = f.state.a[1];
  f.state.mc[2] = f.state.mc[1];
  dst.binding = {.cfg_id = 2, .md_id = 3};
  check(!run(f, copy(acc, 1, 0)), "Acc copy");
  check_eq(dst.data[32], 0x7f810000u, "acopy copies the second row");
  check_eq(dst.binding.cfg_id, 2u, "acopy keeps a1 bound to mc2");
  check_eq(dst.binding.md_id, 3u, "acopy keeps a1 bound to md3");

  check(!run(f, fillx(vec, 0, 7), {{7, 0x1111111180000000}}), "fillx bit pattern");
  check(!run(f, row_lane(RowLaneOp::insert_lane, 0, 7, 9, true), {{7, 0x3f800000}, {9, 1}}),
        "scalar indexed insert");
  check(!run(f, row_lane(RowLaneOp::insert_row, 1, 0, 1)), "insert row");
  check_eq(dst.data[0], 0x7f810000u, "other effective row preserved");
  check_eq(dst.data[32], 0x80000000u, "raw negative zero preserved");
  check_eq(dst.data[33], 0x3f800000u, "inserted lane");
  check(!run(f, row_lane(RowLaneOp::extract_row, 1, 1, 8, true), {{8, 1}}), "extract row");
  check(!run(f, row_lane(RowLaneOp::broadcast_lane, 1, 1, 1)), "in-place lane broadcast");
  check_eq(f.state.v[1].data[2], 0x3f800000u, "broadcast captured the source lane");
  check_eq(run(f, row_lane(RowLaneOp::extract_row, 1, 1, 8, true), {{8, 0x100000000}}),
           ErrorFlag::cfg_usage_err, "row index uses full GPR width");
}

TEST_CASE(executor_block_offsets_and_transposed_tile_transfers) {
  ExecutorFixture f(0x400, CODE_BASE);
  setup_matrix(f.state, {1, 2}); // 2 x 3 in registers, 3 x 2 in memory for transpose.
  f.state.md[1] = {8};
  f.state.lt[0].binding.md_id = 1;
  f.state.rt[0].binding.md_id = 1;
  for (unsigned row = 0; row < 3; ++row) {
    const std::array bytes{std::byte{static_cast<unsigned char>(1 + 2 * row)},
                           std::byte{static_cast<unsigned char>(2 + 2 * row)}};
    check(f.memory.write(CODE_BASE + 32 + row * 8, bytes), "write transposed source");
  }
  for (const auto domain : {lt, rt})
    check(!run(f, mem(domain, MemOp::load_transposed, 0, 1, 1), {{1, CODE_BASE}}),
          "transpose load uses 32-byte offset units");
  check_eq(f.state.lt[0].data[2], std::uint8_t{5}, "LT row zero");
  check_eq(f.state.rt[0].data[33], std::uint8_t{4}, "RT row one");
  check(!run(f, mem(lt, MemOp::store_transposed, 0, 1, 4), {{1, CODE_BASE}}), "LT transpose store");
  check_eq(read_word(f.memory, CODE_BASE + 128 + 16), 0x0605u, "transposed row bytes");
  f.state.a[0].data[0] = 0x87654321;
  check(!run(f, mem(acc, MemOp::store, 0, 1, 2), {{1, CODE_BASE}}),
        "Acc store uses 128-byte offset units");
  check(!run(f, mem(acc, MemOp::load, 1, 1, 2), {{1, CODE_BASE}}), "Acc load");
  check_eq(f.state.a[1].data[0], 0x87654321u, "Acc transfer is a bitwise little-endian round trip");
}

TEST_CASE(executor_vec_and_lt_gather_read_indices_before_writing) {
  ExecutorFixture f;
  setup_vectors(f.state, {2});
  write_word(f.memory, CODE_BASE, 0x41424344u);
  write_word(f.memory, CODE_BASE + 4, 0x11121314u);
  write_word(f.memory, CODE_BASE + 8, 0x81828384u);
  f.state.v[0].data = {2, 0, 1};
  setup_matrix(f.state, {2, 1});
  f.state.md[1] = {4};
  f.state.lt[0].binding.md_id = 1;
  check(!run(f, mem(lt, MemOp::gather, 0, 1, 0), {{1, CODE_BASE}}),
        "LT gather selects one memory row per index");
  check_eq(f.state.lt[0].data[0], std::uint8_t{0x84}, "first gathered row");
  check_eq(f.state.lt[0].data[33], std::uint8_t{0x43}, "contiguous LT columns");
  check(!run(f, mem(vec, MemOp::gather, 0, 1, 0), {{1, CODE_BASE}}),
        "Vec gather allows index/destination aliasing");
  check_eq(f.state.v[0].data[2], 0x11121314u, "last gathered lane");
  check_eq(f.state.v[0].data[0], 0x81828384u, "first gathered lane");
}

TEST_CASE(executor_memory_fault_priority_and_zero_stride) {
  ExecutorFixture f;
  setup_vectors(f.state, {1});
  f.state.vc[2] = {0};
  f.state.v[1].binding.cfg_id = 2;
  f.state.v[0].binding.md_id = 1;
  f.state.md[1] = {3};
  const auto gather = mem(vec, MemOp::gather, 0, 1, 1);
  check_eq(run(f, gather, {{1, U48_MAX}}), ErrorFlag::cfg_usage_err, "shape before alignment");
  f.state.v[1].binding.cfg_id = 1;
  check_eq(run(f, gather, {{1, U48_MAX}}), ErrorFlag::npu_mem_misalign, "alignment before range");
  f.state.md[1] = {4};
  f.state.v[1].data = {0, UINT32_MAX};
  const auto store = mem(vec, MemOp::store, 0, 1);
  f.state.v[0].data = {1, 2};
  check_eq(run(f, store, {{1, CODE_BASE + 0xfc}}), ErrorFlag::npu_mem_fault,
           "range checked across the entire transfer");
  check_eq(read_word(f.memory, CODE_BASE + 0xfc), 0u, "faulting store has no partial write");
  check_eq(run(f, gather, {{1, CODE_BASE}}), ErrorFlag::npu_mem_fault, "unsigned gather indices");
  f.state.md[1] = {0};
  check(!run(f, store, {{1, CODE_BASE}}), "zero stride valid");
  check_eq(read_word(f.memory, CODE_BASE), 2u, "ascending lane stores overwrite the same address");
}

TEST_CASE(executor_elementwise_broadcast_fma_and_masks) {
  ExecutorFixture f;
  setup_matrix(f.state, {1, 1});
  setup_vectors(f.state, {1});
  auto &a = f.state.a;
  auto &v = f.state.v;
  a[0].data[0] = as_u32(2.0f);
  a[0].data[1] = as_u32(3.0f);
  a[0].data[32] = as_u32(4.0f);
  a[0].data[33] = as_u32(5.0f);
  v[0].data = {as_u32(10.0f), as_u32(20.0f)};
  check(!run(f, bcast(BinaryOp::sub, BroadcastAxis::row, 1, 0, 0)), "subtract by row");
  check_eq(a[1].data[32], as_u32(-16.0f), "row scale uses row index");
  check(!run(f, bcast(BinaryOp::mul, BroadcastAxis::column, 1, 0, 0)), "multiply by column");
  check_eq(a[1].data[1], as_u32(60.0f), "column scale uses column index");
  check(!run(f, ebin_x(vec, BinaryOp::mul, 1, 0, 6), {{6, as_u32(0.5f)}}), "scalar binary uses B");
  check_eq(v[1].data[1], as_u32(10.0f), "vector multiply result");
  v[2].data = {0x3f800001, as_u32(1.0f)};
  v[3].data = {0x3f800001, as_u32(1.0f)};
  v[4].data = {0xbf800002, as_u32(2.0f)};
  check(!run(f, fmadd(vec, 2, 2, 3, 4)), "in-place FMA");
  check_eq(v[2].data[0], as_u32(0x1p-46f), "FMA has one rounding");
  check(!run(f, mask(acc, MaskOp::tail, 1, 0, 2, MaskFill::neg_inf), {{2, (2ull << 32) | 1}}),
        "matrix tail");
  check_eq(a[1].data[1], a[0].data[1], "column bounds come from high word");
  check_eq(a[1].data[32], 0xff800000u, "row bounds come from low word");
  check(!run(f, mask(acc, MaskOp::tril, 1, 0, 2, MaskFill::minus_one), {{2, UINT64_MAX}}),
        "negative diagonal");
  check_eq(a[1].data[0], as_u32(-1.0f), "exclude diagonal");
  check_eq(a[1].data[32], a[0].data[32], "keep lower diagonal");
  check(!run(f, mask(vec, MaskOp::tail, 1, 0, 2, MaskFill::pos_inf), {{2, 1}}), "Vec tail");
  check_eq(v[1].data[1], 0x7f800000u, "tail uses specified fill");
}

TEST_CASE(executor_fp_specials_and_min_max_nan_rules) {
  ExecutorFixture f;
  setup_vectors(f.state, {3});
  auto &v = f.state.v;
  v[0].data = {0x80000000, 0xff810004, 0xff800000, as_u32(4.0f)};
  unsigned dst = 1;
  for (const auto op : {UnaryOp::abs, UnaryOp::neg, UnaryOp::exp2, UnaryOp::rcp, UnaryOp::rsqrt}) {
    check(!run(f, eun(vec, op, dst++, 0)), "unary op");
  }
  check_eq(v[1].data[1], 0x7f810004u, "abs preserves payload");
  check_eq(v[2].data[1], 0x7f810004u, "neg flips sign only");
  check_eq(v[3].data[2], 0u, "exp2 negative infinity");
  check_eq(v[4].data[2], 0x80000000u, "rcp negative infinity");
  check_eq(v[5].data[0], 0xff800000u, "rsqrt negative zero");
  check_eq(v[5].data[2], 0x7fc00000u, "rsqrt negative infinity canonical NaN");
  check_eq(v[5].data[3], as_u32(0.5f), "rsqrt normal input");
  v[6].data = {0u, 0x7fc00022u, 0x7fc00033u, v[0].data[3]};
  check(!run(f, ebin(vec, BinaryOp::min, 7, 0, 6)), "minNum");
  check_eq(v[7].data[0], 0x80000000u, "min keeps negative zero");
  check_eq(v[7].data[1], 0x7fc00000u, "min canonicalizes two NaNs");
  check(!run(f, ebin(vec, BinaryOp::max, 7, 0, 6)), "maxNum");
  check_eq(v[7].data[0], 0u, "max keeps positive zero");
  check_eq(v[7].data[2], 0xff800000u, "max ignores one NaN");
}

TEST_CASE(executor_reduction_tree_and_aliasing_argmax) {
  ExecutorFixture f;
  setup_matrix(f.state, {1, 2});
  setup_vectors(f.state, {1});
  auto &a = f.state.a[0].data;
  a[0] = as_u32(1.0f);
  a[1] = as_u32(-2.0f);
  a[2] = as_u32(3.0f);
  a[32] = 0x7fc00033;
  a[33] = 0x7fc00044;
  a[34] = 0x7fc00055;
  const std::pair<ReduceOp, float> cases[]{{ReduceOp::sum, 2.0f},
                                           {ReduceOp::max, 3.0f},
                                           {ReduceOp::sumsq, 14.0f},
                                           {ReduceOp::absmax, 3.0f}};
  for (auto [op, expected] : cases) {
    check(!run(f, reduce(acc, op, 0, 0)), "row reduction");
    check_eq(f.state.v[0].data[0], as_u32(expected), "reduce numeric result");
    const auto nan_row = op == ReduceOp::absmax ? 0u : op == ReduceOp::max ? a[32] : 0x7fc00000u;
    check_eq(f.state.v[0].data[1], nan_row, "operation-specific all-NaN result");
  }
  check(!run(f, argmax(acc, 0, 1, 0)), "row argmax");
  check_eq(f.state.v[0].data[0], 2u, "maximum index");
  check_eq(f.state.v[1].data[1], a[32], "argmax preserves first NaN bits");

  f.state.vc[2] = {4};
  f.state.v[2].binding.cfg_id = 2;
  f.state.v[2].data = {as_u32(1e20f), as_u32(1.0f), as_u32(-1e20f), as_u32(1.0f), as_u32(3.0f)};
  check(!run(f, reduce(vec, ReduceOp::sum, 0, 2)), "vector sum broadcasts");
  check_eq(f.state.v[0].data[1], as_u32(3.0f), "adjacent binary tree carries odd leaf");
  f.state.v[2].data = {0x80000000, 0, 0xff800000, 0x7fc00001, 0};
  check(!run(f, argmax(vec, 2, 1, 2)), "source aliases index dest");
  check_eq(f.state.v[2].data[4], 0u, "signed zero tie keeps smaller index");
  check_eq(f.state.v[1].data[1], 0x80000000u, "value retains winning signed zero");
}

TEST_CASE(executor_single_lane_sum_canonicalizes_nan) {
  ExecutorFixture f;
  setup_vectors(f.state, {0});
  f.state.v[0].data[0] = 0xffc12345u;
  check(!run(f, reduce(vec, ReduceOp::sum, 1, 0)), "single-lane sum");
  check_eq(f.state.v[1].data[0], 0x7fc00000u, "sum canonicalizes the unpaired leaf");
}

TEST_CASE(executor_mma_vmma_matc_and_drain) {
  ExecutorFixture f;
  setup_matrix(f.state, {1, 1});
  setup_vectors(f.state, {1});
  f.state.lt[0].data[0] = 0xfe;
  f.state.lt[0].data[1] = 3;
  f.state.lt[0].data[32] = 4;
  f.state.lt[0].data[33] = 5;
  f.state.rt[0].data[0] = 1;
  f.state.rt[0].data[1] = 2;
  f.state.rt[0].data[32] = 3;
  f.state.rt[0].data[33] = 0xff;
  check_eq(run(f, mma(0, 0, 0, true)), ErrorFlag::cfg_usage_err, "acc requires valid MatC");
  check(!run(f, mma(0, 0, 0)), "MMA uses both tile banks");
  check_eq(f.state.c[0].data[0], 4u, "signed sum");
  check_eq(f.state.c[0].data[1], static_cast<std::uint32_t>(-9), "RT rows map to output columns");
  f.state.c[0].data[0] = 0x7fffffffu;
  check(!run(f, mma(0, 0, 0, true)), "MMA accumulate");
  check_eq(f.state.c[0].data[0], 0x80000003u, "MatC wraps at i32 boundary");
  f.state.v[0].data = {as_u32(0.5f), as_u32(0.25f)};
  f.state.v[1].data = {as_u32(2.0f), as_u32(4.0f)};
  check(!run(f, drain(acc, 0, 0, 0, 1)), "ADRAIN set");
  check_eq(f.state.a[0].data[1], as_u32(-36.0f), "dequantized second column");
  check(!run(f, drain(acc, 0, 0, 0, 1, true)), "ADRAIN add");
  check_eq(f.state.a[0].data[1], as_u32(-72.0f), "drain leaves MatC available for reuse");
  check(!run(f, vmma(1, 0, 0, 1)), "VMMA select row");
  check(!run(f, vmma(1, 0, 0, 0, true)), "VMMA accumulate");
  check_eq(f.state.c[1].bounds.max_row, 0u, "VMMA produces one row");
  check_eq(f.state.c[1].data[0], 18u, "both selected LT rows contribute");
  check(!run(f, drain(vec, 0, 1, 0, 1)), "VDRAIN with aliased scale");
  check_eq(f.state.v[0].data[1], as_u32(-4.0f), "scale lane zero captured before writes");
  check_eq(run(f, drain(vec, 2, 0, 0, 1)), ErrorFlag::cfg_usage_err,
           "VDRAIN rejects multirow MatC");
}

TEST_CASE(executor_quantize_saturates_and_rounds_to_even) {
  ExecutorFixture f;
  setup_matrix(f.state, {0, 5});
  setup_vectors(f.state, {0});
  f.state.v[0].data[0] = as_u32(2.0f);
  auto &a = f.state.a[0].data;
  a[0] = as_u32(5.0f);
  a[1] = as_u32(7.0f);
  a[2] = as_u32(-5.0f);
  a[3] = 0x7f800000;
  a[4] = 0xff800000;
  a[5] = 0x7fc00002;
  const auto saved = std::fegetround();
  std::fesetround(FE_UPWARD);
  const auto error = run(f, aquant(0, 0, 0));
  const auto after = std::fegetround();
  std::fesetround(saved);
  check(!error, "aquant");
  check_eq(after, FE_UPWARD, "functional execution restores host rounding mode");
  const std::array<std::uint8_t, 6> expected{2, 4, 254, 127, 129, 0};
  for (unsigned i = 0; i < expected.size(); ++i)
    check_eq(f.state.lt[0].data[i], expected[i], "saturated RNE result");

  check(!run(f, ltdequant(1, 0, 0)), "ltdequant");
  check_eq(f.state.a[1].data[2], as_u32(-4.0f), "signed LT and scale");
  check_eq(f.state.a[1].data[4], as_u32(-254.0f), "negative saturation round trip");
}

TEST_CASE(manually_constructed_ir_rejects_invalid_registers_before_shape_lookup) {
  ExecutorFixture f;
  ExecContext ctx{f.state, f.memory};
  check_eq(exec_npu_instr(FmaInstr{{acc, 16}, {acc, 0}, {acc, 0}, {acc, 0}}, ctx).error,
           ErrorFlag::illegal_inst, "Acc index outside bank");
  check_eq(exec_npu_instr(MemInstr{MemOp::store, {rt, 0}}, ctx).error, ErrorFlag::illegal_inst,
           "RT has no store form");
  check_eq(exec_npu_instr(ReduceInstr{ReduceOp::argmax, {vec, 1}, {acc, 0}, {vec, 1}}, ctx).error,
           ErrorFlag::illegal_inst, "distinct argmax destinations");
}
