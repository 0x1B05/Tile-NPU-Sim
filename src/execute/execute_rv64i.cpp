#include "execute/execute.h"

#include "utils/bits.h"
#include "utils/endian.h"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

namespace tile_npu {
namespace {

struct ScalarMemoryOp {
  enum class Kind { load, store };
  Kind kind;
  std::size_t width;
};

std::optional<ScalarMemoryOp> scalar_memory_op(ScalarOp op) {
  using enum ScalarMemoryOp::Kind;
  // clang-format off
  switch (op) {
  case ScalarOp::lb: case ScalarOp::lbu: return ScalarMemoryOp{load, 1};
  case ScalarOp::lh: case ScalarOp::lhu: return ScalarMemoryOp{load, 2};
  case ScalarOp::lw: case ScalarOp::lwu: return ScalarMemoryOp{load, 4};
  case ScalarOp::ld:                     return ScalarMemoryOp{load, 8};
  case ScalarOp::sb:                     return ScalarMemoryOp{store, 1};
  case ScalarOp::sh:                     return ScalarMemoryOp{store, 2};
  case ScalarOp::sw:                     return ScalarMemoryOp{store, 4};
  case ScalarOp::sd:                     return ScalarMemoryOp{store, 8};
  default:                               return std::nullopt;
  }
  // clang-format on
}

ExecuteResult execute_scalar_memory(const ScalarInstr &instr, ScalarMemoryOp access,
                                    ExecContext &ctx) {
  auto &scalar = ctx.state.scalar;
  const auto address = scalar.read_x(instr.regs.src1) + static_cast<std::uint64_t>(instr.imm);
  if (address % access.width != 0) return access_fault(ErrorFlag::scalar_mem_misalign, address);
  if (address > U48_MAX - (access.width - 1))
    return access_fault(ErrorFlag::scalar_mem_fault, address);

  std::array<std::byte, sizeof(std::uint64_t)> bytes{};
  const auto data = std::span(bytes).first(access.width);
  if (access.kind == ScalarMemoryOp::Kind::store) {
    store_le(scalar.read_x(instr.regs.src2), data);
    if (!ctx.memory.write(address, data)) return access_fault(ErrorFlag::scalar_mem_fault, address);
    return {};
  }

  if (!ctx.memory.read(address, data)) return access_fault(ErrorFlag::scalar_mem_fault, address);
  auto value = load_le<std::uint64_t>(data);
  switch (instr.op) {
  case ScalarOp::lb: value = sign_extend<8>(value); break;
  case ScalarOp::lh: value = sign_extend<16>(value); break;
  case ScalarOp::lw: value = sign_extend<32>(value); break;
  default: break;
  }
  scalar.write_x(instr.regs.dest, value);
  return {};
}

} // namespace

ExecuteResult execute_rv64i(const ScalarInstr &instr, ExecContext &ctx) {
  if (const auto access = scalar_memory_op(instr.op))
    return execute_scalar_memory(instr, *access, ctx);

  ScalarState &scalar = ctx.state.scalar;
  const auto pc = scalar.pc;
  const auto link = pc + INSTR_BYTES;
  const auto &r = instr.regs;
  const auto lhs = scalar.read_x(r.src1);
  const auto rhs = scalar.read_x(r.src2);
  const auto imm = static_cast<std::uint64_t>(instr.imm);
  const auto signed_lhs = std::bit_cast<std::int64_t>(lhs);
  const auto signed_rhs = std::bit_cast<std::int64_t>(rhs);
  const auto lhs_word = static_cast<std::uint32_t>(lhs);
  const auto rhs_word = static_cast<std::uint32_t>(rhs);
  const auto imm_word = static_cast<std::uint32_t>(instr.imm);
  const auto signed_lhs_word = std::bit_cast<std::int32_t>(lhs_word);
  const auto shamt = static_cast<unsigned>(rhs & 63);
  const auto word_shamt = static_cast<unsigned>(rhs & 31);

  auto write = [&](std::uint64_t value) -> ExecuteResult {
    scalar.write_x(r.dest, value);
    return {};
  };

  // redirect/jump/branch share the target alignment rule; a misaligned jump
  // faults without writing the link register.
  auto redirect = [](std::uint64_t target) -> ExecuteResult {
    if (target % INSTR_BYTES != 0) {
      return access_fault(ErrorFlag::inst_misalign, target);
    }
    return {.redirect = target};
  };

  auto jump = [&](std::uint64_t target) -> ExecuteResult {
    const auto result = redirect(target);
    if (!result.error) {
      scalar.write_x(r.dest, link);
    }
    return result;
  };

  auto branch = [&](bool taken) -> ExecuteResult {
    if (!taken) {
      return {};
    }
    return redirect(pc + imm);
  };

  // clang-format off
  switch (instr.op) {
  case ScalarOp::lui:     return write(imm);
  case ScalarOp::auipc:   return write(pc + imm);

  case ScalarOp::jal:     return jump(pc + imm);
  case ScalarOp::jalr:    return jump((lhs + imm) & ~std::uint64_t{1});

  case ScalarOp::beq:     return branch(lhs == rhs);
  case ScalarOp::bne:     return branch(lhs != rhs);
  case ScalarOp::blt:     return branch(signed_lhs < signed_rhs);
  case ScalarOp::bge:     return branch(signed_lhs >= signed_rhs);
  case ScalarOp::bltu:    return branch(lhs < rhs);
  case ScalarOp::bgeu:    return branch(lhs >= rhs);

  case ScalarOp::addi:    return write(lhs + imm);
  case ScalarOp::slti:    return write(signed_lhs < static_cast<std::int64_t>(instr.imm));
  case ScalarOp::sltiu:   return write(lhs < imm);
  case ScalarOp::xori:    return write(lhs ^ imm);
  case ScalarOp::ori:     return write(lhs | imm);
  case ScalarOp::andi:    return write(lhs & imm);
  case ScalarOp::slli:    return write(lhs << instr.imm);
  case ScalarOp::srli:    return write(lhs >> instr.imm);
  case ScalarOp::srai:    return write(static_cast<std::uint64_t>(signed_lhs >> instr.imm));
  case ScalarOp::add:     return write(lhs + rhs);
  case ScalarOp::sub:     return write(lhs - rhs);
  case ScalarOp::sll:     return write(lhs << shamt);
  case ScalarOp::slt:     return write(signed_lhs < signed_rhs);
  case ScalarOp::sltu:    return write(lhs < rhs);
  case ScalarOp::bit_xor: return write(lhs ^ rhs);
  case ScalarOp::srl:     return write(lhs >> shamt);
  case ScalarOp::sra:     return write(static_cast<std::uint64_t>(signed_lhs >> shamt));
  case ScalarOp::bit_or:  return write(lhs | rhs);
  case ScalarOp::bit_and: return write(lhs & rhs);
  case ScalarOp::addiw:   return write(sign_extend_word(lhs_word + imm_word));
  case ScalarOp::slliw:   return write(sign_extend_word(lhs_word << instr.imm));
  case ScalarOp::srliw:   return write(sign_extend_word(lhs_word >> instr.imm));
  case ScalarOp::sraiw:   return write(sign_extend_word(signed_lhs_word >> instr.imm));
  case ScalarOp::addw:    return write(sign_extend_word(lhs_word + rhs_word));
  case ScalarOp::subw:    return write(sign_extend_word(lhs_word - rhs_word));
  case ScalarOp::sllw:    return write(sign_extend_word(lhs_word << word_shamt));
  case ScalarOp::srlw:    return write(sign_extend_word(lhs_word >> word_shamt));
  case ScalarOp::sraw:    return write(sign_extend_word(signed_lhs_word >> word_shamt));

  // Stores complete synchronously, and fetch reads the same memory on every step.
  case ScalarOp::fence:
  case ScalarOp::fence_i: return {};
  case ScalarOp::cbo_inval:
  case ScalarOp::cbo_clean:
  case ScalarOp::cbo_flush:
    // Without a data cache, Zicbom only validates the original byte address.
    if (lhs > U48_MAX || !ctx.memory.contains(lhs, 1))
      return access_fault(ErrorFlag::scalar_mem_fault, lhs);
    return {};
  case ScalarOp::ebreak:  return {.error = ErrorFlag::ebreak_stop};

  default: return {.error = ErrorFlag::illegal_inst};
  }
  // clang-format on
}

} // namespace tile_npu
