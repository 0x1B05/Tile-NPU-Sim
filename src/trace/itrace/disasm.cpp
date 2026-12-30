#include "trace/itrace/disasm.h"

#include "trace/names.h"
#include "utils/common.h"
#include "utils/format.h"

#include <array>
#include <cstdint>
#include <sstream>
#include <string>
#include <string_view>
#include <variant>

namespace tile_npu::trace {
namespace {

// RV64 ABI names are used for scalar instructions. NPU scalar operands use
// xN so that an Acc register named a0 cannot be confused with scalar a0.
constexpr std::array<std::string_view, NUM_SCALAR_REGS> ABI_NAMES = {
    "zero", "ra", "sp", "gp", "tp",  "t0",  "t1", "t2", "s0", "s1", "a0",
    "a1",   "a2", "a3", "a4", "a5",  "a6",  "a7", "s2", "s3", "s4", "s5",
    "s6",   "s7", "s8", "s9", "s10", "s11", "t3", "t4", "t5", "t6",
};

std::string abi_reg(RegisterIndex index) {
  return index < ABI_NAMES.size() ? std::string(ABI_NAMES[index]) : "x?";
}

std::string x_reg(RegisterIndex index) { return "x" + std::to_string(index); }

std::string reg(NpuRegister r) { return prefix(r.domain) + std::to_string(r.index); }

std::string source_name(const RegisterSource &src) {
  return std::visit(Overloaded{[](NpuRegister r) { return reg(r); },
                               [](ScalarRegister x) { return x_reg(x.index); }},
                    src);
}

std::string scalar_instr(const ScalarInstr &instr, std::uint64_t pc) {
  std::ostringstream out;
  const auto rd = abi_reg(instr.regs.dest);
  const auto rs1 = abi_reg(instr.regs.src1);
  const auto rs2 = abi_reg(instr.regs.src2);
  const auto imm = static_cast<std::int64_t>(instr.imm);

  switch (instr.op) {
  case ScalarOp::lui:
    out << "lui " << rd << ", " << hex32(static_cast<std::uint32_t>(instr.imm));
    break;
  case ScalarOp::auipc:
    out << "auipc " << rd << ", " << hex32(static_cast<std::uint32_t>(instr.imm));
    break;
  case ScalarOp::jal:
    out << "jal " << rd << ", " << hex64(pc + static_cast<std::uint64_t>(imm));
    break;
  case ScalarOp::jalr: out << "jalr " << rd << ", " << imm << "(" << rs1 << ")"; break;
  case ScalarOp::lb:
  case ScalarOp::lh:
  case ScalarOp::lw:
  case ScalarOp::ld:
  case ScalarOp::lbu:
  case ScalarOp::lhu:
  case ScalarOp::lwu:
    out << (instr.op == ScalarOp::lb    ? "lb"
            : instr.op == ScalarOp::lh  ? "lh"
            : instr.op == ScalarOp::lw  ? "lw"
            : instr.op == ScalarOp::ld  ? "ld"
            : instr.op == ScalarOp::lbu ? "lbu"
            : instr.op == ScalarOp::lhu ? "lhu"
                                        : "lwu")
        << " " << rd << ", " << imm << "(" << rs1 << ")";
    break;
  case ScalarOp::sb:
  case ScalarOp::sh:
  case ScalarOp::sw:
  case ScalarOp::sd:
    out << (instr.op == ScalarOp::sb   ? "sb"
            : instr.op == ScalarOp::sh ? "sh"
            : instr.op == ScalarOp::sw ? "sw"
                                       : "sd")
        << " " << rs2 << ", " << imm << "(" << rs1 << ")";
    break;
  case ScalarOp::beq:
  case ScalarOp::bne:
  case ScalarOp::blt:
  case ScalarOp::bge:
  case ScalarOp::bltu:
  case ScalarOp::bgeu:
    out << (instr.op == ScalarOp::beq    ? "beq"
            : instr.op == ScalarOp::bne  ? "bne"
            : instr.op == ScalarOp::blt  ? "blt"
            : instr.op == ScalarOp::bge  ? "bge"
            : instr.op == ScalarOp::bltu ? "bltu"
                                         : "bgeu")
        << " " << rs1 << ", " << rs2 << ", " << hex64(pc + static_cast<std::uint64_t>(imm));
    break;
  case ScalarOp::addi:
  case ScalarOp::slti:
  case ScalarOp::sltiu:
  case ScalarOp::xori:
  case ScalarOp::ori:
  case ScalarOp::andi:
    out << (instr.op == ScalarOp::addi    ? "addi"
            : instr.op == ScalarOp::slti  ? "slti"
            : instr.op == ScalarOp::sltiu ? "sltiu"
            : instr.op == ScalarOp::xori  ? "xori"
            : instr.op == ScalarOp::ori   ? "ori"
                                          : "andi")
        << " " << rd << ", " << rs1 << ", " << imm;
    break;
  case ScalarOp::slli:
  case ScalarOp::srli:
  case ScalarOp::srai:
  case ScalarOp::slliw:
  case ScalarOp::srliw:
  case ScalarOp::sraiw:
    out << (instr.op == ScalarOp::slli    ? "slli"
            : instr.op == ScalarOp::srli  ? "srli"
            : instr.op == ScalarOp::srai  ? "srai"
            : instr.op == ScalarOp::slliw ? "slliw"
            : instr.op == ScalarOp::srliw ? "srliw"
                                          : "sraiw")
        << " " << rd << ", " << rs1 << ", " << imm;
    break;
  case ScalarOp::addiw: out << "addiw " << rd << ", " << rs1 << ", " << imm; break;
  case ScalarOp::add: out << "add " << rd << ", " << rs1 << ", " << rs2; break;
  case ScalarOp::sub: out << "sub " << rd << ", " << rs1 << ", " << rs2; break;
  case ScalarOp::sll: out << "sll " << rd << ", " << rs1 << ", " << rs2; break;
  case ScalarOp::slt: out << "slt " << rd << ", " << rs1 << ", " << rs2; break;
  case ScalarOp::sltu: out << "sltu " << rd << ", " << rs1 << ", " << rs2; break;
  case ScalarOp::bit_xor: out << "xor " << rd << ", " << rs1 << ", " << rs2; break;
  case ScalarOp::srl: out << "srl " << rd << ", " << rs1 << ", " << rs2; break;
  case ScalarOp::sra: out << "sra " << rd << ", " << rs1 << ", " << rs2; break;
  case ScalarOp::bit_or: out << "or " << rd << ", " << rs1 << ", " << rs2; break;
  case ScalarOp::bit_and: out << "and " << rd << ", " << rs1 << ", " << rs2; break;
  case ScalarOp::addw: out << "addw " << rd << ", " << rs1 << ", " << rs2; break;
  case ScalarOp::subw: out << "subw " << rd << ", " << rs1 << ", " << rs2; break;
  case ScalarOp::sllw: out << "sllw " << rd << ", " << rs1 << ", " << rs2; break;
  case ScalarOp::srlw: out << "srlw " << rd << ", " << rs1 << ", " << rs2; break;
  case ScalarOp::sraw: out << "sraw " << rd << ", " << rs1 << ", " << rs2; break;
  case ScalarOp::mul: out << "mul " << rd << ", " << rs1 << ", " << rs2; break;
  case ScalarOp::mulh: out << "mulh " << rd << ", " << rs1 << ", " << rs2; break;
  case ScalarOp::mulhsu: out << "mulhsu " << rd << ", " << rs1 << ", " << rs2; break;
  case ScalarOp::mulhu: out << "mulhu " << rd << ", " << rs1 << ", " << rs2; break;
  case ScalarOp::div: out << "div " << rd << ", " << rs1 << ", " << rs2; break;
  case ScalarOp::divu: out << "divu " << rd << ", " << rs1 << ", " << rs2; break;
  case ScalarOp::rem: out << "rem " << rd << ", " << rs1 << ", " << rs2; break;
  case ScalarOp::remu: out << "remu " << rd << ", " << rs1 << ", " << rs2; break;
  case ScalarOp::mulw: out << "mulw " << rd << ", " << rs1 << ", " << rs2; break;
  case ScalarOp::divw: out << "divw " << rd << ", " << rs1 << ", " << rs2; break;
  case ScalarOp::divuw: out << "divuw " << rd << ", " << rs1 << ", " << rs2; break;
  case ScalarOp::remw: out << "remw " << rd << ", " << rs1 << ", " << rs2; break;
  case ScalarOp::remuw: out << "remuw " << rd << ", " << rs1 << ", " << rs2; break;
  case ScalarOp::fence: out << "fence"; break;
  case ScalarOp::fence_i: out << "fence.i"; break;
  case ScalarOp::cbo_inval: out << "cbo.inval 0(" << rs1 << ")"; break;
  case ScalarOp::cbo_clean: out << "cbo.clean 0(" << rs1 << ")"; break;
  case ScalarOp::cbo_flush: out << "cbo.flush 0(" << rs1 << ")"; break;
  case ScalarOp::ebreak: out << "ebreak"; break;
  }
  return out.str();
}

std::string sys_instr(SysInstr instr) {
  switch (instr.op) {
  case SysOp::fence_mem: return "fence.mem";
  case SysOp::fence_all: return "fence.all";
  case SysOp::kernel_end: return "kernel.end";
  case SysOp::mark_spm: return "mark.spm " + x_reg(instr.reg);
  case SysOp::wait_spm: return "wait.spm " + x_reg(instr.reg);
  default: unreachable("invalid system instruction");
  }
}

std::string npu_instr(const DecodedNpuInstr &instr) {
  std::ostringstream out;
  std::visit([&](const auto &op) { out << mnemonic(op) << ' '; }, instr);
  std::visit(
      Overloaded{
          [&](const MemInstr &op) {
            out << reg(op.reg) << ", " << op.offset_bytes << '(' << x_reg(op.base) << ')';
          },
          [&](const GatherInstr &op) {
            out << reg(op.dest) << ", (" << x_reg(op.base) << "), v" << unsigned(op.index_vec);
          },
          [&](const FillInstr &op) {
            out << reg(op.dest) << ", "
                << std::visit(Overloaded{[](ScalarRegister x) { return x_reg(x.index); },
                                         [](std::uint16_t bits) { return hex16(bits); }},
                              op.source);
          },
          [&](const CopyInstr &op) { out << reg(op.dest) << ", " << reg(op.src); },
          [&](const RowLaneInstr &op) {
            const auto idx =
                "[" +
                std::visit(Overloaded{[](ScalarRegister x) { return x_reg(x.index); },
                                      [](std::uint8_t index) { return std::to_string(index); }},
                           op.index) +
                "]";
            const bool insert = op.op == RowLaneOp::insert_row || op.op == RowLaneOp::insert_lane;
            out << reg(op.dest) << (insert ? idx : "") << ", " << source_name(op.src)
                << (insert ? "" : idx);
          },
          [&](const EbinInstr &op) {
            out << reg(op.dest) << ", " << reg(op.lhs) << ", " << source_name(op.rhs);
          },
          [&](const BcastInstr &op) {
            out << reg(op.dest) << ", " << reg(op.matrix) << ", " << reg(op.vector);
          },
          [&](const EunInstr &op) { out << reg(op.dest) << ", " << reg(op.src); },
          [&](const FmaInstr &op) {
            out << reg(op.dest) << ", " << reg(op.lhs) << ", " << reg(op.rhs) << ", "
                << reg(op.addend);
          },
          [&](const MaskInstr &op) {
            const char *fill = op.fill == 0            ? "+0.0"
                               : op.fill == 0x3f800000 ? "+1.0"
                               : op.fill == 0xbf800000 ? "-1.0"
                               : op.fill == 0x7f800000 ? "+inf"
                                                       : "-inf";
            out << reg(op.dest) << ", " << reg(op.src) << ", " << x_reg(op.bounds) << ", " << fill;
          },
          [&](const ReduceInstr &op) { out << reg(op.dest) << ", " << reg(op.src); },
          [&](const ArgmaxInstr &op) {
            out << reg(op.index_dest) << ", " << reg(op.value_dest) << ", " << reg(op.src);
          },
          [&](const MmaInstr &op) {
            out << reg(op.dest) << ", " << reg(op.lhs);
            if (op.lhs_row) out << '[' << unsigned(*op.lhs_row) << ']';
            out << ", " << reg(op.rhs);
          },
          [&](const DrainInstr &op) {
            out << reg(op.dest) << ", " << reg(op.src) << ", " << reg(op.row_scale) << ", "
                << reg(op.col_scale);
          },
          [&](const QuantInstr &op) {
            out << reg(op.dest) << ", " << reg(op.src) << ", " << reg(op.scale);
          }},
      instr);
  return out.str();
}

std::string config_instr(const NpuConfigInstr &instr) {
  std::ostringstream out;
  std::visit(Overloaded{[&](CfgSetiInstr op) {
                          const auto name = config_reg_name(op.reg_type);
                          out << name << ".seti " << name << unsigned(op.dest) << ", ";
                          if (op.reg_type == ConfigRegType::mc)
                            out << (op.immediate & 31) << ", " << (op.immediate >> 8);
                          else
                            out << op.immediate;
                        },
                        [&](CfgSetxInstr op) {
                          const auto name = config_reg_name(op.reg_type);
                          out << name << ".setx " << name << unsigned(op.dest) << ", "
                              << x_reg(op.a);
                          if (op.reg_type == ConfigRegType::mc) out << ", " << x_reg(op.b);
                        },
                        [&](CfgBindInstr op) {
                          out << (op.memory ? "bind.mem " : "bind.cfg ") << reg(op.first) << ", "
                              << (op.memory                           ? "md"
                                  : op.first.domain == NpuDomain::vec ? "vc"
                                                                      : "mc")
                              << unsigned(op.config_id);
                          if (op.last_offset) out << ", " << unsigned(op.last_offset);
                        }},
             instr);
  return out.str();
}
} // namespace

std::string disassemble(std::uint64_t pc, const std::optional<DecodedInstr> &decoded) {
  if (!decoded) return "illegal";
  return std::visit(Overloaded{[&](const ScalarInstr &op) { return scalar_instr(op, pc); },
                               [](const DecodedNpuInstr &op) { return npu_instr(op); },
                               [](const NpuConfigInstr &op) { return config_instr(op); },
                               [](SysInstr op) { return sys_instr(op); }},
                    *decoded);
}
} // namespace tile_npu::trace
