#include "difftest/difftest_abi.h"

#include "platform/bus.h"
#include "platform/ram.h"
#include "platform/serial.h"
#include "simulator.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <optional>
#include <span>
#include <sstream>

namespace {
using namespace tile_npu;

static_assert(NUM_SCALAR_REGS == 32 && NUM_LT == 32 && NUM_RT == 32 && NUM_ACC == 16 &&
              NUM_VEC == 32 && NUM_MATC == 4 && NUM_CONFIG_REGS == 8 && MATRIX_ELEMENTS == 1024 &&
              VECTOR_LANES == 32);
static_assert(static_cast<unsigned>(StepStatus::retired) == DIFFTEST_RETIRED &&
              static_cast<unsigned>(StepStatus::idle) == DIFFTEST_IDLE &&
              static_cast<unsigned>(StepStatus::done) == DIFFTEST_DONE &&
              static_cast<unsigned>(StepStatus::fault) == DIFFTEST_FAULT);

struct Reference {
  Ram memory;
  std::ostringstream output;
  std::size_t consumed = 0;
  SerialConsole serial{output};
  SystemBus bus{memory, {{&serial, SerialConsole::BASE, SerialConsole::SIZE}}};
  Simulator sim{bus};

  Reference(std::uint64_t base, std::size_t size, std::uint64_t entry) : memory(base, size) {
    sim.reset(entry);
  }
};

std::optional<Reference> reference;

Reference &instance() {
  if (!reference) {
    std::fputs("Tile-NPU DiffTest reference was used before initialization\n", stderr);
    std::abort();
  }
  return *reference;
}
} // namespace

extern "C" void difftest_init(int /*port*/) {
  constexpr std::uint64_t base = 0x80000000;
  reference.emplace(base, 128u << 20, base);
}

extern "C" void difftest_memcpy(std::uint64_t addr, void *buf, std::size_t size, bool to_ref) {
  if (!difftest_npu_memcpy(addr, buf, size, to_ref)) {
    std::fprintf(stderr, "Tile-NPU DiffTest memory copy out of range at 0x%llx (%zu bytes)\n",
                 static_cast<unsigned long long>(addr), size);
    std::abort();
  }
}

// gpr points to 32 uint64_t values; pc points to one uint64_t.
extern "C" void difftest_regcpy(std::uint64_t *gpr, std::uint64_t *pc, bool to_ref) {
  auto &state = instance().sim.state().scalar;
  if (to_ref) {
    for (std::size_t i = 0; i < tile_npu::NUM_SCALAR_REGS; ++i) {
      state.write_x(i, gpr[i]);
    }
    state.pc = *pc;
  } else {
    for (std::size_t i = 0; i < tile_npu::NUM_SCALAR_REGS; ++i) {
      gpr[i] = state.read_x(i);
    }
    *pc = state.pc;
  }
}

extern "C" void difftest_exec(std::uint64_t count) {
  auto &sim = instance().sim;
  for (std::uint64_t i = 0; i < count; ++i) {
    const auto result = sim.step();
    if (result.status != tile_npu::StepStatus::retired) {
      const auto name = tile_npu::result_name(result);
      std::fprintf(stderr, "Tile-NPU DiffTest reference stopped at 0x%llx (%.*s)\n",
                   static_cast<unsigned long long>(result.pc), static_cast<int>(name.size()),
                   name.data());
      std::abort();
    }
  }
}

extern "C" std::uint32_t difftest_npu_abi_version() { return TILE_NPU_DIFFTEST_ABI_VERSION; }

extern "C" bool difftest_npu_init(std::uint64_t base, std::size_t size, std::uint64_t entry_pc) {
  if (size == 0 || size - 1 > UINT64_MAX - base) return false;
  try {
    reference.emplace(base, size, entry_pc);
    return true;
  } catch (const std::exception &) {
    return false;
  }
}

extern "C" bool difftest_npu_memcpy(std::uint64_t addr, void *buf, std::size_t size, bool to_ref) {
  if (!reference || (!buf && size)) return false;
  auto &memory = reference->bus;
  if (!is_storage(memory.region(addr, size))) return false;
  auto bytes = std::span(static_cast<std::byte *>(buf), size);
  return to_ref ? memory.write(addr, bytes) : memory.read(addr, bytes);
}

extern "C" DifftestExecResult difftest_npu_step(std::uint64_t max_steps) {
  DifftestExecResult out{};
  if (!reference) {
    out.status = DIFFTEST_IDLE;
    return out;
  }
  auto &sim = reference->sim;
  tile_npu::StepResult result{.status = tile_npu::StepStatus::retired, .pc = sim.state().scalar.pc};
  while (out.retired < max_steps) {
    result = sim.step();
    if (result.status != tile_npu::StepStatus::retired) break;
    ++out.retired;
  }
  out.status = static_cast<std::uint32_t>(result.status);
  out.error_flag = result.error ? static_cast<std::uint32_t>(*result.error) : 0;
  out.pc = result.pc;
  out.instr = result.instr.value_or(0);
  out.has_instr = result.instr.has_value();
  out.fault_addr = result.fault_address.value_or(0);
  out.has_fault_addr = result.fault_address.has_value();
  return out;
}

extern "C" void difftest_npu_get_scalar(std::uint64_t gpr[32], std::uint64_t *pc,
                                        DifftestHostStatus *host) {
  difftest_regcpy(gpr, pc, false);
  const auto &h = instance().sim.state().host;
  *host = {.status = static_cast<std::uint32_t>(h.status),
           .err_flags = h.err_flags,
           .err_pc = h.err_pc.value_or(0),
           .err_addr = h.err_addr.value_or(0),
           .has_err_pc = h.err_pc.has_value(),
           .has_err_addr = h.err_addr.has_value(),
           .reserved = {}};
}

extern "C" void difftest_npu_get_npu_state(DifftestNpuState *out) {
  const auto &state = instance().sim.state();
  const auto copy_domain = [](const auto &regs, auto &data, auto &bindings) {
    for (std::size_t i = 0; i < regs.size(); ++i) {
      std::ranges::copy(regs[i].data, data[i]);
      bindings[i] = {regs[i].binding.cfg_id, regs[i].binding.md_id};
    }
  };
  copy_domain(state.lt, out->lt, out->lt_binding);
  copy_domain(state.rt, out->rt, out->rt_binding);
  copy_domain(state.a, out->acc, out->acc_binding);
  copy_domain(state.v, out->vec, out->vec_binding);
  for (std::size_t i = 0; i < state.c.size(); ++i) {
    const auto &src = state.c[i];
    auto &dest = out->matc[i];
    std::ranges::copy(src.data, dest.data);
    dest.max_row = src.bounds.max_row;
    dest.max_col = src.bounds.max_col;
    dest.valid = src.valid;
    dest.reserved = 0;
  }
  for (std::size_t i = 0; i < state.mc.size(); ++i) {
    out->mc[i] = {state.mc[i].max_row, state.mc[i].max_col};
    out->vc[i] = {state.vc[i].max_idx};
    out->md[i] = {state.md[i].stride_bytes};
  }
}

extern "C" std::size_t difftest_npu_take_serial(char *buf, std::size_t capacity) {
  auto &ref = instance();
  const auto pending = ref.output.view().substr(ref.consumed);
  if (!buf) return pending.size();
  const auto count = pending.copy(buf, capacity);
  ref.consumed += count;
  if (count == pending.size()) {
    ref.output.str({});
    ref.consumed = 0;
  }
  return count;
}
