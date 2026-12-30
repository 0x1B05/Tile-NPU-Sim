#include "monitor/monitor.h"

#include "monitor/parse.h"
#ifdef CONFIG_SDB
#include "monitor/sdb.h"
#endif
#include "platform/bus.h"
#include "platform/ram.h"
#include "platform/serial.h"
#ifdef CONFIG_ITRACE
#include "trace/itrace/itrace_writer.h"
#endif
#ifdef CONFIG_MTRACE
#include "trace/mtrace/mtrace_writer.h"
#endif

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace tile_npu::monitor {
namespace {

constexpr std::size_t MIB = 1024 * 1024;

bool load_image(const Image &image, AddressSpace &memory) {
  std::ifstream input(image.path, std::ios::binary | std::ios::ate);
  if (!input) {
    std::cerr << "cannot open image: " << image.path << '\n';
    return false;
  }
  const auto end = input.tellg();
  if (end <= 0) {
    std::cerr << "invalid image size: " << image.path << '\n';
    return false;
  }
  std::vector<std::byte> bytes(static_cast<std::size_t>(end));
  input.seekg(0);
  if (!input.read(reinterpret_cast<char *>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()))) {
    std::cerr << "cannot read image: " << image.path << '\n';
    return false;
  }
  if (!is_storage(memory.region(image.address, bytes.size())) ||
      !memory.write(image.address, bytes)) {
    std::cerr << "cannot load image at " << hex64(image.address) << ": " << image.path << '\n';
    return false;
  }
  return true;
}

#ifdef CONFIG_TRACE
std::string trace_path(const Options &options, const char *filename) {
  if (!options.trace_dir.empty()) {
    return (std::filesystem::path(options.trace_dir) / filename).string();
  }
  if (options.images.empty()) return filename;
  const std::filesystem::path image(options.images.front().path);
  return (image.parent_path() / filename).string();
}
#endif

#ifdef CONFIG_ITRACE
std::string itrace_path(const Options &options) { return trace_path(options, "itrace.log"); }
#endif

#ifdef CONFIG_MTRACE
std::string mtrace_path(const Options &options) { return trace_path(options, "mtrace.mtrb"); }
#endif

#ifdef CONFIG_TRACE
bool ensure_trace_dir(const Options &options) {
  if (options.trace_dir.empty()) return true;
  std::error_code error;
  std::filesystem::create_directories(options.trace_dir, error);
  if (error || !std::filesystem::is_directory(options.trace_dir)) {
    std::cerr << "cannot create trace directory: " << options.trace_dir << '\n';
    return false;
  }
  return true;
}
#endif

bool write_dump(const AddressSpace &memory, const DumpRange &range) {
  if (!is_storage(memory.region(range.address, range.size))) return false;
  std::vector<std::byte> bytes(range.size);
  if (!memory.read(range.address, std::span<std::byte>(bytes))) return false;
  std::ofstream out(range.path, std::ios::binary);
  if (!out) return false;
  out.write(reinterpret_cast<const char *>(bytes.data()),
            static_cast<std::streamsize>(bytes.size()));
  return out.good();
}

} // namespace

std::string halt_message(const StepResult &result, const HostStatus &host) {
  std::ostringstream out;
  out << result_name(result) << " at pc=" << hex64(result.pc);
  if (result.instr) {
    out << " instruction=" << hex32(*result.instr);
  }
  if (result.fault_address) {
    out << " address=" << hex64(*result.fault_address);
  }
  if (host.status == RunStatus::fault)
    out << " err_flags=" << hex32(host.err_flags) << " err_pc=" << hex64(host.err_pc.value_or(0))
        << " err_addr=" << hex64(host.err_addr.value_or(0));
  return out.str();
}

bool parse_image(std::string_view arg, Image &image) {
  const auto at = arg.find('@');
  image.path = std::string(arg.substr(0, at));
  image.address = MEMORY_BASE;
  if (at == std::string_view::npos) return true;
  return parse_u64(arg.substr(at + 1), image.address);
}

bool parse_dump_range(std::string_view arg, DumpRange &range) {
  const auto at = arg.rfind('@');
  if (at == std::string_view::npos) return false;
  const auto colon = arg.find(':', at + 1);
  if (colon == std::string_view::npos) return false;
  std::uint64_t size = 0;
  if (!parse_u64(arg.substr(at + 1, colon - at - 1), range.address) ||
      !parse_u64(arg.substr(colon + 1), size) || size > std::numeric_limits<std::size_t>::max()) {
    return false;
  }
  range.path = std::string(arg.substr(0, at));
  range.size = static_cast<std::size_t>(size);
  return !range.path.empty() && range.size != 0;
}

std::optional<StepResult> npu_exec(Simulator &sim, std::uint64_t step_limit) {
  for (std::uint64_t steps = 0; steps < step_limit; ++steps) {
    const auto result = sim.step();
    if (result.status != StepStatus::retired) return result;
  }
  return std::nullopt;
}

int run_images(const Options &options) {
  if (options.memory_mib == 0 ||
      options.memory_mib > std::numeric_limits<std::size_t>::max() / MIB) {
    std::cerr << "invalid memory size\n";
    return 1;
  }
  Ram ram(MEMORY_BASE, options.memory_mib * MIB);
  SerialConsole serial(std::cout);
  SystemBus bus(ram, {{&serial, SerialConsole::BASE, SerialConsole::SIZE}});
  for (const auto &image : options.images) {
    if (!load_image(image, bus)) return 1;
  }
#ifdef CONFIG_TRACE
  bool tracing = false;
#ifdef CONFIG_ITRACE
  tracing = tracing || options.itrace;
#endif
#ifdef CONFIG_MTRACE
  tracing = tracing || options.mtrace;
#endif
  if (tracing && !ensure_trace_dir(options)) return 1;
#endif
#ifdef CONFIG_ITRACE
  std::ofstream itrace_log;
  std::optional<tile_npu::trace::ItraceWriter> itrace_writer;
  if (options.itrace) {
    const auto path = itrace_path(options);
    itrace_log.open(path, std::ios::out | std::ios::trunc);
    if (!itrace_log) {
      std::cerr << "cannot open itrace log: " << path << '\n';
      return 1;
    }
    itrace_writer.emplace(itrace_log, options.trace_flush_line);
  }
#endif
#ifdef CONFIG_MTRACE
  std::ofstream mtrace_log;
  std::optional<tile_npu::trace::BinaryMtraceWriter> mtrace_writer;
  if (options.mtrace) {
    const auto path = mtrace_path(options);
    mtrace_log.open(path, std::ios::out | std::ios::trunc | std::ios::binary);
    if (!mtrace_log) {
      std::cerr << "cannot open mtrace log: " << path << '\n';
      return 1;
    }
    mtrace_writer.emplace(mtrace_log, options.trace_flush_line);
    mtrace_writer->write_header();
  }
#endif
  Simulator sim(bus);
#ifdef CONFIG_ITRACE
  if (itrace_writer) {
    sim.set_itrace_callback(std::ref(*itrace_writer));
  }
#endif
#ifdef CONFIG_MTRACE
  if (mtrace_writer) {
    sim.set_mtrace_callback(
        [&mtrace_writer](const tile_npu::TraceEvent &event) { (*mtrace_writer)(event); });
  }
#endif
  sim.reset(MEMORY_BASE);
#ifdef CONFIG_ITRACE
  if (itrace_writer) sim.set_itrace_pc_window(options.trace_pc_start, options.trace_pc_end);
#endif
#ifdef CONFIG_MTRACE
  if (mtrace_writer) sim.set_mtrace_pc_window(options.trace_pc_start, options.trace_pc_end);
#endif

#ifdef CONFIG_SDB
  if (options.interactive) {
    std::cout << "tile-npu monitor: entry " << hex64(MEMORY_BASE) << ", type 'help'\n";
    for (const auto &image : options.images) {
      std::cout << "  loaded " << image.path << " at " << hex64(image.address) << '\n';
    }
    sdb_loop(sim, bus);
    return 0;
  }
#endif

  const auto halt_result = npu_exec(sim, options.step_limit);
  // Make normal stop/error paths visible even when a writer is in batch mode.
#ifdef CONFIG_ITRACE
  if (itrace_writer) itrace_writer->flush();
#endif
#ifdef CONFIG_MTRACE
  if (mtrace_writer) {
    mtrace_writer->finish();
    mtrace_writer->flush();
  }
#endif
  if (options.dump_range && !write_dump(bus, *options.dump_range)) {
    std::cerr << "cannot dump memory range to " << options.dump_range->path << '\n';
    return 1;
  }
  if (!halt_result) {
    std::cerr << "step limit reached\n";
    return 1;
  }
  if (halt_result->status == StepStatus::done) return 0;
  if (halt_result->error == ErrorFlag::ebreak_stop) {
    const auto exit_code = sim.state().scalar.read_x(EXIT_CODE_REG);
    if (exit_code != 0) {
      std::cerr << "guest exited with a0=" << exit_code << '\n';
    }
    return exit_code <= 255 ? static_cast<int>(exit_code) : 1;
  }
  std::cerr << halt_message(*halt_result, sim.state().host) << '\n';
  return 1;
}

} // namespace tile_npu::monitor
