#include "trace/itrace/itrace_writer.h"

#include "trace/itrace/disasm.h"
#include "utils/format.h"

static_assert(TRACE_FLUSH_RECORDS > 0, "TRACE_FLUSH_RECORDS must be positive");

namespace tile_npu::trace {

ItraceWriter::~ItraceWriter() { out_.flush(); }

void ItraceWriter::operator()(const StepResult &result,
                              const std::optional<DecodedInstr> &decoded) {
  out_ << "[ITRACE] " << hex64(result.pc) << ": " << hex32(*result.instr) << "  "
       << disassemble(result.pc, decoded);
  if (result.status != StepStatus::retired) {
    out_ << "  ; " << result_name(result);
  }
  out_ << '\n';
  if (flush_each_line_) {
    out_.flush();
  } else if ((++records_ % TRACE_FLUSH_RECORDS) == 0) {
    out_.flush();
  }
}

} // namespace tile_npu::trace
