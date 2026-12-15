#pragma once

// Keep Tile-NPU-Sim/include/tile_npu/difftest_abi.h and
// Tile-NPU-Uarch/src/difftest/difftest_abi.hpp in sync.

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum { TILE_NPU_DIFFTEST_ABI_VERSION = 1 };

enum { DIFFTEST_RETIRED = 0, DIFFTEST_IDLE = 1, DIFFTEST_DONE = 2, DIFFTEST_FAULT = 3 };

// The terminal step is excluded from retired. Error fields use the ISA ERR_FLAGS bits.
typedef struct {
  uint64_t retired;
  uint64_t pc;
  uint64_t fault_addr;
  uint32_t status;
  uint32_t error_flag;
  uint32_t instr;
  uint8_t has_instr;
  uint8_t has_fault_addr;
  uint8_t reserved[2];
} DifftestExecResult;

// STATUS values: idle=0, running=1, done=2, fault=3. Address zero is valid.
typedef struct {
  uint32_t status;
  uint32_t err_flags;
  uint64_t err_pc;
  uint64_t err_addr;
  uint8_t has_err_pc;
  uint8_t has_err_addr;
  uint8_t reserved[6];
} DifftestHostStatus;

typedef struct {
  uint8_t cfg_id, md_id;
} DifftestBinding;

typedef struct {
  uint8_t max_row, max_col;
} DifftestMatrixConfig;

typedef struct {
  uint8_t max_idx;
} DifftestVectorConfig;

typedef struct {
  uint32_t stride_bytes;
} DifftestMemoryDescriptor;

typedef struct {
  uint32_t data[1024];
  uint8_t max_row, max_col, valid, reserved;
} DifftestMatC;

// All elements are raw architectural bits, including inactive rows and lanes.
typedef struct {
  uint8_t lt[32][1024];
  uint8_t rt[32][1024];
  uint32_t acc[16][1024];
  uint32_t vec[32][32];
  DifftestMatC matc[4];
  DifftestMatrixConfig mc[8];
  DifftestVectorConfig vc[8];
  DifftestMemoryDescriptor md[8];
  DifftestBinding lt_binding[32], rt_binding[32], acc_binding[16], vec_binding[32];
} DifftestNpuState;

// Legacy scalar interface.
void difftest_init(int port);
void difftest_memcpy(uint64_t addr, void *buf, size_t size, bool to_ref);
void difftest_regcpy(uint64_t *gpr, uint64_t *pc, bool to_ref);
void difftest_exec(uint64_t count);

uint32_t difftest_npu_abi_version(void);
// Initialize one reference before stepping, copying memory or reading snapshots.
bool difftest_npu_init(uint64_t ram_base, size_t ram_size, uint64_t entry_pc);
bool difftest_npu_memcpy(uint64_t addr, void *buf, size_t size, bool to_ref);
DifftestExecResult difftest_npu_step(uint64_t max_steps);
void difftest_npu_get_scalar(uint64_t gpr[32], uint64_t *pc, DifftestHostStatus *host);
void difftest_npu_get_npu_state(DifftestNpuState *out);
// A null buffer queries the pending size without consuming bytes.
size_t difftest_npu_take_serial(char *buf, size_t capacity);

#ifdef __cplusplus
}
static_assert(sizeof(DifftestExecResult) == 40 && sizeof(DifftestHostStatus) == 32);
static_assert(sizeof(DifftestMatC) == 4100 && sizeof(DifftestNpuState) == 151848);
static_assert(offsetof(DifftestNpuState, matc) == 135168);
#endif
