# Tile-NPU functional simulator

A functional simulator for the [Tile-NPU ISA](https://github.com/0x1B05/Tile-NPU-ISA): a single-hart, in-order model that executes 32-bit RV64IM, Zifencei and Zicbom scalar instructions together with Tile-NPU ISA v1.0. LT and RT hold signed byte matrices, Acc and Vec hold 32-bit elements, and MMA accumulates into four i32 MatC registers. MC/VC shape slots and MD stride slots are shared through per-register bindings. Slot zero supplies full shapes and contiguous strides.

## Build and test

```sh
xmake                    # build the sim binary
xmake test               # host unit tests only (no cross toolchain)
xmake f --menu           # grouped menu configuration
xmake f --sdb=y          # optional interactive sdb build
xmake f --native=y       # optional host-specific -march=native code generation
```

Project options are grouped in `xmake f --menu` under `Build`, `Debug`, and `Guests`.

`sim` is the default binary target. Its internal static library, `sim_core`, is not a public build target; the host tests link it directly. SDB is off by default and only changes the `sim` build.

Integration suites are driven by `tests/run.py`:

```sh
python3 tests/run.py guest --build       # guest images + sim_guest_tests
python3 tests/run.py riscv-tests --build # official rv64ui/rv64um suite
python3 tests/run.py qwen3 --build       # tiny Qwen3 regression
python3 tests/run.py all --build
```

## Running programs

`sim` loads a flat binary at `0x80000000` into 1 GiB of RAM and starts execution there. `kernel.end` sets DONE and exits successfully. At `ebreak` the runner reads `a0`: values 0–255 become process exit codes and larger values return 1, with the full nonzero value printed. Other faults print the sticky error flags and the first reported PC and data address. A 16550-lite serial console is MMIO-mapped at `0x10000000`: storing a byte prints it on the host, and the status register always reads ready.

`--itrace` writes each fetched instruction as `[ITRACE] pc: encoding  disassembly` to `itrace.log`; `--mtrace` writes the data path to `mtrace.mtrb`. Both default to the first image's directory; `--trace-dir DIR` writes them under DIR instead. `--trace=itrace|mtrace|all` is the combined runtime selector when both backends are compiled, while `--itrace` and `--mtrace` remain shortcuts. `--trace-start ADDR` and `--trace-end ADDR` restrict tracing to PCs `[pc_start, pc_end)`; addresses accept hex or decimal, the default start is 0, and end 0 means unlimited. Build the simulator with `xmake f --trace=itrace|mtrace|all` to compile the corresponding backends; guest serial output stays on stdout.

Each MTRACE event is a `move` (memory/register transfer) or `compute` (NPU arithmetic) with per-endpoint byte counts, effective shapes, and a `linear`/`block` memory pattern. The binary file uses the versioned MTRB format documented in `src/trace/mtrace/FORMAT.md`; opcode and part strings are dictionary-coded, while instruction/PC/address fields use deltas and varints. `scripts/mtrace/analyze.py` prints summaries or per-op tables and supports filtering. Scalar ALU, scalar registers, configuration writes, and instruction fetch are currently out of scope. `--trace-flush=batch` (default) flushes the trace writer every `trace_flush_records` records (set with `xmake f --trace_flush_records=N`, default 4096), bounding loss on a hard abort; `--trace-flush=line` flushes each record for crash-adjacent debugging.

```sh
xmake run sim path/to/program.bin [data.bin@0xADDR ...]
```

Additional `path@0xADDR` images are loaded into the same memory before execution. `-m, --memory MiB` sets the RAM size and `-s, --steps N` caps the number of retired instructions (-1 for unlimited). The interactive `-i, --interactive` option is available only when SDB is enabled at build time:

```sh
xmake f --sdb=y
xmake
xmake run sim -i path/to/program.bin
```

```
(sdb) si 3        # step 3 instructions; an empty line repeats the previous command
(sdb) info r      # pc and scalar registers
(sdb) info cfg    # MC/VC/MD pools and the effective md0 strides
(sdb) info bind   # data register bindings
(sdb) info c 2    # MatC valid bit, bounds, and raw elements (also lt/rt/a/v INDEX)
(sdb) info host   # STATUS, ERR_FLAGS, ERR_PC and ERR_ADDR
(sdb) x 4 0x80010000
(sdb) c           # continue until the program stops
```

The runner is always built as `sim`; the internal core library is only a dependency.

## Shared memory and visibility

The simulator's `SystemBus` maps a 16 KiB shared scratchpad (SPM) at
`0x40000000..0x40003fff` in addition to RAM. The scalar and NPU units
access the same RAM and SPM directly. Only RAM is executable. Each NPU
transfer, including a transpose or gather, must stay within RAM or within
SPM. Mixed transfers, MMIO and unmapped addresses fault before changing
memory or registers.

Scalar writes to SPM are visible to subsequent NPU reads. Before reading an
NPU result or reusing its source, issue `mark.spm xD` after the transfer and
`wait.spm xD` before the conflicting scalar access. Tickets start at 1 on
each launch. A mark to x0 still allocates a ticket; waiting for zero is a
no-op and waiting for a future ticket raises `CFG_USAGE_ERR`. This functional
model finishes each transfer in its instruction step, so marks complete
immediately. It does not model queue latency or detect missing waits.

The simulator and DiffTest reference do not model a data cache. `cbo.clean`,
`cbo.flush` and `cbo.inval` validate the byte address in `rs1` without an
alignment requirement. Unmapped addresses and addresses outside the 48-bit
physical address space raise `SCALAR_MEM_FAULT`. On mapped addresses these
instructions retire without touching memory or devices.

The simulator cannot detect missing cache maintenance. On hardware with a
noncoherent scalar data cache, NPU fences and SPM tickets do not maintain
that cache. Use the following sequences when sharing RAM:

| RAM handoff | Software sequence |
| --- | --- |
| Scalar store → NPU load | `cbo.clean` or `cbo.flush` each modified block before the NPU load. |
| NPU store → scalar access | Flush any dirty overlapping blocks before the store. After it, use `fence.mem` or `fence.all`, then `cbo.inval` each block. |
| NPU load → scalar overwrite | Use `fence.mem` or `fence.all` before reusing the source. |

Images and `--dump-range` can target RAM or SPM. To run the guest that
exchanges data through both regions:

```bash
xmake build sim guest_images
xmake run sim build/guest/spm.bin
```

## DiffTest reference

On Linux, `xmake build difftest_ref` builds `build/difftest/libtile_npu_difftest.so`
from `sim_core`. Pass the library to `Tile-NPU-Core` with `--diff` to compare its
scalar registers and next PC against the functional simulator at each ordinary
instruction retirement. The reference exports `difftest_regcpy(gpr, pc, to_ref)`,
where `gpr` points to 32 `uint64_t` registers and `pc` points to one `uint64_t`.

The other scalar entry points are `difftest_init(port)`, `difftest_memcpy(addr, buf, size, to_ref)`, and `difftest_exec(count)`. This matches the retirement interface in Tile-NPU-Core at `e51d27f`. The reference executes NPU configuration and bindings from the instruction stream.

The same library exposes the versioned `difftest_npu_*` C ABI in
`src/difftest/difftest_abi.h`. Tile-NPU-Uarch uses it to initialize RAM and
the entry PC, step to a quiescent point, and read scalar, host and NPU state.
`difftest_npu_step` counts only retired instructions. It reports `kernel.end`
as `DIFFTEST_DONE` and faults as `DIFFTEST_FAULT`. Serial output stays in the
reference until the caller consumes it with `difftest_npu_take_serial`.
`difftest_npu_memcpy` accepts RAM and SPM ranges and excludes MMIO. Tickets
returned by `mark.spm` are visible through the ordinary scalar register snapshot.

## Guest tests

Guest images use `-march=rv64im_zifencei -mabi=lp64`. The default cross-toolchain prefix is `riscv64-linux-gnu-`; override it with `xmake f --riscv_cross=<prefix>`. `xmake build guest_images` builds the C and assembly programs under `tests/guest/` into flat binaries. `python3 tests/run.py guest --build` also builds `sim_guest_tests` and runs the in-process guest checks and the self-checking images under `rv64im/`. Use `--filter` to select a test or image by name.

## riscv-tests conformance

The official [riscv-tests](https://github.com/riscv-software-src/riscv-tests) suite (rv64ui + rv64um) is available as an opt-in check:

```sh
scripts/fetch_riscv_tests.sh      # clone the pinned commit into external/
python3 tests/run.py riscv-tests --build
```

The suite is assembled against a minimal custom env (`tests/guest/riscv-tests-env/riscv_test.h`) that reports pass/fail through the runner's `ebreak`/`a0` convention. `fence_i` is included; `ma_data` is excluded because trap delivery is not modeled. The runner executes the generated images through `sim`; missing external sources or images are reported by the runner instead of affecting `xmake f`.

## Qwen3 inference guest

`apps/qwen3/` runs Qwen3-0.6B inference on the simulator as a bare-metal guest with NPU kernels in `kernels.S`:

```sh
xmake build qwen3_app        # build/apps/qwen3/qwen3.bin
```

Decode uses VMMA on resident LT activation tiles and streamed RT weights. Prefill processes up to four output blocks per group using c0..c3. Both accumulate across the full K dimension before applying row and column scales with DRAIN.

Running it needs a converted model blob and a Q3P prompt image. Fetch the pinned weights and tokenizer into `external/qwen3/`, then convert the model to the flat q8s32 Q3B blob (per-row symmetric int8 weights, f32 scales, 32x32 tiled weights):

```sh
scripts/qwen3/fetch_model.sh   # set HF_BASE=... for another mirror
python3 scripts/qwen3/convert.py real external/qwen3 build/apps/qwen3/model.q3b
```

`--max-pos N` caps positions; conversion needs python3 with numpy. Run `scripts/qwen3/convert.py --help` for all options; `--verbose` reports per-tensor quantization errors and `--quiet` suppresses progress. The embedding table is q8s32 with one scale per vocabulary row and is stored as `[V/32][D/32][32][32]` tiles in `[V][D]` order; the guest loads up to 32 D-blocks per LT register and iterates for wider embeddings. Tokenize a prompt into a Q3P image and load it with the model; the two images must land at the addresses the guest is linked against (`BLOB_BASE` in `apps/qwen3/include/q3b.h`, `PROMPT_BASE` in `apps/qwen3/include/q3p.h`):

```sh
python3 scripts/qwen3/tokenize_prompt.py "你好" --out build/apps/qwen3/prompt.bin
./build/linux/x86_64/release/sim \
    build/apps/qwen3/qwen3.bin \
    build/apps/qwen3/model.q3b@0x81000000 \
    build/apps/qwen3/prompt.bin@0x80F00000
```

The same flow is available through the app runner, which tokenizes the prompt, writes `build/apps/qwen3/prompt.bin`, invokes `sim`, and decodes the generated token ids into text:

```sh
xmake build qwen3_run
xmake run qwen3_run "你好"
```

The app prints the prompt tokens and generated token ids over the serial console and stops after 32 new tokens or an EOS. The normal app contains no test instrumentation; the tiny regression uses a separate snapshot build.

Measure prefill, TTFT, and decode time from the serial stream:

```sh
xmake build qwen3_app
python3 scripts/qwen3/bench.py "你好" \
    --sim-run build/linux/x86_64/release/sim \
    --app build/apps/qwen3/qwen3.bin \
    --runs 3
```

`bench.py` reports load, prefill, end-to-end TTFT, compute-only TTFT, decode time, ms/token, and tokens/s. It timestamps the serial bytes directly, so it does not need simulator instrumentation. Use `--prompt-image` for an existing Q3P image and `--json` to save per-run metrics.

A fixed-seed random tiny model exercises the same path without any download, and the opt-in regression wraps the whole chain — convert, guest forward under `sim`, then compare against the numpy reference `ref.py` (snapshot records compared with the numpy reference, generated tokens exact):

```sh
python3 tests/run.py qwen3 --build
```

The runner builds `qwen3_snapshot_app`, generates the tiny model/prompt/reference, runs it under `sim`, and compares the snapshot records and generated tokens against the NumPy reference. It reports a clear error when `sim`, Python, or NumPy is unavailable.
