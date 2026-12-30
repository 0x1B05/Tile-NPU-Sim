# Publish zeroed tensor buffers to the NPU one cache block at a time.
    .include "npu.inc"

    .section .text.crt0, "ax", @progbits
    .globl _start
    # STACK_TOP from include/qwen3.h (assembler cannot include the C header)
    .equ    STACK_TOP, 0xC0000000
_start:
    la      t0, __bss_start
    la      t1, __bss_end
1:  bgeu    t0, t1, 2f
    sd      zero, 0(t0)
    sd      zero, 8(t0)
    sd      zero, 16(t0)
    sd      zero, 24(t0)
    CBO_FLUSH X_T0
    addi    t0, t0, 32
    j       1b
2:  li      sp, STACK_TOP
    call    main
    bnez    a0, 3f
    KERNEL_END                  # Publish the snapshot to the host.
3:
    ebreak
