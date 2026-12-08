    .include "npu.inc"
    .text
    .globl _start
_start:
    AFILL 0, 0x4000
    li t0, -1
    AMASK_TRIL 1, 0, X_T0, 4
    li t0, 1
    VFILL 0, 0x3f80
    VMASK_TAIL 0, 0, X_T0, 3
    KERNEL_END
