    .include "npu.inc"
    .text
    .globl _start
_start:
    VFILL 0, 0x4000
    VFILL 1, 0x4040
    VFMADD 2, 0, 1, 1
    li t1, 0x3f800000
    VSUBX 2, 2, X_T1
    KERNEL_END
