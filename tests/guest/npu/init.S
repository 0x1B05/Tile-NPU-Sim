    .include "npu.inc"
    .text
    .globl _start
_start:
    VC_SETI 1, 2
    BIND_CFG VEC, 30, 1, 1
    VFILL 30, 0x7f81
    VCOPY 31, 30
    li t0, -1
    AFILLX 15, X_T0
    ACOPY 0, 15
    KERNEL_END
