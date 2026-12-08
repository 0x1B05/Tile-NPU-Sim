    .include "npu.inc"
    .text
    .globl _start
_start:
    MC_SETI 1, 0, 1
    BIND_CFG LT, 0, 1
    BIND_CFG RT, 0, 1
    la t0, inputs
    LTLOAD 0, X_T0
    RTLOAD 0, X_T0, 32
    MMA_NT_ZERO 2, 0, 0
    MMA_NT_ACC 2, 0, 0
    VMMA_NT_ZERO 3, 0, 0, 0
    VMMA_NT_ACC 3, 0, 0, 0
    VC_SETI 1, 0
    MC_SETI 2, 0, 0
    BIND_CFG ACC, 0, 2
    BIND_CFG VEC, 0, 1, 2
    VFILL 0, 0x3f80
    VDRAIN 2, 3, 0, 0
    ADRAIN 0, 2, 0, 0
    ADRAIN 0, 2, 0, 0, 1
    KERNEL_END

    .balign 4
inputs:
    .byte -2, 3
    .zero 30
    .byte 2, 4
