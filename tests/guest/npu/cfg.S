    .include "npu.inc"
    .text
    .globl _start
_start:
    li t0, -1
    MC_SETX 0, X_T0, X_T0
    MD_SETX 0, X_T0
    MC_SETI 7, 1, 2
    VC_SETI 7, 1
    li t0, 65536
    MD_SETX 7, X_T0
    BIND_CFG LT, 30, 7, 1
    BIND_CFG RT, 31, 7
    BIND_CFG ACC, 15, 7
    BIND_CFG VEC, 30, 7, 1
    BIND_MEM RT, 31, 7
    KERNEL_END
