    .include "npu.inc"
    .text
    .globl _start
_start:
    MC_SETI 1, 1, 1
    VC_SETI 1, 1
    BIND_CFG LT, 31, 1
    BIND_CFG RT, 31, 1
    BIND_CFG VEC, 0, 1, 1
    MD_SETI 2, 4
    BIND_MEM LT, 31, 2
    BIND_MEM RT, 31, 2
    la t0, words
    RTLOAD_T 31, X_T0
    li t1, 1
    VINSERT 0, X_T1, 0
    VINSERT 0, X_ZERO, 1
    LTLOAD_GATHER 31, X_T0, 0
    VLOAD_GATHER 0, X_T0, 0
    la t0, scratch
    LTSTORE_T 31, X_T0, 32
    VSTORE 0, X_T0, 4
    FENCE_MEM
    lw a1, 4(t0)
    lbu a2, 33(t0)
    KERNEL_END

    .balign 4
words:
    .word 0x04030201, 0x08070605
scratch:
    .zero 64
