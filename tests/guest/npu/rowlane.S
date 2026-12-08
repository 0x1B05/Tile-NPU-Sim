    .include "npu.inc"
    .text
    .globl _start
_start:
    li t0, 0x12345678
    li t1, 7
    VINSERT 1, X_T0, X_T1, 1
    VBROADCAST 1, 1, 7
    AINSERT_ROW 1, 1, 3
    li t1, 3
    AEXTRACT_ROW 2, 1, X_T1, 1
    KERNEL_END
