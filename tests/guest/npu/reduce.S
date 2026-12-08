    .include "npu.inc"
    .text
    .globl _start
_start:
    VFILL 0, 0xbf80
    li t0, 0x40000000
    VINSERT 0, X_T0, 31
    VREDUCE_ARGMAX 1, 2, 0
    AFILL 0, 0xbf80
    AREDUCE 0, 3, 0
    AREDUCE 1, 4, 0
    AREDUCE 2, 5, 0
    AREDUCE 4, 6, 0
    KERNEL_END
