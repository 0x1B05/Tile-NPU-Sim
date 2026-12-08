    .include "npu.inc"
    .text
    .globl _start
_start:
    AFILL 2, 0xc0a0
    VFILL 1, 0x4000
    AQUANT 4, 2, 1
    LTDEQUANT 3, 4, 1
    KERNEL_END
