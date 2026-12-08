    .include "npu.inc"
    .text
    .globl _start
_start:
    AFILL 0, 0x4000
    VFILL 0, 0x4040
    ABCAST 0, 0, 1, 0, 0
    ABCAST 2, 1, 2, 1, 0
    KERNEL_END
