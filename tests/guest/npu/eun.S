    .include "npu.inc"
    .text
    .globl _start
_start:
    VFILL 0, 0xc080
    VNEG 1, 0
    VRSQRT 1, 1
    VABS 0, 0
    VRCP 2, 0
    VEXP2 3, 0
    KERNEL_END
