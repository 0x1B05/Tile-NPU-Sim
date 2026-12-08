    .include "npu.inc"
    .text
    .globl _start
_start:
    FENCE_MEM
    FENCE_ALL
    li a0, 256
    KERNEL_END
