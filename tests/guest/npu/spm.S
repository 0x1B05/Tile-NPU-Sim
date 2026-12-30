    .include "npu.inc"
    .text
    .globl _start
_start:
    # Gather two scalar words in reverse order, then store at the end of SPM.
    li t0, SPM_BASE
    li t1, SPM_BASE + SPM_SIZE - 8
    li t2, 0x11223344
    sw t2, 0(t0)
    li t2, 0x89abcdef
    sw t2, 4(t0)
    VC_SETI 1, 1
    BIND_CFG VEC, 0, 1, 2
    li t2, 1
    VINSERT 1, X_T2, 0
    VINSERT 1, X_ZERO, 1
    VLOAD_GATHER 0, X_T0, 1
    MARK_SPM X_A0
    VSTORE 0, X_T1
    MARK_SPM X_ZERO
    MARK_SPM X_A1

    # Reuse the source after ticket 1, consume the destination after ticket 3.
    WAIT_SPM X_ZERO
    WAIT_SPM X_A0
    sd zero, 0(t0)
    WAIT_SPM X_A1
    lwu a2, 0(t1)
    lwu a3, 4(t1)

    # Exchange the same two words through separate main-memory cache blocks.
    la t3, scratch
    addi t4, t3, 32
    sw a2, 0(t3)
    sw a3, 4(t3)
    CBO_CLEAN X_T3
    VLOAD 2, X_T3
    sd zero, 0(t4)
    CBO_FLUSH X_T4
    VSTORE 2, X_T4
    FENCE_MEM
    CBO_INVAL X_T4
    ld a4, 0(t4)
    KERNEL_END

    .balign 32
scratch:
    .zero 64
