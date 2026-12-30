# Qwen3 RV64IM + Tile-NPU ISA v1 kernels. Shape and stride bindings default
# to slot zero at call boundaries. Kernels restore any bindings they borrow.
    .include "npu.inc"
    .text

    .globl qwen3_wait_spm
qwen3_wait_spm:
    MARK_SPM X_T0
    WAIT_SPM X_T0
    ret

# Snapshot sources are NPU-owned tensors. Drop any lines from earlier probes.
    .globl qwen3_readback
qwen3_readback:
    FENCE_MEM
    add a1, a0, a1
    andi a0, a0, -32
1:  bgeu a0, a1, 2f
    CBO_INVAL X_A0
    addi a0, a0, 32
    j 1b
2:  ret

# Copy a KV head (32, 64 or 128 elements) without passing through the scalar cache.
    .globl qwen3_copy_head
qwen3_copy_head:
1:  VLOAD 0, X_A1
    VSTORE 0, X_A0
    addi a1, a1, 128
    addi a0, a0, 128
    addi a2, a2, -32
    bnez a2, 1b
    ret

# Quantize the zero-padded input (up to three 32x32 tiles). lt2..lt4 stay
# resident across calls to matvec. Return the uniform scale bits through a0.
    .globl qwen3_quant_act
qwen3_quant_act:
    addi t0, a1, 1023
    srli t0, t0, 10
    slli t1, t0, 5
    mv t2, a0
    VFILL 0, 0
.Lqa_max:
    VLOAD 1, X_T2
    VABS 1, 1
    VMAX 0, 0, 1
    addi t2, t2, 128
    addi t1, t1, -1
    bnez t1, .Lqa_max
    VREDUCE 1, 0, 0
    li t1, 0x3c010204              # f32(1/127)
    VMULX 0, 0, X_T1
    .irp R,2,3,4
    ALOAD 0, X_A0
    AQUANT \R, 0, 0
    addi t0, t0, -1
    beqz t0, .Lqa_done
    li t2, 4096
    add a0, a0, t2
    .endr
.Lqa_done:
    VC_SETI 1, 0
    BIND_CFG VEC, 0, 1
    li t0, SPM_BASE
    VSTORE 0, X_T0
    MARK_SPM X_T1
    WAIT_SPM X_T1
    lw a0, 0(t0)
    BIND_CFG VEC, 0, 0
    ret

# One c0 per output block. Walk all K tiles before draining, including
# transitions from lt2 to lt3/lt4. Weights are [N/32][K/32][32][32].
    .globl qwen3_matvec_q
qwen3_matvec_q:
    VFILLX 7, X_A5
.Lmv_out:
    srli t0, a4, 5
    .irp L,2,3,4
    .irp R,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
    RTLOAD 1, X_A0
    .if (\L == 2) && (\R == 0)
    VMMA_NT_ZERO 0, \L, 1, \R
    .else
    VMMA_NT_ACC 0, \L, 1, \R
    .endif
    addi a0, a0, 1024
    addi t0, t0, -1
    beqz t0, .Lmv_drain
    .endr
    .endr
.Lmv_drain:
    VLOAD 6, X_A1
    VDRAIN 8, 0, 7, 6
    VSTORE 8, X_A2
    addi a1, a1, 128
    addi a2, a2, 128
    addi a3, a3, -32
    bnez a3, .Lmv_out
    FENCE_MEM
    ret

# Share the [rows,32] shape of the FP input and quantized tile. The two
# strides differ because the input elements are four bytes and the output one.
    .globl qwen3_quant_rows
qwen3_quant_rows:
    addi t0, a4, -1
    li t1, 31
    MC_SETX 1, X_T0, X_T1
    VC_SETX 1, X_T0
    BIND_CFG LT, 0, 1
    BIND_CFG ACC, 0, 1
    BIND_CFG VEC, 0, 1, 1
    slli t0, a1, 2
    MD_SETX 1, X_T0
    MD_SETX 2, X_A1
    BIND_MEM ACC, 0, 1
    BIND_MEM LT, 0, 2
    mv t2, a0
    mv t3, a1
    VFILL 0, 0
.Lqr_max:
    ALOAD 0, X_T2
    AREDUCE 4, 1, 0               # absmax per row
    VMAX 0, 0, 1
    addi t2, t2, 128
    addi t3, t3, -32
    bnez t3, .Lqr_max
    li t0, 0x3c010204
    VMULX 0, 0, X_T0
    VSTORE 0, X_A3
.Lqr_quant:
    ALOAD 0, X_A0
    AQUANT 0, 0, 0
    LTSTORE 0, X_A2
    addi a0, a0, 128
    addi a2, a2, 32
    addi a1, a1, -32
    bnez a1, .Lqr_quant
    BIND_MEM ACC, 0, 0
    BIND_MEM LT, 0, 0
    BIND_CFG ACC, 0, 0
    BIND_CFG LT, 0, 0
    BIND_CFG VEC, 0, 0, 1
    ret

# Four consecutive output blocks share each input tile and use c0..c3.
# For the final one to three blocks the same loop uses only the live MatCs.
    .globl qwen3_matmul_q
qwen3_matmul_q:
    addi t0, a7, -1
    li t1, 31
    MC_SETX 1, X_T0, X_T1
    VC_SETX 1, X_T0
    BIND_CFG LT, 0, 1
    BIND_CFG ACC, 0, 1
    BIND_CFG VEC, 30, 1
    MD_SETX 1, X_A6
    slli t1, a5, 2
    MD_SETX 2, X_T1
    BIND_MEM LT, 0, 1
    BIND_MEM ACC, 0, 2
    VLOAD 30, X_A3
    slli t4, a6, 5                # byte distance between N blocks of weights
.Lmm_group:
    mv t0, a2                     # input K cursor
    mv t1, a0                     # weights for first N block
    mv t2, a6
.Lmm_k:
    LTLOAD 0, X_T0
    mv t3, t1
    .irp C,0,1,2,3
    RTLOAD 1, X_T3
    bne t2, a6, 1f
    MMA_NT_ZERO \C, 0, 1
    j 2f
1:  MMA_NT_ACC \C, 0, 1
2:
    li t5, ((\C+1)*32)
    beq a5, t5, .Lmm_next_k
    add t3, t3, t4
    .endr
.Lmm_next_k:
    addi t0, t0, 32
    addi t1, t1, 1024
    addi t2, t2, -32
    bnez t2, .Lmm_k
    .irp C,0,1,2,3
    VLOAD 29, X_A1
    ADRAIN 0, \C, 30, 29
    ASTORE 0, X_A4
    addi a1, a1, 128
    addi a4, a4, 128
    add a0, a0, t4
    addi a5, a5, -32
    beqz a5, .Lmm_done
    .endr
    j .Lmm_group
.Lmm_done:
    BIND_CFG LT, 0, 0
    BIND_CFG ACC, 0, 0
    BIND_CFG VEC, 30, 0
    BIND_MEM LT, 0, 0
    BIND_MEM ACC, 0, 0
    FENCE_MEM
    ret

    .globl qwen3_rmsnorm
qwen3_rmsnorm:
    VFILL   0, 0
    srli    t6, a3, 5
    mv t0, a0
.Lrn_sum:
    VLOAD 1, X_T0
    addi t0, t0, 128
    VFMADD  0, 1, 1, 0
    addi    t6, t6, -1
    bnez    t6, .Lrn_sum
    VREDUCE 0, 2, 0                       # v2 = sumsq broadcast
    VMULX   2, 2, X_A5                    # mean = sum * (1/n)
    VADDX   2, 2, X_A4                    # + eps
    VRSQRT  2, 2
    srli    t6, a3, 5
.Lrn_out:
    VLOAD 1, X_A0
    VLOAD 3, X_A1
    addi a0, a0, 128
    addi a1, a1, 128
    VMUL    3, 3, 2
    VMUL    4, 1, 3
    VSTORE 4, X_A2
    addi a2, a2, 128
    addi    t6, t6, -1
    bnez    t6, .Lrn_out
    ret

    .globl qwen3_rmsnorm_rope
qwen3_rmsnorm_rope:
    srli t6, a4, 6
    # sumsq with the same per-lane chunk order as qwen3_rmsnorm
    VFILL   16, 0
    VLOAD 0, X_A0, 0
    VFMADD  16, 0, 0, 16
    VLOAD 1, X_A0, 128
    VFMADD  16, 1, 1, 16
    li      t5, 1
    beq     t6, t5, .Lrr_sum_done
    VLOAD 2, X_A0, 256
    VFMADD  16, 2, 2, 16
    VLOAD 3, X_A0, 384
    VFMADD  16, 3, 3, 16
.Lrr_sum_done:
    VREDUCE 0, 17, 16
    VMULX   17, 17, X_A6
    VADDX   17, 17, X_A5
    VRSQRT  17, 17

    # x = x * (gamma * inv_rms), same operand order as qwen3_rmsnorm
    VLOAD 4, X_A1, 0
    VMUL    4, 4, 17
    VMUL    4, 0, 4
    VLOAD 5, X_A1, 128
    VMUL    5, 5, 17
    VMUL    5, 1, 5
    li      t5, 1
    beq     t6, t5, .Lrr_norm_done
    VLOAD 6, X_A1, 256
    VMUL    6, 6, 17
    VMUL    6, 2, 6
    VLOAD 7, X_A1, 384
    VMUL    7, 7, 17
    VMUL    7, 3, 7
.Lrr_norm_done:
    # rotate-half RoPE on the normalized chunks.  hd=64 has one chunk per
    # half (v4 first, v5 second); hd=128 has two (v4/v5 first, v6/v7 second).
    VLOAD 8, X_A2, 0
    VLOAD 10, X_A3, 0
    li      t5, 1
    beq     t6, t5, .Lrr_rope_small
    VMUL    18, 4, 8
    VMUL    19, 6, 10
    VSUB    12, 18, 19
    VMUL    18, 6, 8
    VMUL    19, 4, 10
    VADD    14, 18, 19
    VLOAD 9, X_A2, 128
    VLOAD 11, X_A3, 128
    VMUL    18, 5, 9
    VMUL    19, 7, 11
    VSUB    13, 18, 19
    VMUL    18, 7, 9
    VMUL    19, 5, 11
    VADD    15, 18, 19
    VSTORE 12, X_A0, 0
    VSTORE 13, X_A0, 128
    VSTORE 14, X_A0, 256
    VSTORE 15, X_A0, 384
    ret
.Lrr_rope_small:
    VMUL    18, 4, 8
    VMUL    19, 5, 10
    VSUB    12, 18, 19
    VMUL    18, 5, 8
    VMUL    19, 4, 10
    VADD    13, 18, 19
    VSTORE 12, X_A0, 0
    VSTORE 13, X_A0, 128
    ret

    .globl qwen3_rope
qwen3_rope:
    srli t0, a3, 1                # elements per half
    slli t1, t0, 2
    add t1, a0, t1                # second half
.Lrope_chunk:
    li t2, 32
    bgeu t0, t2, 1f
    mv t2, t0
1:  addi t3, t2, -1
    VC_SETX 1, X_T3
    BIND_CFG VEC, 0, 1, 7
    VLOAD 0, X_A1
    VLOAD 1, X_A2
    VLOAD 2, X_A0
    VLOAD 3, X_T1
    VMUL 4, 2, 0
    VMUL 5, 3, 1
    VSUB 6, 4, 5
    VMUL 4, 3, 0
    VMUL 5, 2, 1
    VADD 7, 4, 5
    VSTORE 6, X_A0
    VSTORE 7, X_T1
    addi a0, a0, 128
    addi t1, t1, 128
    addi a1, a1, 128
    addi a2, a2, 128
    sub t0, t0, t2
    bnez t0, .Lrope_chunk
    BIND_CFG VEC, 0, 0, 7
    ret

    .globl qwen3_scores
qwen3_scores:
    srli t6, a5, 5
    VC_SETI 1, 0
    BIND_CFG VEC, 17, 1
    VLOAD 8, X_A0, 0
    li      t5, 1
    beq     t6, t5, .Lsc_qdone
    VLOAD 9, X_A0, 128
    li      t5, 2
    beq     t6, t5, .Lsc_qdone
    VLOAD 10, X_A0, 256
    li      t5, 3
    beq     t6, t5, .Lsc_qdone
    VLOAD 11, X_A0, 384
.Lsc_qdone:
    mv      t4, zero                      # key index
.Lsc_key:
    VFILL   16, 0
    mul     t0, t4, a2
    add     t0, a1, t0
    VLOAD 12, X_T0, 0
    VFMADD  16, 12, 8, 16
    li      t5, 1
    beq     t6, t5, .Lsc_dot
    VLOAD 12, X_T0, 128
    VFMADD  16, 12, 9, 16
    li      t5, 2
    beq     t6, t5, .Lsc_dot
    VLOAD 12, X_T0, 256
    VFMADD  16, 12, 10, 16
    li      t5, 3
    beq     t6, t5, .Lsc_dot
    VLOAD 12, X_T0, 384
    VFMADD  16, 12, 11, 16
.Lsc_dot:
    VREDUCE 0, 17, 16                   # v17[0] = dot (len-1 scratch)
    slli    t1, t4, 2
    add     t1, a3, t1
    VSTORE 17, X_T1
    addi    t4, t4, 1
    bltu    t4, a4, .Lsc_key
    BIND_CFG VEC, 17, 0
    ret

    .globl qwen3_scores4
qwen3_scores4:
    addi    sp, sp, -64
    sd      s0, 0(sp)
    sd      s1, 8(sp)
    sd      s2, 16(sp)
    sd      s3, 24(sp)
    sd      s4, 32(sp)
    sd      s5, 40(sp)
    sd      s6, 48(sp)
    sd      s7, 56(sp)
    mv      s0, a1                     # q row stride (bytes)
    mv      s1, a2                     # K base
    mv      s2, a3                     # K row stride (bytes)
    mv      s3, a4                     # score base
    mv      s4, a5                     # n_keys
    mv      s5, a6                     # head_dim
    srli    s7, s5, 5                  # chunks
    addi    t0, s4, 31
    srli    t0, t0, 5
    slli    s6, t0, 7                  # padded score row stride (bytes)

    VC_SETI 1, 0
    BIND_CFG VEC, 4, 1, 3
    add a1, a0, s0
    add a2, a1, s0
    add a3, a2, s0
    VLOAD 8, X_A0, 0
    VLOAD 12, X_A1, 0
    VLOAD 16, X_A2, 0
    VLOAD 20, X_A3, 0
    li      t5, 1
    beq     s7, t5, .Lq4_qdone
    VLOAD 9, X_A0, 128
    VLOAD 13, X_A1, 128
    VLOAD 17, X_A2, 128
    VLOAD 21, X_A3, 128
    li      t5, 2
    beq     s7, t5, .Lq4_qdone
    VLOAD 10, X_A0, 256
    VLOAD 14, X_A1, 256
    VLOAD 18, X_A2, 256
    VLOAD 22, X_A3, 256
    li      t5, 3
    beq     s7, t5, .Lq4_qdone
    VLOAD 11, X_A0, 384
    VLOAD 15, X_A1, 384
    VLOAD 19, X_A2, 384
    VLOAD 23, X_A3, 384
.Lq4_qdone:
    mv a0, s3
    add a1, a0, s6
    add a2, a1, s6
    add a3, a2, s6
    mv      t4, zero
.Lq4_key:
    mul     t0, t4, s2
    add     t0, s1, t0
    VLOAD 24, X_T0, 0
    VMUL    28, 24, 8
    VMUL    29, 24, 12
    VMUL    30, 24, 16
    VMUL    31, 24, 20
    li      t5, 1
    beq     s7, t5, .Lq4_store
    VLOAD 24, X_T0, 128
    VFMADD  28, 24, 9, 28
    VFMADD  29, 24, 13, 29
    VFMADD  30, 24, 17, 30
    VFMADD  31, 24, 21, 31
    li      t5, 2
    beq     s7, t5, .Lq4_store
    VLOAD 24, X_T0, 256
    VFMADD  28, 24, 10, 28
    VFMADD  29, 24, 14, 29
    VFMADD  30, 24, 18, 30
    VFMADD  31, 24, 22, 31
    li      t5, 3
    beq     s7, t5, .Lq4_store
    VLOAD 24, X_T0, 384
    VFMADD  28, 24, 11, 28
    VFMADD  29, 24, 15, 29
    VFMADD  30, 24, 19, 30
    VFMADD  31, 24, 23, 31
.Lq4_store:
    VREDUCE 0, 4, 28
    VREDUCE 0, 5, 29
    VREDUCE 0, 6, 30
    VREDUCE 0, 7, 31
    VSTORE 4, X_A0
    VSTORE 5, X_A1
    VSTORE 6, X_A2
    VSTORE 7, X_A3
    .irp R,a0,a1,a2,a3
    addi \R, \R, 4
    .endr
    addi    t4, t4, 1
    bltu    t4, s4, .Lq4_key

    ld      s0, 0(sp)
    ld      s1, 8(sp)
    ld      s2, 16(sp)
    ld      s3, 24(sp)
    ld      s4, 32(sp)
    ld      s5, 40(sp)
    ld      s6, 48(sp)
    ld      s7, 56(sp)
    addi    sp, sp, 64
    BIND_CFG VEC, 4, 0, 3
    ret

    .globl qwen3_mask_tail_zero
qwen3_mask_tail_zero:
    VLOAD 0, X_A0
    VMASK_TAIL 0, 0, X_A1, 0
    VSTORE 0, X_A0
    ret

    .globl qwen3_softmax_exp
qwen3_softmax_exp:
    VC_SETI 1, 0
    BIND_CFG VEC, 4, 1
    li      t0, 0xFF800000                # -inf
    mv t1, a0
    VFILLX  0, X_T0
    srli    t6, a1, 5
.Lsm_max:
    VLOAD 1, X_T1
    addi t1, t1, 128
    VMAX    0, 0, 1
    addi    t6, t6, -1
    bnez    t6, .Lsm_max
    VREDUCE 1, 0, 0                       # v0 = max f32 bits in every lane
    VFILL   2, 0
    mv t1, a0
    srli    t6, a1, 5
.Lsm_exp:
    VLOAD 1, X_T1
    addi t1, t1, 128
    VSUB    3, 1, 0
    VMULX   3, 3, X_A2
    VEXP2   3, 3
    VADD    2, 2, 3
    VSTORE 3, X_A0
    addi a0, a0, 128
    addi    t6, t6, -1
    bnez    t6, .Lsm_exp
    VREDUCE 0, 4, 2                       # v4 = sum in every lane
    VRCP    4, 4
    VSTORE 4, X_A3
    BIND_CFG VEC, 4, 0
    ret

    .globl qwen3_softmax_exp_masked
qwen3_softmax_exp_masked:
    VC_SETI 1, 0
    BIND_CFG VEC, 4, 1
    li      t0, 0xFF800000                # -inf
    mv t1, a0
    VFILLX  0, X_T0
    andi    t4, a2, 31                    # valid lanes in the last block
    srli    t6, a1, 5
    addi    t5, t6, -1
    beqz    t5, .Lsm_max_last
.Lsm_max_full:
    VLOAD 1, X_T1
    addi t1, t1, 128
    VMAX    0, 0, 1
    addi    t5, t5, -1
    bnez    t5, .Lsm_max_full
.Lsm_max_last:
    VLOAD 1, X_T1
    addi t1, t1, 128
    beqz    t4, .Lsm_max_tail_done
    VMASK_TAIL 1, 1, X_T4, 4
.Lsm_max_tail_done:
    VMAX    0, 0, 1
    VREDUCE 1, 0, 0                       # v0 = max f32 bits in every lane
    VFILL   2, 0
    mv t1, a0
    srli    t6, a1, 5
    addi    t5, t6, -1
    beqz    t5, .Lsm_exp_last
.Lsm_exp_full:
    VLOAD 1, X_T1
    addi t1, t1, 128
    VSUB    3, 1, 0
    VMULX   3, 3, X_A3
    VEXP2   3, 3
    VADD    2, 2, 3
    VSTORE 3, X_A0
    addi a0, a0, 128
    addi    t5, t5, -1
    bnez    t5, .Lsm_exp_full
.Lsm_exp_last:
    VLOAD 1, X_T1
    addi t1, t1, 128
    beqz    t4, .Lsm_exp_tail_done
    VMASK_TAIL 1, 1, X_T4, 4
.Lsm_exp_tail_done:
    VSUB    3, 1, 0
    VMULX   3, 3, X_A3
    VEXP2   3, 3
    VADD    2, 2, 3
    VSTORE 3, X_A0
    addi a0, a0, 128
    VREDUCE 0, 4, 2                       # v4 = sum in every lane
    VRCP    4, 4
    VSTORE 4, X_A4
    BIND_CFG VEC, 4, 0
    ret

    .globl qwen3_pv
qwen3_pv:
    srli t6, a5, 5
    VFILL   16, 0
    VFILL   17, 0
    VFILL   18, 0
    VFILL   19, 0
    mv      t4, zero
    mv      t3, a2                        # probs cursor
.Lpv_key:
    lw      t0, 0(t3)
    addi    t3, t3, 4
    VFILLX  20, X_T0
    mul     t0, t4, a1
    add     t0, a0, t0
    VLOAD 12, X_T0, 0
    VFMADD  16, 12, 20, 16
    li      t5, 1
    beq     t6, t5, .Lpv_next
    VLOAD 12, X_T0, 128
    VFMADD  17, 12, 20, 17
    li      t5, 2
    beq     t6, t5, .Lpv_next
    VLOAD 12, X_T0, 256
    VFMADD  18, 12, 20, 18
    li      t5, 3
    beq     t6, t5, .Lpv_next
    VLOAD 12, X_T0, 384
    VFMADD  19, 12, 20, 19
.Lpv_next:
    addi    t4, t4, 1
    bltu    t4, a4, .Lpv_key
    VMULX   16, 16, X_A6
    VSTORE 16, X_A3, 0
    li      t5, 1
    beq     t6, t5, .Lpv_done
    VMULX   17, 17, X_A6
    VSTORE 17, X_A3, 128
    li      t5, 2
    beq     t6, t5, .Lpv_done
    VMULX   18, 18, X_A6
    VSTORE 18, X_A3, 256
    li      t5, 3
    beq     t6, t5, .Lpv_done
    VMULX   19, 19, X_A6
    VSTORE 19, X_A3, 384
.Lpv_done:
    ret

    .globl qwen3_pv4
qwen3_pv4:
    addi    sp, sp, -80
    sd      s0, 0(sp)
    sd      s1, 8(sp)
    sd      s2, 16(sp)
    sd      s3, 24(sp)
    sd      s4, 32(sp)
    sd      s5, 40(sp)
    sd      s6, 48(sp)
    sd      s7, 56(sp)
    sd      s8, 64(sp)
    sd      s9, 72(sp)
    mv      s0, a0                     # V base
    mv      s1, a1                     # V row stride
    mv      s2, a2                     # probs base
    mv      s3, a3                     # out base
    mv      s4, a4                     # max n_keys
    mv      s5, a5                     # head_dim
    mv      s6, a6                     # rcp4
    mv      s7, a7                     # out row stride
    srli    s9, s5, 5                  # chunks
    addi    t0, s4, 31
    srli    t0, t0, 5
    slli    s8, t0, 7                  # probs row stride (bytes)

    add a4, s3, s7
    add a5, a4, s7
    add a6, a5, s7
    VFILL   16, 0
    VFILL   17, 0
    VFILL   18, 0
    VFILL   19, 0
    VFILL   20, 0
    VFILL   21, 0
    VFILL   22, 0
    VFILL   23, 0
    VFILL   24, 0
    VFILL   25, 0
    VFILL   26, 0
    VFILL   27, 0
    VFILL   28, 0
    VFILL   29, 0
    VFILL   30, 0
    VFILL   31, 0

    mv      t3, s2                     # row 0 probs cursor
    mv      t4, zero                   # key index
.Lpv4_key:
    lw      t0, 0(t3)
    VFILLX  8, X_T0
    add     t1, t3, s8
    lw      t0, 0(t1)
    VFILLX  9, X_T0
    add     t1, t1, s8
    lw      t0, 0(t1)
    VFILLX  10, X_T0
    add     t1, t1, s8
    lw      t0, 0(t1)
    VFILLX  11, X_T0

    mul     t0, t4, s1
    add     t0, s0, t0
    VLOAD 12, X_T0, 0
    VFMADD  16, 12, 8, 16
    VFMADD  20, 12, 9, 20
    VFMADD  24, 12, 10, 24
    VFMADD  28, 12, 11, 28
    li      t5, 1
    beq     s9, t5, .Lpv4_next
    VLOAD 12, X_T0, 128
    VFMADD  17, 12, 8, 17
    VFMADD  21, 12, 9, 21
    VFMADD  25, 12, 10, 25
    VFMADD  29, 12, 11, 29
    li      t5, 2
    beq     s9, t5, .Lpv4_next
    VLOAD 12, X_T0, 256
    VFMADD  18, 12, 8, 18
    VFMADD  22, 12, 9, 22
    VFMADD  26, 12, 10, 26
    VFMADD  30, 12, 11, 30
    li      t5, 3
    beq     s9, t5, .Lpv4_next
    VLOAD 12, X_T0, 384
    VFMADD  19, 12, 8, 19
    VFMADD  23, 12, 9, 23
    VFMADD  27, 12, 10, 27
    VFMADD  31, 12, 11, 31
.Lpv4_next:
    addi    t3, t3, 4
    addi    t4, t4, 1
    bltu    t4, s4, .Lpv4_key

    lw      t0, 0(s6)
    VMULX   16, 16, X_T0
    VMULX   17, 17, X_T0
    VMULX   18, 18, X_T0
    VMULX   19, 19, X_T0
    lw      t0, 4(s6)
    VMULX   20, 20, X_T0
    VMULX   21, 21, X_T0
    VMULX   22, 22, X_T0
    VMULX   23, 23, X_T0
    lw      t0, 8(s6)
    VMULX   24, 24, X_T0
    VMULX   25, 25, X_T0
    VMULX   26, 26, X_T0
    VMULX   27, 27, X_T0
    lw      t0, 12(s6)
    VMULX   28, 28, X_T0
    VMULX   29, 29, X_T0
    VMULX   30, 30, X_T0
    VMULX   31, 31, X_T0
    VSTORE 16, X_S3, 0
    li      t5, 1
    beq     s9, t5, .Lpv4_r0_done
    VSTORE 17, X_S3, 128
    li      t5, 2
    beq     s9, t5, .Lpv4_r0_done
    VSTORE 18, X_S3, 256
    li      t5, 3
    beq     s9, t5, .Lpv4_r0_done
    VSTORE 19, X_S3, 384
.Lpv4_r0_done:
    VSTORE 20, X_A4, 0
    li      t5, 1
    beq     s9, t5, .Lpv4_r1_done
    VSTORE 21, X_A4, 128
    li      t5, 2
    beq     s9, t5, .Lpv4_r1_done
    VSTORE 22, X_A4, 256
    li      t5, 3
    beq     s9, t5, .Lpv4_r1_done
    VSTORE 23, X_A4, 384
.Lpv4_r1_done:
    VSTORE 24, X_A5, 0
    li      t5, 1
    beq     s9, t5, .Lpv4_r2_done
    VSTORE 25, X_A5, 128
    li      t5, 2
    beq     s9, t5, .Lpv4_r2_done
    VSTORE 26, X_A5, 256
    li      t5, 3
    beq     s9, t5, .Lpv4_r2_done
    VSTORE 27, X_A5, 384
.Lpv4_r2_done:
    VSTORE 28, X_A6, 0
    li      t5, 1
    beq     s9, t5, .Lpv4_r3_done
    VSTORE 29, X_A6, 128
    li      t5, 2
    beq     s9, t5, .Lpv4_r3_done
    VSTORE 30, X_A6, 256
    li      t5, 3
    beq     s9, t5, .Lpv4_r3_done
    VSTORE 31, X_A6, 384
.Lpv4_r3_done:

    ld      s0, 0(sp)
    ld      s1, 8(sp)
    ld      s2, 16(sp)
    ld      s3, 24(sp)
    ld      s4, 32(sp)
    ld      s5, 40(sp)
    ld      s6, 48(sp)
    ld      s7, 56(sp)
    ld      s8, 64(sp)
    ld      s9, 72(sp)
    addi    sp, sp, 80
    ret

    .globl qwen3_silu_mul
qwen3_silu_mul:
    li      t0, 0xBFB8AA3B                 # -log2(e), f32 bits
    li      t1, 0x3F800000                 # 1.0f, f32 bits
    srli    t6, a3, 5
.Lsl_loop:
    VLOAD 0, X_A0
    VMULX   1, 0, X_T0                     # -x * log2(e)
    VEXP2   1, 1
    VADDX   1, 1, X_T1
    VRCP    1, 1                           # 1 / (1 + exp(-x))
    VMUL    0, 0, 1
    VLOAD 1, X_A1
    VMUL    2, 0, 1
    VSTORE 2, X_A2
    addi a0, a0, 128
    addi a1, a1, 128
    addi a2, a2, 128
    addi    t6, t6, -1
    bnez    t6, .Lsl_loop
    ret

    .globl qwen3_add
qwen3_add:
    srli    t6, a2, 5
.Lad_loop:
    VLOAD 0, X_A0
    VLOAD 1, X_A1
    VADD    2, 0, 1
    VSTORE 2, X_A0
    addi a0, a0, 128
    addi a1, a1, 128
    addi    t6, t6, -1
    bnez    t6, .Lad_loop
    ret

    .globl qwen3_embed
qwen3_embed:
    srli    t4, a4, 5               # x29 (t4) = D-blocks = D / 32
    srli    t0, a2, 5               # x5 (t0) = V-block = id / 32
    andi    t1, a2, 31              # x6 (t1) = V-inner = id % 32
    slli    t1, t1, 5               # row offset in a tile
    mul     t5, t0, t4              # V-block * D-blocks
    slli    t5, t5, 10
    add     t5, a0, t5
    add     t5, t5, t1              # first D-block row for id
    slli    t0, a2, 2
    add     t0, a1, t0
    lw      t2, 0(t0)               # x7 (t2) = scales[id]


    MD_SETI 1, 1024
    BIND_MEM LT, 0, 1
    BIND_CFG LT, 0, 1
    BIND_CFG ACC, 0, 1
    BIND_CFG VEC, 0, 1
.Lembed_tile:
    li t0, 32
    bgeu t4, t0, 1f
    mv t0, t4
1:  addi t1, t0, -1
    li t3, 31
    MC_SETX 1, X_T1, X_T3
    VC_SETX 1, X_T1
    VFILLX 0, X_T2
    LTLOAD 0, X_T5
    LTDEQUANT 0, 0, 0
    ASTORE 0, X_A3
    slli t1, t0, 10
    add t5, t5, t1
    slli t1, t0, 7
    add a3, a3, t1
    sub t4, t4, t0
    bnez t4, .Lembed_tile
    BIND_CFG LT, 0, 0
    BIND_CFG ACC, 0, 0
    BIND_CFG VEC, 0, 0
    BIND_MEM LT, 0, 0
    ret

    .globl qwen3_argmax
qwen3_argmax:
    # Exchange the winning row and value via SPM. Reuse the row slot for
    # the column only if the tile beats the current best.
    li t6, SPM_BASE
    li t0, 0                      # tile base in elements
    li t1, -2147483648            # smaller than the key for negative infinity
    li t2, 0                      # first index also covers all-NaN input
    li t5, 31
    VC_SETI 2, 0
    BIND_CFG ACC, 0, 1
    BIND_CFG VEC, 3, 1, 1
    BIND_CFG VEC, 5, 2, 2
.Lam_tile:
    li t3, 1024
    bgeu a1, t3, 1f
    mv t3, a1
1:  srli t4, t3, 5
    addi t4, t4, -1
    MC_SETX 1, X_T4, X_T5
    VC_SETX 1, X_T4
    ALOAD 0, X_A0
    AREDUCE_ARGMAX 3, 4, 0
    VREDUCE_ARGMAX 5, 6, 4
    VSTORE 5, X_T6
    VSTORE 6, X_T6, 4
    MARK_SPM X_T4
    WAIT_SPM X_T4
    lw a2, 4(t6)
    slliw a3, a2, 1
    srliw a3, a3, 1               # abs bits
    li a4, 0x7f800000
    bgtu a3, a4, .Lam_next       # ignore NaN
    bgez a2, 2f
    neg a3, a3                    # both signed zeros have key 0
2:  ble a3, t1, .Lam_next
    mv t1, a3
    lw a2, 0(t6)
    VBROADCAST 7, 3, X_A2, 1
    VSTORE 7, X_T6
    MARK_SPM X_T4
    WAIT_SPM X_T4
    lw a3, 0(t6)
    slli a2, a2, 5
    add t2, t0, a2
    add t2, t2, a3
.Lam_next:
    add t0, t0, t3
    slli t4, t3, 2
    add a0, a0, t4
    sub a1, a1, t3
    bnez a1, .Lam_tile
    BIND_CFG ACC, 0, 0
    BIND_CFG VEC, 3, 0, 4
    mv a0, t2
    ret
