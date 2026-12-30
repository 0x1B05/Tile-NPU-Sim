# Tile-NPU ISA v1 encodings. NPU scalar operands take register numbers.
.equ X_ZERO, 0
.equ X_RA,   1
.equ X_SP,   2
.equ X_T0,   5
.equ X_T1,   6
.equ X_T2,   7
.equ X_S0,   8
.equ X_S1,   9
.equ X_A0,   10
.equ X_A1,   11
.equ X_A2,   12
.equ X_A3,   13
.equ X_A4,   14
.equ X_A5,   15
.equ X_A6,   16
.equ X_A7,   17
.equ X_S2,   18
.equ X_S3,   19
.equ X_S4,   20
.equ X_S5,   21
.equ X_S6,   22
.equ X_T3,   28
.equ X_T4,   29
.equ X_T5,   30
.equ X_T6,   31

.equ SPM_BASE, 0x40000000
.equ SPM_SIZE, 0x4000

.equ LT,  0
.equ RT,  1
.equ ACC, 2
.equ VEC, 3

.macro NPU_R q, major, sel, op, d, a=0, b=0, aux=0
    .word ((\major)<<28) | ((\sel)<<25) | ((\op)<<22) | ((\aux)<<17) | ((\b)<<12) | ((\a)<<7) | ((\d)<<2) | (\q)
.endm
.macro NPU_I q, major, sel, d, imm
    .word ((\major)<<28) | ((\sel)<<26) | ((\imm)<<7) | ((\d)<<2) | (\q)
.endm

# Memory offsets are in bytes. Require exact scaling before encoding uimm10.
.macro NPU_MEM dom, op, reg, base, offset, scale
    .if (\offset) < 0 || (\offset) > 1023*(\scale) || ((\offset) % (\scale))
    .error "unrepresentable NPU memory offset"
    .endif
    .word ((\dom)<<26) | ((\op)<<22) | (((\offset)/(\scale))<<12) | ((\base)<<7) | ((\reg)<<2) | 1
.endm
.macro LTLOAD reg, base, offset=0
    NPU_MEM LT, 0, \reg, \base, \offset, 32
.endm
.macro LTSTORE reg, base, offset=0
    NPU_MEM LT, 1, \reg, \base, \offset, 32
.endm
.macro LTLOAD_GATHER reg, base, idx
    NPU_R 1, 0, (2*LT), 2, \reg, \base, \idx
.endm
.macro LTLOAD_T reg, base, offset=0
    NPU_MEM LT, 4, \reg, \base, \offset, 32
.endm
.macro LTSTORE_T reg, base, offset=0
    NPU_MEM LT, 5, \reg, \base, \offset, 32
.endm
.macro RTLOAD reg, base, offset=0
    NPU_MEM RT, 0, \reg, \base, \offset, 32
.endm
.macro RTLOAD_T reg, base, offset=0
    NPU_MEM RT, 4, \reg, \base, \offset, 32
.endm
.macro ALOAD reg, base, offset=0
    NPU_MEM ACC, 0, \reg, \base, \offset, 128
.endm
.macro ASTORE reg, base, offset=0
    NPU_MEM ACC, 1, \reg, \base, \offset, 128
.endm
.macro VLOAD reg, base, offset=0
    NPU_MEM VEC, 0, \reg, \base, \offset, 4
.endm
.macro VSTORE reg, base, offset=0
    NPU_MEM VEC, 1, \reg, \base, \offset, 4
.endm
.macro VLOAD_GATHER reg, base, idx
    NPU_R 1, 0, (2*VEC), 2, \reg, \base, \idx
.endm

# Shared shape/stride pools and their register bindings.
.macro MC_SETI slot, row, col
    NPU_I 2, 4, 0, \slot, ((\col)<<8 | (\row))
.endm
.macro MC_SETX slot, a, b
    NPU_R 2, 5, 0, 0, \slot, \a, \b
.endm
.macro VC_SETI slot, imm
    NPU_I 2, 4, 1, \slot, \imm
.endm
.macro VC_SETX slot, a
    NPU_R 2, 5, 2, 0, \slot, \a
.endm
.macro MD_SETI slot, imm
    NPU_I 2, 4, 2, \slot, \imm
.endm
.macro MD_SETX slot, a
    NPU_R 2, 5, 4, 0, \slot, \a
.endm
.macro BIND_CFG domain, first, slot, n=0
    NPU_R 2, 6, (2*(\domain)+0), 0, \first, \slot, \n
.endm
.macro BIND_MEM domain, first, slot, n=0
    NPU_R 2, 6, (2*(\domain)+1), 0, \first, \slot, \n
.endm

# Acc elementwise, movement, reductions and drain.
.macro AADD d, a, b
    NPU_R 0, 0, 4, 0, \d, \a, \b
.endm
.macro AADDX d, a, b
    NPU_R 0, 0, 5, 0, \d, \a, \b
.endm
.macro ASUB d, a, b
    NPU_R 0, 0, 4, 1, \d, \a, \b
.endm
.macro ASUBX d, a, b
    NPU_R 0, 0, 5, 1, \d, \a, \b
.endm
.macro AMUL d, a, b
    NPU_R 0, 0, 4, 2, \d, \a, \b
.endm
.macro AMULX d, a, b
    NPU_R 0, 0, 5, 2, \d, \a, \b
.endm
.macro AMIN d, a, b
    NPU_R 0, 0, 4, 3, \d, \a, \b
.endm
.macro AMINX d, a, b
    NPU_R 0, 0, 5, 3, \d, \a, \b
.endm
.macro AMAX d, a, b
    NPU_R 0, 0, 4, 4, \d, \a, \b
.endm
.macro AMAXX d, a, b
    NPU_R 0, 0, 5, 4, \d, \a, \b
.endm
.macro AABS d, s
    NPU_R 0, 2, 4, 0, \d, \s
.endm
.macro ANEG d, s
    NPU_R 0, 2, 4, 1, \d, \s
.endm
.macro AEXP2 d, s
    NPU_R 0, 2, 4, 2, \d, \s
.endm
.macro ARCP d, s
    NPU_R 0, 2, 4, 3, \d, \s
.endm
.macro ARSQRT d, s
    NPU_R 0, 2, 4, 4, \d, \s
.endm
.macro AFMADD d, a, b, c
    NPU_R 0, 3, 4, 0, \d, \a, \b, \c
.endm
.macro AFILL d, bf16
    NPU_I 1, 1, 2, \d, \bf16
.endm
.macro AFILLX d, x
    NPU_R 1, 2, 4, 0, \d, \x
.endm
.macro ACOPY d, s
    NPU_R 1, 2, 4, 1, \d, \s
.endm
.macro AREDUCE op, d, s
    NPU_R 0, 5, 4, \op, \d, \s
.endm
.macro AREDUCE_ARGMAX idx, val, s
    NPU_R 0, 5, 4, 3, \idx, \s, \val
.endm
.macro AMASK_TAIL d, s, x, fill
    NPU_R 0, 4, 4, 0, \d, \s, \x, \fill
.endm
.macro ADRAIN d, c, row, col, add=0
    NPU_R 2, 1, 4, \add, \d, \row, \col, \c
.endm

# Vec elementwise, movement, reductions and drain.
.macro VADD d, a, b
    NPU_R 0, 0, 6, 0, \d, \a, \b
.endm
.macro VADDX d, a, b
    NPU_R 0, 0, 7, 0, \d, \a, \b
.endm
.macro VSUB d, a, b
    NPU_R 0, 0, 6, 1, \d, \a, \b
.endm
.macro VSUBX d, a, b
    NPU_R 0, 0, 7, 1, \d, \a, \b
.endm
.macro VMUL d, a, b
    NPU_R 0, 0, 6, 2, \d, \a, \b
.endm
.macro VMULX d, a, b
    NPU_R 0, 0, 7, 2, \d, \a, \b
.endm
.macro VMIN d, a, b
    NPU_R 0, 0, 6, 3, \d, \a, \b
.endm
.macro VMINX d, a, b
    NPU_R 0, 0, 7, 3, \d, \a, \b
.endm
.macro VMAX d, a, b
    NPU_R 0, 0, 6, 4, \d, \a, \b
.endm
.macro VMAXX d, a, b
    NPU_R 0, 0, 7, 4, \d, \a, \b
.endm
.macro VABS d, s
    NPU_R 0, 2, 6, 0, \d, \s
.endm
.macro VNEG d, s
    NPU_R 0, 2, 6, 1, \d, \s
.endm
.macro VEXP2 d, s
    NPU_R 0, 2, 6, 2, \d, \s
.endm
.macro VRCP d, s
    NPU_R 0, 2, 6, 3, \d, \s
.endm
.macro VRSQRT d, s
    NPU_R 0, 2, 6, 4, \d, \s
.endm
.macro VFMADD d, a, b, c
    NPU_R 0, 3, 6, 0, \d, \a, \b, \c
.endm
.macro VFILL d, bf16
    NPU_I 1, 1, 3, \d, \bf16
.endm
.macro VFILLX d, x
    NPU_R 1, 2, 6, 0, \d, \x
.endm
.macro VCOPY d, s
    NPU_R 1, 2, 6, 1, \d, \s
.endm
.macro VREDUCE op, d, s
    NPU_R 0, 5, 6, \op, \d, \s
.endm
.macro VREDUCE_ARGMAX idx, val, s
    NPU_R 0, 5, 6, 3, \idx, \s, \val
.endm
.macro VMASK_TAIL d, s, x, fill
    NPU_R 0, 4, 6, 0, \d, \s, \x, \fill
.endm
.macro VDRAIN d, c, row, col, add=0
    NPU_R 2, 1, 6, \add, \d, \row, \col, \c
.endm
.macro AMASK_TRIL d, s, x, fill
    NPU_R 0, 4, 4, 1, \d, \s, \x, \fill
.endm
.macro ABCAST op, bycol, d, a, v
    NPU_R 0, 1, \bycol, \op, \d, \a, \v
.endm
.macro AINSERT_ROW d, s, index, is_reg=0
    NPU_R 1, 3, \is_reg, 0, \d, \s, \index
.endm
.macro AEXTRACT_ROW d, s, index, is_reg=0
    NPU_R 1, 3, \is_reg, 1, \d, \s, \index
.endm
.macro VINSERT d, s, index, is_reg=0
    NPU_R 1, 3, \is_reg, 2, \d, \s, \index
.endm
.macro VBROADCAST d, s, index, is_reg=0
    NPU_R 1, 3, \is_reg, 3, \d, \s, \index
.endm

# Matrix products and row quantization.
.macro MMA_NT_ZERO c, lt, rt
    NPU_R 2, 0, 0, 0, \c, \lt, \rt
.endm
.macro MMA_NT_ACC c, lt, rt
    NPU_R 2, 0, 0, 1, \c, \lt, \rt
.endm
.macro VMMA_NT_ZERO c, lt, rt, row
    NPU_R 2, 0, 0, 2, \c, \lt, \rt, \row
.endm
.macro VMMA_NT_ACC c, lt, rt, row
    NPU_R 2, 0, 0, 3, \c, \lt, \rt, \row
.endm
.macro AQUANT d, s, scale
    NPU_R 2, 2, 0, 0, \d, \s, \scale
.endm
.macro LTDEQUANT d, s, scale
    NPU_R 2, 2, 0, 1, \d, \s, \scale
.endm

# Global and shared SPM synchronization.
.macro FENCE_MEM
    NPU_R 2, 7, 0, 0, 0
.endm
.macro FENCE_ALL
    NPU_R 2, 7, 0, 1, 0
.endm
.macro KERNEL_END
    NPU_R 2, 7, 0, 2, 0
.endm
.macro MARK_SPM d
    NPU_R 2, 7, 0, 3, \d
.endm
.macro WAIT_SPM s
    NPU_R 2, 7, 0, 4, 0, \s
.endm

# Zicbom: MISC-MEM, funct3 = 010, rd = x0.
.macro CBO op, base
    .word ((\op)<<20) | ((\base)<<15) | (2<<12) | 0x0f
.endm
.macro CBO_INVAL base
    CBO 0, \base
.endm
.macro CBO_CLEAN base
    CBO 1, \base
.endm
.macro CBO_FLUSH base
    CBO 2, \base
.endm
