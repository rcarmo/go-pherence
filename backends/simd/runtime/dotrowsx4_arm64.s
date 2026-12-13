#include "textflag.h"

// dotrowsx4_arm64.s — ARM64 NEON kernel for dotRowsx4Asm.
//
// func dotRowsx4Asm(w []float32, x []float32, cols int) (dot0, dot1, dot2, dot3 float32)
//
// Computes four dot products between one shared activation vector x and four
// consecutive weight rows, interleaved so each x chunk loads once and eight
// independent FMA chains run in parallel (vs two per single-row call).
//
// Bit-exactness: each row reproduces sdotAsm's op order exactly — two 4-lane
// chains over 8-element chunks (lo/hi halves), chain merge (VFADD), one
// 4-element tail chunk, lane extraction ((l0+l1)+l2)+l3 with scalar FADDS,
// then the fused scalar remainder (FMADDS). Results are therefore
// bit-identical to four independent Sdot calls, which is what the scalar
// fallback (dotRowsx4Scalar) computes.
//
// VFADD is not in Go's arm64 assembler; encodings follow simd_arm64.s:
// FADD Vd.4S, Vn.4S, Vm.4S = 0x4e20d400 | (Vm<<16) | (Vn<<5) | Vd.
// Row r merges acc1 (V{r+4}) into acc0 (V{r}):
//
//	r=0: V0 = V0 + V4  -> 0x4e24d400
//	r=1: V1 = V1 + V5  -> 0x4e25d421
//	r=2: V2 = V2 + V6  -> 0x4e26d442
//	r=3: V3 = V3 + V7  -> 0x4e27d463
//
// Registers: R0-R3 weight-row pointers, R4 x pointer (all post-indexed),
// R5 element counter, R6 lane-extract scratch. V0-V3 acc0 rows 0-3,
// V4-V7 acc1 rows 0-3, V8/V9 x lo/hi, V10/V11 weight scratch.

TEXT ·dotRowsx4Asm(SB), NOSPLIT, $0-72
    MOVD    w_base+0(FP), R0
    MOVD    x_base+24(FP), R4
    MOVD    cols+48(FP), R5

    // Row pointers 1..3; R6 = byte stride (reused as lane scratch later).
    LSL     $2, R5, R6
    ADD     R6, R0, R1
    ADD     R6, R1, R2
    ADD     R6, R2, R3

    VEOR    V0.B16, V0.B16, V0.B16
    VEOR    V1.B16, V1.B16, V1.B16
    VEOR    V2.B16, V2.B16, V2.B16
    VEOR    V3.B16, V3.B16, V3.B16
    VEOR    V4.B16, V4.B16, V4.B16
    VEOR    V5.B16, V5.B16, V5.B16
    VEOR    V6.B16, V6.B16, V6.B16
    VEOR    V7.B16, V7.B16, V7.B16

    CMP     $8, R5
    BLT     merge

// Main loop: one x chunk (V8 lo, V9 hi) feeds all four weight rows.
loop8:
    VLD1.P  32(R4), [V8.S4, V9.S4]
    VLD1.P  32(R0), [V10.S4, V11.S4]
    VFMLA   V10.S4, V8.S4, V0.S4
    VFMLA   V11.S4, V9.S4, V4.S4
    VLD1.P  32(R1), [V10.S4, V11.S4]
    VFMLA   V10.S4, V8.S4, V1.S4
    VFMLA   V11.S4, V9.S4, V5.S4
    VLD1.P  32(R2), [V10.S4, V11.S4]
    VFMLA   V10.S4, V8.S4, V2.S4
    VFMLA   V11.S4, V9.S4, V6.S4
    VLD1.P  32(R3), [V10.S4, V11.S4]
    VFMLA   V10.S4, V8.S4, V3.S4
    VFMLA   V11.S4, V9.S4, V7.S4
    SUB     $8, R5, R5
    CMP     $8, R5
    BGE     loop8

merge:
    // acc1 -> acc0 per row (VFADD, manual encodings above).
    WORD    $0x4e24d400
    WORD    $0x4e25d421
    WORD    $0x4e26d442
    WORD    $0x4e27d463
    CMP     $4, R5
    BLT     reduce

    // One 4-element tail chunk per row, matching sdotAsm's tail4.
    VLD1.P  16(R4), [V8.S4]
    VLD1.P  16(R0), [V10.S4]
    VFMLA   V10.S4, V8.S4, V0.S4
    VLD1.P  16(R1), [V10.S4]
    VFMLA   V10.S4, V8.S4, V1.S4
    VLD1.P  16(R2), [V10.S4]
    VFMLA   V10.S4, V8.S4, V2.S4
    VLD1.P  16(R3), [V10.S4]
    VFMLA   V10.S4, V8.S4, V3.S4
    SUB     $4, R5, R5

reduce:
    // Horizontal sums matching sdotAsm: ((l0+l1)+l2)+l3 via scalar FADDS.
    VMOV    V0.S[0], R6
    FMOVS   R6, F4
    VMOV    V0.S[1], R6
    FMOVS   R6, F9
    FADDS   F9, F4, F4
    VMOV    V0.S[2], R6
    FMOVS   R6, F9
    FADDS   F9, F4, F4
    VMOV    V0.S[3], R6
    FMOVS   R6, F9
    FADDS   F9, F4, F4

    VMOV    V1.S[0], R6
    FMOVS   R6, F5
    VMOV    V1.S[1], R6
    FMOVS   R6, F9
    FADDS   F9, F5, F5
    VMOV    V1.S[2], R6
    FMOVS   R6, F9
    FADDS   F9, F5, F5
    VMOV    V1.S[3], R6
    FMOVS   R6, F9
    FADDS   F9, F5, F5

    VMOV    V2.S[0], R6
    FMOVS   R6, F6
    VMOV    V2.S[1], R6
    FMOVS   R6, F9
    FADDS   F9, F6, F6
    VMOV    V2.S[2], R6
    FMOVS   R6, F9
    FADDS   F9, F6, F6
    VMOV    V2.S[3], R6
    FMOVS   R6, F9
    FADDS   F9, F6, F6

    VMOV    V3.S[0], R6
    FMOVS   R6, F7
    VMOV    V3.S[1], R6
    FMOVS   R6, F9
    FADDS   F9, F7, F7
    VMOV    V3.S[2], R6
    FMOVS   R6, F9
    FADDS   F9, F7, F7
    VMOV    V3.S[3], R6
    FMOVS   R6, F9
    FADDS   F9, F7, F7

    CMP     $0, R5
    BEQ     done

// Fused scalar remainder; per-row element order identical to an Sdot tail.
scalar:
    FMOVS   (R4), F8
    FMOVS   (R0), F9
    FMADDS  F8, F4, F9, F4
    FMOVS   (R1), F9
    FMADDS  F8, F5, F9, F5
    FMOVS   (R2), F9
    FMADDS  F8, F6, F9, F6
    FMOVS   (R3), F9
    FMADDS  F8, F7, F9, F7
    ADD     $4, R0
    ADD     $4, R1
    ADD     $4, R2
    ADD     $4, R3
    ADD     $4, R4
    SUB     $1, R5, R5
    CBNZ    R5, scalar

done:
    FMOVS   F4, dot0+56(FP)
    FMOVS   F5, dot1+60(FP)
    FMOVS   F6, dot2+64(FP)
    FMOVS   F7, dot3+68(FP)
    RET
