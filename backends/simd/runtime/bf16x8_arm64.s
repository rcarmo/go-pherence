#include "textflag.h"

// bf16x8_arm64.s — ARM64 NEON kernel for bf16GemvRows8xAsm.
//
// func bf16GemvRows8xAsm(out []float32, w []uint16, xe []float32, xo []float32, n int)
//
// Computes eight GEMV output rows: out[r] = dot(w_row_r, x), where the
// weights are native BF16 (two per 32-bit lane, little-endian) and the
// activation x has been pre-deinterleaved by the caller into even/odd F32
// streams (xe[i] = x[2i], xo[i] = x[2i+1]). n = cols/2 pairs per row; the
// caller guarantees n%4 == 0, so the main loop consumes whole 4-pair chunks.
//
// AArch64 has no VMovL, so BF16→F32 widening works on the packed pairs
// directly: each 32-bit lane holds [b_even | b_odd<<16]. VSHL #16 yields
// f32(b_even); USHR #16 followed by VSHL #16 yields f32(b_odd) (both are
// pure bit moves, sign-agnostic). Even and odd partial sums live in
// separate accumulators (V0-V7 even rows 0-7, V16-V23 odd rows 0-7), are
// merged with VFADD, then horizontally summed lane-wise with scalar FADDS
// (same extraction pattern as dotrowsx4_arm64.s).
//
// Encodings (llvm-mc verified):
//   VSHL Vd.4S, Vn.4S, #16   = 0x4f305400 | (Vn<<5) | Vd
//   USHR Vd.4S, Vn.4S, #16   = 0x6f300400 | (Vn<<5) | Vd
//   FADD Vd.4S, Vn.4S, Vm.4S = 0x4e20d400 | (Vm<<16) | (Vn<<5) | Vd
//
// Shared widening constants:
//   V10 = V9 << 16            -> 0x4f30552a
//   V11 = V9 >> 16            -> 0x6f30052b
//   V11 = V11 << 16           -> 0x4f30556b
// Odd-into-even merges V_r += V_{16+r}:
//   r=0: 0x4e30d400  r=1: 0x4e31d421  r=2: 0x4e32d442  r=3: 0x4e33d463
//   r=4: 0x4e34d484  r=5: 0x4e35d4a5  r=6: 0x4e36d4c6  r=7: 0x4e37d4e7
//
// Registers: R0 out pointer; R1-R8 weight-row pointers (post-indexed);
// R9 xe pointer; R10 xo pointer; R11 pair counter; R12 row stride (later
// reused as lane-extract scratch); V0-V7 even accumulators, V8 xe chunk,
// V9 packed weights, V10/V11 widening scratch, V12 xo chunk, V16-V23 odd
// accumulators.
//
// HSUM NOTE: the horizontal-sum section accumulates in F13/F14, NOT F4/F9.
// A scalar FP write to Fn overwrites Vn[31:0] AND zeroes Vn[127:32] on this
// core, so an F4 accumulator would clobber the V4 row accumulator (row 4's
// hsum read back [lane0, 0, 0, 0] — and row 0's hsum had already zeroed V4
// before row 4 ran). V13/V14 are unused elsewhere in this kernel, so the
// clobber is harmless. Do not "simplify" these back to F4/F9.

TEXT ·bf16GemvRows8xAsm(SB), NOSPLIT, $0-104
    MOVD out_base+0(FP), R0
    MOVD w_base+24(FP), R1
    MOVD xe_base+48(FP), R9
    MOVD xo_base+72(FP), R10
    MOVD n+96(FP), R11

    LSL  $2, R11, R12 // stride in bytes = 4 per pair
    ADD  R12, R1, R2
    ADD  R12, R2, R3
    ADD  R12, R3, R4
    ADD  R12, R4, R5
    ADD  R12, R5, R6
    ADD  R12, R6, R7
    ADD  R12, R7, R8

    VEOR V0.B16, V0.B16, V0.B16
    VEOR V1.B16, V1.B16, V1.B16
    VEOR V2.B16, V2.B16, V2.B16
    VEOR V3.B16, V3.B16, V3.B16
    VEOR V4.B16, V4.B16, V4.B16
    VEOR V5.B16, V5.B16, V5.B16
    VEOR V6.B16, V6.B16, V6.B16
    VEOR V7.B16, V7.B16, V7.B16
    VEOR V16.B16, V16.B16, V16.B16
    VEOR V17.B16, V17.B16, V17.B16
    VEOR V18.B16, V18.B16, V18.B16
    VEOR V19.B16, V19.B16, V19.B16
    VEOR V20.B16, V20.B16, V20.B16
    VEOR V21.B16, V21.B16, V21.B16
    VEOR V22.B16, V22.B16, V22.B16
    VEOR V23.B16, V23.B16, V23.B16

// Main loop: one xe/xo chunk (4 pairs = 8 columns) feeds all eight rows.
loop:
    VLD1.P 16(R9), [V8.S4]
    VLD1.P 16(R10), [V12.S4]

    VLD1.P 16(R1), [V9.S4]
    WORD      $0x4f30552a
    VFMLA     V10.S4, V8.S4, V0.S4
    WORD      $0x6f30052b
    WORD      $0x4f30556b
    VFMLA     V11.S4, V12.S4, V16.S4

    VLD1.P 16(R2), [V9.S4]
    WORD      $0x4f30552a
    VFMLA     V10.S4, V8.S4, V1.S4
    WORD      $0x6f30052b
    WORD      $0x4f30556b
    VFMLA     V11.S4, V12.S4, V17.S4

    VLD1.P 16(R3), [V9.S4]
    WORD      $0x4f30552a
    VFMLA     V10.S4, V8.S4, V2.S4
    WORD      $0x6f30052b
    WORD      $0x4f30556b
    VFMLA     V11.S4, V12.S4, V18.S4

    VLD1.P 16(R4), [V9.S4]
    WORD      $0x4f30552a
    VFMLA     V10.S4, V8.S4, V3.S4
    WORD      $0x6f30052b
    WORD      $0x4f30556b
    VFMLA     V11.S4, V12.S4, V19.S4

    VLD1.P 16(R5), [V9.S4]
    WORD      $0x4f30552a
    VFMLA     V10.S4, V8.S4, V4.S4
    WORD      $0x6f30052b
    WORD      $0x4f30556b
    VFMLA     V11.S4, V12.S4, V20.S4

    VLD1.P 16(R6), [V9.S4]
    WORD      $0x4f30552a
    VFMLA     V10.S4, V8.S4, V5.S4
    WORD      $0x6f30052b
    WORD      $0x4f30556b
    VFMLA     V11.S4, V12.S4, V21.S4

    VLD1.P 16(R7), [V9.S4]
    WORD      $0x4f30552a
    VFMLA     V10.S4, V8.S4, V6.S4
    WORD      $0x6f30052b
    WORD      $0x4f30556b
    VFMLA     V11.S4, V12.S4, V22.S4

    VLD1.P 16(R8), [V9.S4]
    WORD      $0x4f30552a
    VFMLA     V10.S4, V8.S4, V7.S4
    WORD      $0x6f30052b
    WORD      $0x4f30556b
    VFMLA     V11.S4, V12.S4, V23.S4

    SUB     $4, R11, R11
    CMP     $4, R11
    BGE     loop

    // Merge odd partial sums into the even accumulators.
    WORD    $0x4e30d400
    WORD    $0x4e31d421
    WORD    $0x4e32d442
    WORD    $0x4e33d463
    WORD    $0x4e34d484
    WORD    $0x4e35d4a5
    WORD    $0x4e36d4c6
    WORD    $0x4e37d4e7

    // Horizontal sums ((l0+l1)+l2)+l3 via scalar FADDS, then store.
    VMOV    V0.S[0], R12
    FMOVS   R12, F13
    VMOV    V0.S[1], R12
    FMOVS   R12, F14
    FADDS   F14, F13, F13
    VMOV    V0.S[2], R12
    FMOVS   R12, F14
    FADDS   F14, F13, F13
    VMOV    V0.S[3], R12
    FMOVS   R12, F14
    FADDS   F14, F13, F13
    FMOVS   F13, (R0)
    ADD     $4, R0

    VMOV    V1.S[0], R12
    FMOVS   R12, F13
    VMOV    V1.S[1], R12
    FMOVS   R12, F14
    FADDS   F14, F13, F13
    VMOV    V1.S[2], R12
    FMOVS   R12, F14
    FADDS   F14, F13, F13
    VMOV    V1.S[3], R12
    FMOVS   R12, F14
    FADDS   F14, F13, F13
    FMOVS   F13, (R0)
    ADD     $4, R0

    VMOV    V2.S[0], R12
    FMOVS   R12, F13
    VMOV    V2.S[1], R12
    FMOVS   R12, F14
    FADDS   F14, F13, F13
    VMOV    V2.S[2], R12
    FMOVS   R12, F14
    FADDS   F14, F13, F13
    VMOV    V2.S[3], R12
    FMOVS   R12, F14
    FADDS   F14, F13, F13
    FMOVS   F13, (R0)
    ADD     $4, R0

    VMOV    V3.S[0], R12
    FMOVS   R12, F13
    VMOV    V3.S[1], R12
    FMOVS   R12, F14
    FADDS   F14, F13, F13
    VMOV    V3.S[2], R12
    FMOVS   R12, F14
    FADDS   F14, F13, F13
    VMOV    V3.S[3], R12
    FMOVS   R12, F14
    FADDS   F14, F13, F13
    FMOVS   F13, (R0)
    ADD     $4, R0

    VMOV    V4.S[0], R12
    FMOVS   R12, F13
    VMOV    V4.S[1], R12
    FMOVS   R12, F14
    FADDS   F14, F13, F13
    VMOV    V4.S[2], R12
    FMOVS   R12, F14
    FADDS   F14, F13, F13
    VMOV    V4.S[3], R12
    FMOVS   R12, F14
    FADDS   F14, F13, F13
    FMOVS   F13, (R0)
    ADD     $4, R0

    VMOV    V5.S[0], R12
    FMOVS   R12, F13
    VMOV    V5.S[1], R12
    FMOVS   R12, F14
    FADDS   F14, F13, F13
    VMOV    V5.S[2], R12
    FMOVS   R12, F14
    FADDS   F14, F13, F13
    VMOV    V5.S[3], R12
    FMOVS   R12, F14
    FADDS   F14, F13, F13
    FMOVS   F13, (R0)
    ADD     $4, R0

    VMOV    V6.S[0], R12
    FMOVS   R12, F13
    VMOV    V6.S[1], R12
    FMOVS   R12, F14
    FADDS   F14, F13, F13
    VMOV    V6.S[2], R12
    FMOVS   R12, F14
    FADDS   F14, F13, F13
    VMOV    V6.S[3], R12
    FMOVS   R12, F14
    FADDS   F14, F13, F13
    FMOVS   F13, (R0)
    ADD     $4, R0

    VMOV    V7.S[0], R12
    FMOVS   R12, F13
    VMOV    V7.S[1], R12
    FMOVS   R12, F14
    FADDS   F14, F13, F13
    VMOV    V7.S[2], R12
    FMOVS   R12, F14
    FADDS   F14, F13, F13
    VMOV    V7.S[3], R12
    FMOVS   R12, F14
    FADDS   F14, F13, F13
    FMOVS   F13, (R0)
    ADD     $4, R0

    RET
