#include "textflag.h"

// q4dot_arm64.s — NEON uint4×float32 dot+sum kernels for arm64.
//
// Nibble extraction uses the shift trick (no mask register needed):
//   h = uxtl(b)        // byte -> halfword, 0..255
//   low = h - ((h >> 4) << 4)   // extract low nibble
//   high = h >> 4               // extract high nibble
//
// Go's arm64 assembler rejects #imm immediates on NEON shifts, so all shift
// operations use raw WORD encodings extracted from GNU as 2.44 + objdump.
// VFMLA is destination-last: VFMLA Vd, Vn, Vm computes Vd += Vn * Vm.

// func dotU4F32LowAndSumAsm(q []byte, x []float32) (dot float32, sum float32)
// Requires len(q)==len(x) and len(q)%8==0; Go wrapper handles validation/fallback.
TEXT ·dotU4F32LowAndSumAsm(SB), NOSPLIT, $0-56
	MOVD	q_base+0(FP), R0
	MOVD	q_len+8(FP), R1
	MOVD	x_base+24(FP), R2

	VEOR	V12.B16, V12.B16, V12.B16	// dot accumulator (4× f32)
	VEOR	V14.B16, V14.B16, V14.B16	// x sum accumulator

	CBZ	R1, q4low_reduce

q4low_loop8:
	VLD1.P	8(R0), [V1.H4]
	WORD	$0x2f08a422		// V2.H8 = uxtl(V1.B8) -> 0..255
	WORD	$0x4f1c0448		// V8.H8 = sshr(V2.H8, #4)   high nibble
	WORD	$0x4f145508		// V8.H8 = shl(V8.H8, #4)    high*16
	WORD	$0x6e688442		// V2.H8 = sub(V2.H8, V8.H8) low nibble
	WORD	$0x0f10a443		// V3.S4 = sxtl(V2.4H)
	WORD	$0x4f10a444		// V4.S4 = sxtl2(V2.8H)
	WORD	$0x4e21d863		// scvtf V3 (int32 -> f32)
	WORD	$0x4e21d884		// scvtf V4
	VLD1.P	32(R2), [V5.S4, V6.S4]
	VFMLA	V3.S4, V5.S4, V12.S4	// dot += q_low * x
	VFMLA	V4.S4, V6.S4, V12.S4
	WORD	$0x4e25d5ce		// V14 += V5 (sum += x)
	WORD	$0x4e26d5ce		// V14 += V6

	SUB	$8, R1
	CBNZ	R1, q4low_loop8

q4low_reduce:
	// Fold dot accumulator (V12) to scalar
	VMOV	V12.S[0], R3
	FMOVS	R3, F4
	VMOV	V12.S[1], R3
	FMOVS	R3, F9
	FADDS	F9, F4, F4
	VMOV	V12.S[2], R3
	FMOVS	R3, F9
	FADDS	F9, F4, F4
	VMOV	V12.S[3], R3
	FMOVS	R3, F9
	FADDS	F9, F4, F4
	FMOVS	F4, dot+48(FP)

	// Fold sum accumulator (V14) to scalar
	VMOV	V14.S[0], R3
	FMOVS	R3, F5
	VMOV	V14.S[1], R3
	FMOVS	R3, F9
	FADDS	F9, F5, F5
	VMOV	V14.S[2], R3
	FMOVS	R3, F9
	FADDS	F9, F5, F5
	VMOV	V14.S[3], R3
	FMOVS	R3, F9
	FADDS	F9, F5, F5
	FMOVS	F5, sum+52(FP)
	RET

// func dotU4F32HighAndSumAsm(q []byte, x []float32) (dot float32, sum float32)
// Requires len(q)==len(x) and len(q)%8==0; Go wrapper handles validation/fallback.
TEXT ·dotU4F32HighAndSumAsm(SB), NOSPLIT, $0-56
	MOVD	q_base+0(FP), R0
	MOVD	q_len+8(FP), R1
	MOVD	x_base+24(FP), R2

	VEOR	V12.B16, V12.B16, V12.B16
	VEOR	V14.B16, V14.B16, V14.B16

	CBZ	R1, q4high_reduce

q4high_loop8:
	VLD1.P	8(R0), [V1.H4]
	WORD	$0x2f08a422		// V2.H8 = uxtl(V1.B8) -> 0..255
	WORD	$0x6f1c0448		// V8.H8 = ushr(V2.H8, #4)   high nibble (unsigned shift)
	WORD	$0x0f10a503		// V3.S4 = sxtl(V8.4H)
	WORD	$0x4f10a504		// V4.S4 = sxtl2(V8.8H)
	WORD	$0x4e21d863		// scvtf V3
	WORD	$0x4e21d884		// scvtf V4
	VLD1.P	32(R2), [V5.S4, V6.S4]
	VFMLA	V3.S4, V5.S4, V12.S4	// dot += q_high * x
	VFMLA	V4.S4, V6.S4, V12.S4
	WORD	$0x4e25d5ce		// V14 += V5
	WORD	$0x4e26d5ce		// V14 += V6

	SUB	$8, R1
	CBNZ	R1, q4high_loop8

q4high_reduce:
	VMOV	V12.S[0], R3
	FMOVS	R3, F4
	VMOV	V12.S[1], R3
	FMOVS	R3, F9
	FADDS	F9, F4, F4
	VMOV	V12.S[2], R3
	FMOVS	R3, F9
	FADDS	F9, F4, F4
	VMOV	V12.S[3], R3
	FMOVS	R3, F9
	FADDS	F9, F4, F4
	FMOVS	F4, dot+48(FP)

	VMOV	V14.S[0], R3
	FMOVS	R3, F5
	VMOV	V14.S[1], R3
	FMOVS	R3, F9
	FADDS	F9, F5, F5
	VMOV	V14.S[2], R3
	FMOVS	R3, F9
	FADDS	F9, F5, F5
	VMOV	V14.S[3], R3
	FMOVS	R3, F9
	FADDS	F9, F5, F5
	FMOVS	F5, sum+52(FP)
	RET


