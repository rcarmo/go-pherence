// q8dot_arm64.s — NEON int8×float32 dot kernel (baseline arm64; no SVE).
//
// The int8 weights are sign-extended to f32 with SSHLL (byte→halfword→word)
// followed by SCVTF, then accumulated with VFMLA. Go's plan9 arm64 assembler
// has no mnemonics for sxtl/scvtf/fadd, so those are raw WORDs (encodings
// confirmed against GNU as 2.44):
//
//	sshll  v2.8h, v1.8b, #0 = 0x0f08a422   // B→H signed widen
//	sshll  v3.4s, v2.4h, #0 = 0x0f10a443   // H→S signed widen (lower half)
//	sshll2 v4.4s, v2.8h, #0 = 0x4f10a444   // H→S signed widen (upper half)
//	scvtf  v3.4s, v3.4s     = 0x4e21d863
//	scvtf  v4.4s, v4.4s     = 0x4e21d884
//	fadd   vN.4s, Va.4S, Vb.4S = 0x4e20d400 | (Vb<<16) | (Va<<5) | Vd
//
// NOTE: Go's plan9 VFMLA places the DESTINATION in the last operand:
// "VFMLA A, B, C" assembles to C += A*B (cross-checked against GNU as 2.44;
// fmla v8.4s,v3.4s,v5.4s encodes to 0x4e25cc68, i.e. Rd=8). The intuitive
// "VFMLA C, A, B" order silently accumulates into B and leaves C untouched,
// so every accumulator below is written last.
//
// Accumulation order differs from the scalar reference (lane accumulators +
// horizontal fold), matching the amd64 kernel's 1e-5 contract.

#include "textflag.h"

// func dotI8F32Asm(q []byte, x []float32) float32
// Requires len(q)==len(x), len(q)>0 and len(q)%8==0; the Go wrapper validates
// and falls back to scalar otherwise.
TEXT ·dotI8F32Asm(SB), NOSPLIT, $0-52
	MOVD	q_base+0(FP), R0
	MOVD	q_len+8(FP), R1
	MOVD	x_base+24(FP), R2

	VEOR	V8.B16, V8.B16, V8.B16
	VEOR	V9.B16, V9.B16, V9.B16

	CMP	$0, R1
	BEQ	q8d_arm_reduce

q8d_arm_loop:
	VLD1.P	8(R0), [V1.H4]		// 8 q bytes -> low 64 bits
	WORD	$0x0f08a422		// V2.8H = sxtl(V1.8B)
	WORD	$0x0f10a443		// V3.4S = sxtl(V2.4H)  (elems 0-3)
	WORD	$0x4f10a444		// V4.4S = sxtl2(V2.8H) (elems 4-7)
	WORD	$0x4e21d863		// V3 = (float)V3
	WORD	$0x4e21d884		// V4 = (float)V4
	VLD1.P	32(R2), [V5.S4, V6.S4]	// 8 x float32
	VFMLA	V3.S4, V5.S4, V8.S4
	VFMLA	V4.S4, V6.S4, V9.S4
	SUB	$8, R1
	CBNZ	R1, q8d_arm_loop

q8d_arm_reduce:
	WORD	$0x4e29d50a		// V10 = V8 + V9 (elementwise)
	// horizontal fold ((l0+l1)+l2)+l3 into F4, mirroring sdotAsm.
	VMOV	V10.S[0], R3
	FMOVS	R3, F4
	VMOV	V10.S[1], R3
	FMOVS	R3, F9
	FADDS	F9, F4, F4
	VMOV	V10.S[2], R3
	FMOVS	R3, F9
	FADDS	F9, F4, F4
	VMOV	V10.S[3], R3
	FMOVS	R3, F9
	FADDS	F9, F4, F4
	FMOVS	F4, ret+48(FP)
	RET

// func dotI8F32x4Asm(q []byte, x []float32, stride int) (r0, r1, r2, r3 float32)
// Requires len(q)%8==0; the Go wrapper validates the row shape and falls back.
// The same quantized row q is dotted against four x rows spaced by stride.
TEXT ·dotI8F32x4Asm(SB), NOSPLIT, $0-72
	MOVD	q_base+0(FP), R0
	MOVD	q_len+8(FP), R1
	MOVD	x_base+24(FP), R2
	MOVD	stride+48(FP), R3
	ADD	R3, R3, R3		// stride * 2
	ADD	R3, R3, R3		// stride * 4 (bytes)

	MOVD	R2, R4		// row 0
	ADD	R3, R2, R5		// row 1
	ADD	R3, R5, R6		// row 2
	ADD	R3, R6, R7		// row 3

	VEOR	V16.B16, V16.B16, V16.B16
	VEOR	V17.B16, V17.B16, V17.B16
	VEOR	V18.B16, V18.B16, V18.B16
	VEOR	V19.B16, V19.B16, V19.B16
	VEOR	V20.B16, V20.B16, V20.B16
	VEOR	V21.B16, V21.B16, V21.B16
	VEOR	V22.B16, V22.B16, V22.B16
	VEOR	V23.B16, V23.B16, V23.B16

	CMP	$0, R1
	BEQ	q8x4_arm_reduce

q8x4_arm_loop:
	VLD1.P	8(R0), [V1.H4]
	WORD	$0x0f08a422		// V2.8H = sxtl(V1.8B)
	WORD	$0x0f10a443		// V3.4S = q elems 0-3 (float)
	WORD	$0x4f10a444		// V4.4S = q elems 4-7 (float)
	WORD	$0x4e21d863
	WORD	$0x4e21d884

	VLD1.P	32(R4), [V5.S4, V6.S4]
	VFMLA	V3.S4, V5.S4, V16.S4
	VFMLA	V4.S4, V6.S4, V20.S4

	VLD1.P	32(R5), [V5.S4, V6.S4]
	VFMLA	V3.S4, V5.S4, V17.S4
	VFMLA	V4.S4, V6.S4, V21.S4

	VLD1.P	32(R6), [V5.S4, V6.S4]
	VFMLA	V3.S4, V5.S4, V18.S4
	VFMLA	V4.S4, V6.S4, V22.S4

	VLD1.P	32(R7), [V5.S4, V6.S4]
	VFMLA	V3.S4, V5.S4, V19.S4
	VFMLA	V4.S4, V6.S4, V23.S4

	SUB	$8, R1
	CBNZ	R1, q8x4_arm_loop

q8x4_arm_reduce:
	WORD	$0x4e34d610		// V16 += V20
	WORD	$0x4e35d631		// V17 += V21
	WORD	$0x4e36d652		// V18 += V22
	WORD	$0x4e37d673		// V19 += V23

	VMOV	V16.S[0], R8
	FMOVS	R8, F4
	VMOV	V16.S[1], R8
	FMOVS	R8, F9
	FADDS	F9, F4, F4
	VMOV	V16.S[2], R8
	FMOVS	R8, F9
	FADDS	F9, F4, F4
	VMOV	V16.S[3], R8
	FMOVS	R8, F9
	FADDS	F9, F4, F4
	FMOVS	F4, r0+56(FP)

	VMOV	V17.S[0], R8
	FMOVS	R8, F5
	VMOV	V17.S[1], R8
	FMOVS	R8, F9
	FADDS	F9, F5, F5
	VMOV	V17.S[2], R8
	FMOVS	R8, F9
	FADDS	F9, F5, F5
	VMOV	V17.S[3], R8
	FMOVS	R8, F9
	FADDS	F9, F5, F5
	FMOVS	F5, r1+60(FP)

	VMOV	V18.S[0], R8
	FMOVS	R8, F6
	VMOV	V18.S[1], R8
	FMOVS	R8, F9
	FADDS	F9, F6, F6
	VMOV	V18.S[2], R8
	FMOVS	R8, F9
	FADDS	F9, F6, F6
	VMOV	V18.S[3], R8
	FMOVS	R8, F9
	FADDS	F9, F6, F6
	FMOVS	F6, r2+64(FP)

	VMOV	V19.S[0], R8
	FMOVS	R8, F7
	VMOV	V19.S[1], R8
	FMOVS	R8, F9
	FADDS	F9, F7, F7
	VMOV	V19.S[2], R8
	FMOVS	R8, F9
	FADDS	F9, F7, F7
	VMOV	V19.S[3], R8
	FMOVS	R8, F9
	FADDS	F9, F7, F7
	FMOVS	F7, r3+68(FP)
	RET
