// backends/simd/runtime/exp_f32_arm64.s — ARM64 NEON exp(x) for float32.
//
// Port of the amd64 Cephes-style kernel: n = rint(x*log2e);
// r = x - n*(C1 - C2) with split constants for accuracy; the degree-5
// polynomial P0*r^5 + ... + P5 (Horner from P0, matching amd64); scale by 2^n
// via exponent bits. Two independent 4-lane chains per iteration hide FMA
// latency.
//
// Go's arm64 assembler lacks FADD/FMUL/FCVTAS/SCVTF/SHL mnemonics, so those
// are raw encodings verified against GNU as. Note VFMLA A, B, C encodes C =
// A*B + C (destination last), matching the repo's snrm2/gebp usage.
//
// Gotcha found the hard way: GNU as's `fcvtas` (0x4e21c800 family) is a
// float->int32 round-to-nearest conversion, NOT the float->float rounding
// (that one is frinta). Feeding its integer result back through fcvtzs
// reinterprets the int bits as a denormal float and yields 0, so n must come
// from a single fcvtas followed by scvtf.

#include "textflag.h"

#define FMUL4(vm, vn, vd)  WORD $(0x6e20dc00 | ((vm)<<16) | ((vn)<<5) | (vd))
#define FADD4(vm, vn, vd)  WORD $(0x4e20d400 | ((vm)<<16) | ((vn)<<5) | (vd))
#define FCVTAS4(vn, vd)    WORD $(0x4e21c800 | ((vn)<<5) | (vd))  // f32 -> i32 round-nearest
#define SCVTF4(vn, vd)     WORD $(0x4e21d800 | ((vn)<<5) | (vd))
#define SHL23_4(vn, vd)    WORD $(0x4f375400 | ((vn)<<5) | (vd))
#define IADD4(vm, vn, vd)  WORD $(0x4ea08400 | ((vm)<<16) | ((vn)<<5) | (vd))

// func expF32Asm(dst, src, consts []float32)
TEXT ·expF32Asm(SB), NOSPLIT, $0-72
	MOVD dst_base+0(FP), R0
	MOVD src_base+24(FP), R1
	MOVD consts_base+48(FP), R4
	MOVD src_len+32(FP), R5

	// Broadcast constants: log2e(V12), negC1(V13), posC2(V14), one/bias
	// bits(V15/V16), p0..p5(V17..V22).
	FMOVS (R4), F12
	VDUP  V12.S[0], V12.S4
	FMOVS 4(R4), F13
	VDUP  V13.S[0], V13.S4
	FMOVS 8(R4), F14
	VDUP  V14.S[0], V14.S4
	FMOVS 36(R4), F15
	VDUP  V15.S[0], V15.S4
	FMOVS 36(R4), F16
	VDUP  V16.S[0], V16.S4
	FMOVS 12(R4), F17
	VDUP  V17.S[0], V17.S4
	FMOVS 16(R4), F18
	VDUP  V18.S[0], V18.S4
	FMOVS 20(R4), F19
	VDUP  V19.S[0], V19.S4
	FMOVS 24(R4), F20
	VDUP  V20.S[0], V20.S4
	FMOVS 28(R4), F21
	VDUP  V21.S[0], V21.S4
	FMOVS 32(R4), F22
	VDUP  V22.S[0], V22.S4

exp_loop:
	// Chain A: V0 x->r, V1 n, V2 n_i, V3 poly temp, V5 r^2, V6 poly.
	VLD1.P 16(R1), [V0.S4]
	FMUL4(12, 0, 1)        // V1 = x * log2e
	FCVTAS4(1, 2)           // V2 = (int)round-nearest(V1)
	SCVTF4(2, 1)           // V1 = (float)V2 = n
	VFMLA  V1.S4, V13.S4, V0.S4  // V0 = x + n*negC1
	VFMLA  V1.S4, V14.S4, V0.S4  // V0 += n*posC2  => r
	FMUL4(0, 0, 5)         // V5 = r*r
	FMOVS  12(R4), F6
	VDUP   V6.S[0], V6.S4  // V6 = p0
	FMUL4(0, 6, 3)         // V3 = p0*r
	FADD4(18, 3, 6)        // V6 = p0*r + p1
	FMUL4(0, 6, 3)
	FADD4(19, 3, 6)
	FMUL4(0, 6, 3)
	FADD4(20, 3, 6)
	FMUL4(0, 6, 3)
	FADD4(21, 3, 6)
	FMUL4(0, 6, 3)
	FADD4(22, 3, 6)        // V6 = poly(r)
	FMUL4(5, 6, 3)         // V3 = poly*r^2
	FADD4(3, 0, 0)         // V0 = r + poly*r^2
	FADD4(15, 0, 0)        // V0 += 1
	SHL23_4(2, 2)           // V2 = n_i << 23
	IADD4(16, 2, 2)        // V2 += exponent bias bits
	FMUL4(2, 0, 0)         // V0 *= scale
	VST1.P [V0.S4], 16(R0)

	// Chain B: V7 x->r, V8 n, V9 n_i, V10 poly temp, V11 r^2, V23 poly.
	VLD1.P 16(R1), [V7.S4]
	FMUL4(12, 7, 8)
	FCVTAS4(8, 9)
	SCVTF4(9, 8)
	VFMLA  V8.S4, V13.S4, V7.S4
	VFMLA  V8.S4, V14.S4, V7.S4
	FMUL4(7, 7, 11)
	FMOVS  12(R4), F23
	VDUP   V23.S[0], V23.S4
	FMUL4(7, 23, 10)
	FADD4(18, 10, 23)
	FMUL4(7, 23, 10)
	FADD4(19, 10, 23)
	FMUL4(7, 23, 10)
	FADD4(20, 10, 23)
	FMUL4(7, 23, 10)
	FADD4(21, 10, 23)
	FMUL4(7, 23, 10)
	FADD4(22, 10, 23)
	FMUL4(11, 23, 10)
	FADD4(10, 7, 7)
	FADD4(15, 7, 7)
	SHL23_4(9, 9)
	IADD4(16, 9, 9)
	FMUL4(9, 7, 7)
	VST1.P [V7.S4], 16(R0)

	SUB  $8, R5, R5
	CBNZ R5, exp_loop
	RET
