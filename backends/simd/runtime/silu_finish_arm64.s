#include "textflag.h"

// func siluFinishAsm(dst, gate, up, exp []float32)
// Computes dst[i] = (gate[i] / (1 + exp[i])) * up[i], four lanes at a time.
// FADD/FDIV/FMUL are IEEE 754 correctly-rounded operations, so the vector
// loop is bit-identical to the scalar tail for the same inputs. The Go
// wrapper (silu_finish_arm64.go) passes a length that is a multiple of 8;
// the scalar tail defensively covers any remainder.
//
// Aliasing: dst may be the same buffer as gate and/or up (SiLUMulExpTo
// permits it). All three loads for a lane group complete before the store,
// so every aliasing pattern is safe.
//
// The plan9 arm64 assembler has no VADD/VDIV/VMUL mnemonics for .4S, so the
// ops use raw encodings (same approach as gebp_arm64.s):
//
//	FADD Vd.4S, Vn.4S, Vm.4S = 0x4e20d400 | (Vm<<16) | (Vn<<5) | Vd
//	FDIV Vd.4S, Vn.4S, Vm.4S = 0x6e20fc00 | (Vm<<16) | (Vn<<5) | Vd
//	FMUL Vd.4S, Vn.4S, Vm.4S = 0x6e20dc00 | (Vm<<16) | (Vn<<5) | Vd
TEXT ·siluFinishAsm(SB), NOSPLIT, $0-96
	MOVD	dst_base+0(FP), R0
	MOVD	dst_len+8(FP), R2
	MOVD	gate_base+24(FP), R1
	MOVD	up_base+48(FP), R5
	MOVD	exp_base+72(FP), R6
	CMP	$4, R2
	BLT	tail
	MOVD	$0x3f800000, R7
	VMOV	R7, V3.S[0]
	VDUP	V3.S[0], V3.S4 // V3 = 1.0f x4 (preserved across iterations)
loop:
	VLD1	(R1), [V0.S4] // gate
	VLD1	(R6), [V1.S4] // exp(-gate)
	VLD1	(R5), [V2.S4] // up
	WORD	$0x4e23d424  // FADD V4.4S, V1.4S, V3.4S  -> t = 1 + exp
	WORD	$0x6e24fc04  // FDIV V4.4S, V0.4S, V4.4S  -> r = gate / t
	WORD	$0x6e22dc84  // FMUL V4.4S, V4.4S, V2.4S  -> r = r * up
	VST1	[V4.S4], (R0)
	ADD	$16, R0
	ADD	$16, R1
	ADD	$16, R5
	ADD	$16, R6
	SUB	$4, R2
	CMP	$4, R2
	BGE	loop
tail:
	CMP	$0, R2
	BEQ	done
tail_loop:
	FMOVS	(R1), F0 // gate
	FMOVS	(R6), F1 // exp
	FMOVS	(R5), F2 // up
	FMOVS	$1.0, F3
	FADDS	F1, F3, F3 // t = 1 + exp
	FDIVS	F3, F0, F0 // r = gate / t
	FMULS	F2, F0, F0 // r * up
	FMOVS	F0, (R0)
	ADD	$4, R0
	ADD	$4, R1
	ADD	$4, R5
	ADD	$4, R6
	SUB	$1, R2
	CBNZ	R2, tail_loop
done:
	RET
