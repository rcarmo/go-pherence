#include "textflag.h"

// divOnePlusAsm completes a SiLU activation in place, four lanes at a time:
//
// func divOnePlusAsm(dst, exp []float32, n int)
//	dst[i] = dst[i] / (1 + exp[i])
//
// FADD and FDIV are IEEE 754 correctly-rounded operations, so the vector
// loop is bit-identical to the scalar tail d[i] = d[i] / (1 + exp[i]) for
// the same inputs. The Go wrapper (div_one_plus.go) only calls this when
// len(dst) == len(exp) > 0; the scalar tail defensively covers any
// remainder of n that is not a multiple of 4.
//
// dst is written in place; both loads for a lane group complete before the
// store, so dst and exp may share no storage but dst itself is safe to
// update lane-group by lane-group.
//
// The plan9 arm64 assembler has no VADD/VDIV mnemonics for .4S, so the ops
// use raw encodings (same approach as silu_finish_arm64.s):
//
//	FADD Vd.4S, Vn.4S, Vm.4S = 0x4e20d400 | (Vm<<16) | (Vn<<5) | Vd
//	FDIV Vd.4S, Vn.4S, Vm.4S = 0x6e20fc00 | (Vm<<16) | (Vn<<5) | Vd
TEXT ·divOnePlusAsm(SB), NOSPLIT, $0-56
	MOVD	dst_base+0(FP), R0
	MOVD	exp_base+24(FP), R1
	MOVD	n+48(FP), R3
	CMP	$4, R3
	BLT	tail
	MOVD	$0x3f800000, R4
	VMOV	R4, V3.S[0]
	VDUP	V3.S[0], V3.S4 // V3 = 1.0f x4 (preserved across iterations)
loop:
	VLD1	(R0), [V0.S4] // dst
	VLD1	(R1), [V1.S4] // exp
	WORD	$0x4e23d421 // FADD V1.4S, V1.4S, V3.4S -> t = 1 + exp
	WORD	$0x6e21fc00 // FDIV V0.4S, V0.4S, V1.4S -> dst = dst / t
	VST1	[V0.S4], (R0)
	ADD	$16, R0, R0
	ADD	$16, R1, R1
	SUB	$4, R3, R3
	CMP	$4, R3
	BGE	loop
tail:
	CMP	$0, R3
	BEQ	done
tail_loop:
	FMOVS	(R0), F0 // dst
	FMOVS	(R1), F1 // exp
	FMOVS	$1.0, F2
	FADDS	F1, F2, F2 // t = 1 + exp
	FDIVS	F2, F0, F0 // dst = dst / t
	FMOVS	F0, (R0)
	ADD	$4, R0, R0
	ADD	$4, R1, R1
	SUB	$1, R3, R3
	CBNZ	R3, tail_loop
done:
	RET
