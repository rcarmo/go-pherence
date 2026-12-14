#include "textflag.h"

// convDW9Asm: 9-tap SAME depthwise convolution along rows, ARM64 NEON.
//
// func convDW9Asm(dst, src, kernT, bias []float32, rows, width int)
//
// Computes, for every output row r and channel c,
//	dst[r*width+c] = bias[c] + sum_{j=0..8, 0<=r+j-4<rows}
//	                  src[(r+j-4)*width+c] * kernT[j*width+c]
// where kernT is tap-major: kernT[j*width+c] = kern[c*9+j] for a
// [width][9] checkpoint kernel.
//
// Each output block holds 32 channels (8 x V.4S accumulators V0-V7). The
// valid taps of a row are j in [lo, hi) with lo = max(0, 4-r) and
// hi = min(9, rows+4-r); the Go wrapper guarantees width is a positive
// multiple of 32, rows >= 9 and that dst does not alias src/kernT/bias.
//
// Bit-exactness: taps accumulate in ascending j with fused VFMLA (the same
// fused operation the scalar fallback's "s += a*b" contracts to on arm64)
// and the bias is added last with a plain FADD, matching the scalar loop
// exactly.
//
// Registers:
//	R0  dst row base (dst + r*rb)      R1  src base        R2  kernT base
//	R3  bias base                      R4  width           R5  rows
//	R8  4*rb (constant)                R9  c0 byte offset  R10 tap counter
//	R11 rb = width*4                   R12 r (row counter)
//	R13 rb - 128 (tap-walk remainder)
//	Per block: R6 tap src addr, R7 tap kern addr,
//	           R14 store base, R15 bias block base.
//	Stack: 0(RSP)  RvsRun = src + max(0,r-4)*rb
//	       8(RSP)  RksRun = kernT + max(0,4-r)*rb
//	       16(RSP) taps  = hi - lo for the current row
//
// Both tap streams (src row and kernT row) advance by rb per tap: the two
// post-index VLD1.P loads cover the 128-byte block, and R13 = rb-128 makes
// up the remainder (R13 is zero when width == 32). Post-index VLD1.P loads
// four 16-byte registers per instruction; stores use plain VST1 lists
// (plan9 arm64 has no VST1.P list form). FADD has no .4S mnemonic, so it
// uses the raw encoding (same approach as silu_finish_arm64.s):
//	FADD Vd.4S, Vn.4S, Vm.4S = 0x4e20d400 | (Vm<<16) | (Vn<<5) | Vd

#define VFADD(vm, vn, vd) WORD $(0x4e20d400 | ((vm)<<16) | ((vn)<<5) | (vd))

TEXT ·convDW9Asm(SB), NOSPLIT, $24-112
	MOVD	dst_base+0(FP), R0
	MOVD	src_base+24(FP), R1
	MOVD	kernT_base+48(FP), R2
	MOVD	bias_base+72(FP), R3
	MOVD	rows+96(FP), R5
	MOVD	width+104(FP), R4
	MOVD	R4, R11
	LSL	$2, R11, R11	// rb = width*4
	MOVD	R11, R8
	LSL	$2, R8, R8	// 4*rb
	MOVD	R11, R13
	SUB	$128, R13, R13	// tap-walk remainder past the 128-byte block
	// RvsRun(0) = src (max(0,0-4) = 0); RksRun(0) = kernT + 4*rb (lo(0)=4)
	MOVD	R1, R6
	MOVD	R6, 0(RSP)
	MOVD	R2, R7
	ADD	R8, R7
	MOVD	R7, 8(RSP)
	MOVD	$0, R12

row_loop:
	// lo = max(0, 4 - r)
	MOVD	$4, R7
	SUB	R12, R7, R7
	CMP	$0, R7
	BGE	lo_ok
	MOVD	$0, R7
lo_ok:
	// hi = min(9, rows + 4 - r)
	MOVD	R5, R6
	SUB	R12, R6, R6
	ADD	$4, R6, R6
	CMP	$9, R6
	BLE	hi_ok
	MOVD	$9, R6
hi_ok:
	// taps = hi - lo, identical for every block of this row
	SUB	R7, R6, R6
	MOVD	R6, 16(RSP)

	MOVD	$0, R9
block_loop:
	MOVD	0(RSP), R6
	ADD	R9, R6, R6	// Rv = RvsRun + c0off
	MOVD	8(RSP), R7
	ADD	R9, R7, R7	// Rk = RksRun + c0off
	MOVD	16(RSP), R10
	VEOR	V0.B16, V0.B16, V0.B16
	VEOR	V1.B16, V1.B16, V1.B16
	VEOR	V2.B16, V2.B16, V2.B16
	VEOR	V3.B16, V3.B16, V3.B16
	VEOR	V4.B16, V4.B16, V4.B16
	VEOR	V5.B16, V5.B16, V5.B16
	VEOR	V6.B16, V6.B16, V6.B16
	VEOR	V7.B16, V7.B16, V7.B16
tap_loop:
	VLD1.P	64(R6), [V8.S4, V9.S4, V10.S4, V11.S4]
	VLD1.P	64(R6), [V12.S4, V13.S4, V14.S4, V15.S4]
	VLD1.P	64(R7), [V16.S4, V17.S4, V18.S4, V19.S4]
	VLD1.P	64(R7), [V20.S4, V21.S4, V22.S4, V23.S4]
	VFMLA	V8.S4, V16.S4, V0.S4
	VFMLA	V9.S4, V17.S4, V1.S4
	VFMLA	V10.S4, V18.S4, V2.S4
	VFMLA	V11.S4, V19.S4, V3.S4
	VFMLA	V12.S4, V20.S4, V4.S4
	VFMLA	V13.S4, V21.S4, V5.S4
	VFMLA	V14.S4, V22.S4, V6.S4
	VFMLA	V15.S4, V23.S4, V7.S4
	ADD	R13, R6, R6
	ADD	R13, R7, R7
	SUB	$1, R10, R10
	CBNZ	R10, tap_loop
	// dst block = acc + bias
	ADD	R9, R3, R15
	VLD1.P	64(R15), [V24.S4, V25.S4, V26.S4, V27.S4]
	VLD1.P	64(R15), [V28.S4, V29.S4, V30.S4, V31.S4]
	VFADD(24, 0, 0)
	VFADD(25, 1, 1)
	VFADD(26, 2, 2)
	VFADD(27, 3, 3)
	VFADD(28, 4, 4)
	VFADD(29, 5, 5)
	VFADD(30, 6, 6)
	VFADD(31, 7, 7)
	ADD	R9, R0, R14
	VST1	[V0.S4, V1.S4, V2.S4, V3.S4], (R14)
	ADD	$64, R14, R14
	VST1	[V4.S4, V5.S4, V6.S4, V7.S4], (R14)
	ADD	$128, R9, R9
	CMP	R11, R9
	BLT	block_loop
	// RvsRun advances once per row from r=4 on; RksRun steps down
	// once per row while r < 4.
	CMP	$4, R12
	BLT	rk_dec
	MOVD	0(RSP), R6
	ADD	R11, R6, R6
	MOVD	R6, 0(RSP)
	B	row_next
rk_dec:
	MOVD	8(RSP), R7
	SUB	R11, R7, R7
	MOVD	R7, 8(RSP)
row_next:
	ADD	$1, R12, R12
	ADD	R11, R0, R0
	CMP	R5, R12
	BLT	row_loop
	RET
