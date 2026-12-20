//go:build arm64 && goexperiment.simd

#include "textflag.h"

// dotI8I8SVEAsm computes the signed 8-bit dot product of x and y (each of
// length n) with SVE2 ZSDOT, storing the per-lane int32 partial sums into
// sums[0:vl/4]. The caller zeroes sums and adds the entries; entries beyond
// the active vector length are left untouched.
//
// Register use:
//
//	R0 = x base        R1 = y base        R2 = sums base
//	R3 = n             R4 = byte offset   R5 = vector length in bytes
//	R6/R7 = store-predicate counters
//	Z0 = int32 accumulator (zeroed)
//	Z1/Z2 = loaded x/y bytes
//	P0 = tail mask (remaining bytes), P1 = all-lane mask for the final store
//
// The loop is predicated with PWHILELT so the final partial vector loads only
// the remaining bytes; ZLD1B uses zeroing predication (P0.Z), so masked-off
// lanes read as 0 and contribute nothing to ZSDOT. ZSDOT accumulates four
// int8*int8 products per 32-bit lane; because int32 addition is associative
// modulo 2^32 the result is bit-identical to the scalar reference.
//
// The final store bounds the predicate at 64 lanes (PWHILELT R6=64), which is
// clamped to the register's own lane count, so at most 64 int32s are written
// and sums[64] can never overrun. This supports vector lengths up to 2048
// bits (64 * 32), covering every shipping Arm SVE implementation.
TEXT ·dotI8I8SVEAsm(SB), NOSPLIT, $0-80
	MOVD x_base+0(FP), R0
	MOVD y_base+24(FP), R1
	MOVD sums_base+48(FP), R2
	MOVD n+72(FP), R3
	MOVD $0, R4
	ZSUB Z0.S, Z0.S, Z0.S
	RDVL $1, R5
loop:
	CMP R3, R4
	BGE done
	PWHILELT R3, R4, P0.B
	ZLD1B (R0)(R4), P0.Z, [Z1.B]
	ZLD1B (R1)(R4), P0.Z, [Z2.B]
	ZSDOT Z2.B, Z1.B, Z0.S
	ADD R5, R4
	B loop
done:
	MOVD $64, R6
	MOVD $0, R7
	PWHILELT R6, R7, P1.S
	ZST1W [Z0.S], P1, (R7<<2)(R2)
	RET
