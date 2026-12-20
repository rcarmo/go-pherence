//go:build arm64 && goexperiment.simd

package simd

import "golang.org/x/sys/cpu"

// dotI8I8SVEAsm computes the signed 8-bit dot product of x and y using SVE2
// ZSDOT. It stores the per-lane int32 partial sums (at most 64 of them, one
// per 32-bit SVE lane) into sums[0:vl/4]; the caller must zero sums beforehand
// and add the entries. Supported vector lengths are up to 2048 bits, which
// covers every shipping Arm SVE implementation.
//
//go:noescape
func dotI8I8SVEAsm(x, y []int8, sums []int32, n int)

// dotI8I8 dispatches to the SVE2 ZSDOT kernel when the CPU reports SVE2, and
// to the scalar reference otherwise. The compile-time gate
// (goexperiment.simd) ensures this file — and the assembly it calls — are only
// built when the toolchain is allowed to emit SVE; the runtime gate
// (cpu.ARM64.HasSVE2) handles CPUs without SVE2.
func dotI8I8(x, y []int8) int32 {
	if !cpu.ARM64.HasSVE2 {
		return dotI8I8Scalar(x, y)
	}
	// 64 int32 lanes cover vector lengths up to 2048 bits; entries beyond the
	// active vector length stay zero and the asm never writes past index 63.
	var sums [64]int32
	dotI8I8SVEAsm(x, y, sums[:], len(x))
	var s int32
	for _, v := range sums {
		s += v
	}
	return s
}
