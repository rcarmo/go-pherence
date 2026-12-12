//go:build arm64

package simd

import "math"

//go:noescape
func expF32Asm(dst, src, consts []float32)

// expF32ConstsArm64 holds the Cephes-style exp constants, bit-identical to the
// amd64 kernel's DATA blocks, in the layout exp_f32_arm64.s expects:
// log2e, negC1, posC2, p0..p5, and the 0x3f800000 word reused both as the
// additive one and as the exponent-bias bits for the 2^n scale.
var expF32ConstsArm64 = [10]float32{
	math.Float32frombits(0x3fb8aa3b),
	math.Float32frombits(0xbf318000),
	math.Float32frombits(0x395e8083),
	math.Float32frombits(0x39506967),
	math.Float32frombits(0x3ab743ce),
	math.Float32frombits(0x3c088908),
	math.Float32frombits(0x3d2aa9c1),
	math.Float32frombits(0x3e2aaaaa),
	math.Float32frombits(0x3f000000),
	math.Float32frombits(0x3f800000),
}

// expF32To is the arm64 NEON implementation. It mirrors the amd64 driver:
// values outside the bounded fast-path range fall back to scalar math.Exp,
// and only runs of at least eight in-range values reach the kernel (which
// processes two independent 4-lane chains per iteration).
func expF32To(dst, src []float32) {
	if !HasVecAsm {
		expF32ToScalar(dst, src)
		return
	}
	for i := 0; i < len(src); {
		if !expF32FastPathBits(math.Float32bits(src[i])) {
			dst[i] = expF32Scalar(src[i])
			i++
			continue
		}
		j := i + 1
		for j < len(src) && expF32FastPathBits(math.Float32bits(src[j])) {
			j++
		}
		run := j - i
		if run >= 8 {
			n := run &^ 7
			expF32Asm(dst[i:i+n], src[i:i+n], expF32ConstsArm64[:])
			i += n
		}
		for i < j {
			dst[i] = expF32Scalar(src[i])
			i++
		}
	}
}
