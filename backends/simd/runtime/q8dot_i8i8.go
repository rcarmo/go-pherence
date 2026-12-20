package simd

// DotI8I8 computes the signed 8-bit integer dot product
//
//	sum = Σ int32(x[i]) * int32(y[i])
//
// over len(x) == len(y) elements. It returns false when the inputs are
// unusable (length mismatch or empty); otherwise it always returns the exact
// result, using an SVE2 ZSDOT kernel when the binary is built with
// GOEXPERIMENT=simd on an SVE2-capable arm64 CPU and the portable scalar
// reference otherwise.
//
// Accumulation is int32. Because int32 addition is associative modulo 2^32,
// the SVE (per-lane then horizontal) and scalar (sequential) accumulation
// orders produce bit-identical results, including on overflow. Callers needing
// wider accumulation must scale or chunk outside this primitive.
func DotI8I8(x, y []int8) (int32, bool) {
	if len(x) != len(y) || len(x) == 0 {
		return 0, false
	}
	return dotI8I8(x, y), true
}

// dotI8I8Scalar is the portable reference accumulation for DotI8I8.
func dotI8I8Scalar(x, y []int8) int32 {
	var s int32
	for i := range x {
		s += int32(x[i]) * int32(y[i])
	}
	return s
}
