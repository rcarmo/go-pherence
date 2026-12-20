//go:build !arm64 || !goexperiment.simd

package simd

// dotI8I8 is the portable scalar reference on every build that is not
// arm64-with-GOEXPERIMENT=simd. Default builds are therefore byte-for-byte
// identical to the reference accumulation regardless of CPU.
func dotI8I8(x, y []int8) int32 {
	return dotI8I8Scalar(x, y)
}
