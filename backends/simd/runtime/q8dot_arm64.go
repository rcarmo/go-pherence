//go:build arm64

package simd

// NEON int8×float32 dot kernel (baseline arm64). Mirrors the amd64 path:
// HasDotI8F32SIMD is true, len(q) a multiple of 8 uses the asm kernel, and any
// other length falls back to the scalar reference. Results match the scalar
// reference within the same 1e-5 tolerance the amd64 kernel is held to (lane
// accumulation + horizontal fold changes f32 summation order).
const HasDotI8F32SIMD = true

//go:noescape
func dotI8F32Asm(q []byte, x []float32) float32

//go:noescape
func dotI8F32x4Asm(q []byte, x []float32, stride int) (r0, r1, r2, r3 float32)

func dotI8F32(q []byte, x []float32) float32 {
	if len(q)%8 != 0 {
		return dotI8F32Scalar(q, x)
	}
	return dotI8F32Asm(q, x)
}

func dotI8F32x4(q []byte, x []float32, stride int) (float32, float32, float32, float32) {
	if len(q)%8 != 0 {
		return dotI8F32x4Scalar(q, x, stride)
	}
	return dotI8F32x4Asm(q, x, stride)
}
