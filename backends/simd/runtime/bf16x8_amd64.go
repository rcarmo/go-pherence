//go:build amd64

package simd

//go:noescape
func bf16DotF32x8Asm(out []float32, w []uint16, x []float32, cols int)

// Bounds are checked by GemvRowsBF16 before entering this internal leaf.
func gemvRowsBF16x8(out []float32, w []uint16, x []float32, cols int) bool {
	if !HasVecAsm {
		return false
	}
	bf16DotF32x8Asm(out, w, x, cols)
	return true
}
