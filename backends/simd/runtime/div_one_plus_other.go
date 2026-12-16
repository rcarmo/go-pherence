//go:build !arm64

package simd

const HasDivOnePlusAsm = false

// divOnePlusAsm is never called off arm64 (HasDivOnePlusAsm is false and
// SiLUFinishTo checks it first), but the shared div_one_plus.go references
// the symbol, so it must exist for the package to compile on other
// architectures. The scalar loop keeps it honest if that ever changes.
func divOnePlusAsm(dst, exp []float32, n int) {
	for i := 0; i < n; i++ {
		dst[i] = dst[i] / (1 + exp[i])
	}
}
