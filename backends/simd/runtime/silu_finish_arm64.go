//go:build arm64

package simd

//go:noescape
func siluFinishAsm(dst, gate, up, exp []float32)

// siluFinish completes SiLUMulExpTo: dst[i] = (gate[i] / (1 + exp[i])) * up[i].
// The arm64 kernel is bit-identical to the scalar tail (FADD/FDIV/FMUL are
// correctly rounded); the tail covers the remainder after the 8-lane batches.
func siluFinish(dst, gate, up, exp []float32) {
	n := 0
	if HasVecAsm {
		n = len(dst) &^ 7
		if n > 0 {
			siluFinishAsm(dst[:n], gate[:n], up[:n], exp[:n])
		}
	}
	for i := n; i < len(dst); i++ {
		dst[i] = (gate[i] / (1 + exp[i])) * up[i]
	}
}
