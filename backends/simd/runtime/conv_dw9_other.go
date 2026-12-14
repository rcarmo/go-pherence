//go:build !arm64

package simd

const HasConvDWAsm = false

func convDW9(dst, src, kernT, bias []float32, rows, width int) bool {
	return false
}
