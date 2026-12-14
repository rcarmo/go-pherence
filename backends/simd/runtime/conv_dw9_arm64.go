//go:build arm64

package simd

const HasConvDWAsm = true

//go:noescape
func convDW9Asm(dst, src, kernT, bias []float32, rows, width int)

func convDW9(dst, src, kernT, bias []float32, rows, width int) bool {
	convDW9Asm(dst[:rows*width], src[:rows*width], kernT[:9*width], bias[:width], rows, width)
	return true
}
