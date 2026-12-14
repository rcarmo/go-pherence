package simd

// ConvDW9To computes the folded 9-tap SAME depthwise convolution used by the
// encoder DEPTH+SiLU blocks: for every output row r and channel c it sums
// the nine time taps src[(r+j-4)*width+c] * kernT[j*width+c] (skipping taps
// that fall outside [0,rows)) and adds bias[c] last. kernT is the checkpoint
// kernel [width][9] transposed to tap-major [9][width], i.e.
// kernT[j*width+c] = kern[c*9+j].
//
// The arm64 kernel accumulates the valid taps of each output in ascending j
// with fused multiply-add and adds the bias last, so it is bit-identical to
// the scalar loop the model package falls back to (verified by
// TestConvDW9Bitwise). It returns false for unsupported geometry (width not
// a positive multiple of 32, fewer than 9 rows, or short slices) and on
// architectures without the kernel; the caller keeps its scalar path in that
// case. dst must not alias src, kernT or bias.
func ConvDW9To(dst, src, kernT, bias []float32, rows, width int) bool {
	if !HasConvDWAsm || !convDW9OK(dst, src, kernT, bias, rows, width) {
		return false
	}
	return convDW9(dst, src, kernT, bias, rows, width)
}

func convDW9OK(dst, src, kernT, bias []float32, rows, width int) bool {
	return rows >= 9 && width > 0 && width%32 == 0 &&
		len(dst) >= rows*width && len(src) >= rows*width &&
		len(kernT) >= 9*width && len(bias) >= width
}
