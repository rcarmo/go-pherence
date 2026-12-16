//go:build arm64

package simd

// bf16GemvRows8xAsm computes eight GEMV output rows against pre-deinterleaved
// even/odd F32 activation streams (xe[i]=x[2i], xo[i]=x[2i+1]); n = cols/2
// pairs per row and the caller guarantees n%4 == 0. See bf16x8_arm64.s.
func bf16GemvRows8xAsm(out []float32, w []uint16, xe, xo []float32, n int)

// bf16Gemv8Fast reports whether the fast 8-row BF16 GEMV kernel is available.
const bf16Gemv8Fast = true
