//go:build !arm64

package simd

// bf16Gemv8Fast is false outside arm64; GemvRowsBF16Parallel falls back to
// the generic per-architecture GemvRowsBF16 path there.
const bf16Gemv8Fast = false

// bf16GemvRows8xAsm is never called when bf16Gemv8Fast is false.
func bf16GemvRows8xAsm(out []float32, w []uint16, xe, xo []float32, n int) {}
