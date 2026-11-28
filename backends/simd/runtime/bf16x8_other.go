//go:build !amd64

package simd

func gemvRowsBF16x8(out []float32, w []uint16, x []float32, cols int) bool {
	return false // keep the native ARM64 four-row and portable scalar paths
}
