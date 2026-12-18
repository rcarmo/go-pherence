//go:build !arm64

package simd

// SgemmNNBlockedTo computes C = A*B (overwrite, beta=0) for row-major
// A[m,lda], B[k,ldb], C[m,ldc]. The register-blocked GEBP path lives in the
// arm64 build; elsewhere this delegates to the existing packed/naive NN kernel
// (blocked on amd64, naive-with-clear otherwise). scratch is used only where a
// packed microkernel is available and must hold k*16 floats there.
//
// Returns false without writing C when the arguments are invalid.
func SgemmNNBlockedTo(c, a, b, scratch []float32, m, n, k, lda, ldb, ldc int) bool {
	return SgemmNNPackedOverwriteTo(c, a, b, scratch, m, n, k, lda, ldb, ldc)
}
