//go:build arm64

package simd

import "unsafe"

// SgemmNNBlockedTo computes C = A*B (overwrite, beta=0) for row-major
// A[m,lda], B[k,ldb], C[m,ldc] using the arm64 4x16 register-blocked GEBP
// microkernel (gebpMicroKernel). B is packed into [k,16] panels in the
// caller-owned scratch (which must hold k*16 floats); each panel is reused
// across all M/4 row blocks, so the packing cost amortizes for large M*K.
//
// This is the arm64 counterpart of the amd64-gated SgemmNNPackedOverwriteTo,
// kept as a separate export so the shared hasPackedNN gate (and the models
// that fall back through it) is unaffected.
//
// Accumulation order matches SgemmNNTo exactly — both run a single ascending-k
// FMA chain per output element — so results are bit-identical to the naive
// kernel. Returns false without writing C when the arguments are invalid, so
// callers can fall back to SgemmNNTo.
func SgemmNNBlockedTo(c, a, b, scratch []float32, m, n, k, lda, ldb, ldc int) bool {
	if !validSgemmSliceArgs(c, a, b, m, n, k, lda, ldb, ldc, false) || k > len(scratch)/16 {
		return false
	}
	for i := 0; i < m; i++ {
		clear(c[i*ldc : i*ldc+n])
	}
	if !HasSgemmAsm || m < gebpMR || n < 16 {
		return SgemmNNTo(c, a, b, m, n, k, 1, lda, ldb, ldc)
	}
	fullRows := m / gebpMR * gebpMR
	fullCols := n / 16 * 16
	for col := 0; col < fullCols; col += 16 {
		for p := 0; p < k; p++ {
			copy(scratch[p*16:(p+1)*16], b[p*ldb+col:p*ldb+col+16])
		}
		for row := 0; row < fullRows; row += gebpMR {
			gebpMicroKernel(k, 1, unsafe.Pointer(&a[row*lda]), lda, unsafe.Pointer(&scratch[0]), unsafe.Pointer(&c[row*ldc+col]), ldc)
		}
	}
	if fullRows < m {
		SgemmNNTo(c[fullRows*ldc:], a[fullRows*lda:], b, m-fullRows, n, k, 1, lda, ldb, ldc)
	}
	if fullCols < n {
		SgemmNNTo(c[fullCols:], a, b[fullCols:], fullRows, n-fullCols, k, 1, lda, ldb, ldc)
	}
	return true
}
