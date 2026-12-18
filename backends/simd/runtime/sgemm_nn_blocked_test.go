//go:build arm64

package simd

import (
	"math/rand"
	"testing"
)

// whoNNShapes are the NN matmul shapes the who diarization graph actually runs
// (opMatMul), used to anchor the blocked-kernel correctness and perf checks.
var whoNNShapes = [][3]int{
	{600, 600, 64},  // encoder attention scores
	{600, 64, 600},  // encoder attention·V
	{600, 256, 64},  // encoder per-head projection
	{50, 600, 64},   // decoder cross scores
	{50, 64, 600},   // decoder cross·V
	{50, 256, 256},  // mask_embed projections
	{50, 6000, 256}, // mask output
	{50, 50, 64},    // decoder self scores
	{3, 20, 8},      // m < gebpMR -> naive fallback
	{8, 8, 16},      // n == 16 boundary
}

func zzWhoFill(x []float32, seed int64) {
	rng := rand.New(rand.NewSource(seed))
	for i := range x {
		x[i] = float32(rng.NormFloat64()) * 0.1
	}
}

// TestSgemmNNBlockedToBitExact verifies the blocked GEBP NN kernel produces
// results bit-identical to the naive SgemmNNTo (both run a single ascending-k
// FMA chain per output element) and overwrites C rather than accumulating.
func TestSgemmNNBlockedToBitExact(t *testing.T) {
	if !HasSgemmAsm {
		t.Skip("no sgemm asm")
	}
	for _, s := range whoNNShapes {
		m, n, k := s[0], s[1], s[2]
		a := make([]float32, m*k)
		b := make([]float32, k*n)
		zzWhoFill(a, int64(m*n+k))
		zzWhoFill(b, int64(k*m+n))

		cRef := make([]float32, m*n)
		SgemmNNTo(cRef, a, b, m, n, k, 1, k, n, n)

		// Pre-fill with garbage to prove the blocked path overwrites C.
		cGot := make([]float32, m*n)
		for i := range cGot {
			cGot[i] = 1e30
		}
		scratch := make([]float32, k*16)
		if !SgemmNNBlockedTo(cGot, a, b, scratch, m, n, k, k, n, n) {
			t.Fatalf("%dx%dx%d: SgemmNNBlockedTo returned false", m, n, k)
		}
		for i := range cRef {
			if cRef[i] != cGot[i] {
				t.Fatalf("%dx%dx%d: elem %d blocked=%g naive=%g", m, n, k, i, cGot[i], cRef[i])
			}
		}
	}
}

// TestSgemmNNBlockedToInvalidArgs checks the kernel rejects bad args without
// writing C, so callers can fall back.
func TestSgemmNNBlockedToInvalidArgs(t *testing.T) {
	if !HasSgemmAsm {
		t.Skip("no sgemm asm")
	}
	a := make([]float32, 4*4)
	b := make([]float32, 4*4)
	c := make([]float32, 4*4)
	scratch := make([]float32, 4*16)
	// k*16 > len(scratch) -> must reject.
	if SgemmNNBlockedTo(c, a, b, scratch[:8], 4, 4, 4, 4, 4, 4) {
		t.Errorf("expected false for undersized scratch")
	}
	for i := range c {
		if c[i] != 0 {
			t.Fatalf("C written on rejected call")
		}
	}
}

func BenchmarkSgemmNNBlocked(b *testing.B) {
	if !HasSgemmAsm {
		b.Skip("no sgemm asm")
	}
	shapes := [][3]int{
		{600, 600, 64}, {600, 64, 600}, {600, 256, 64},
		{50, 600, 64}, {50, 256, 256}, {50, 6000, 256},
	}
	for _, s := range shapes {
		m, n, k := s[0], s[1], s[2]
		a := make([]float32, m*k)
		bm := make([]float32, k*n)
		c := make([]float32, m*n)
		scratch := make([]float32, k*16)
		zzWhoFill(a, int64(m*n*k))
		zzWhoFill(bm, int64(k+m))
		flops := 2.0 * float64(m) * float64(n) * float64(k)

		b.Run("naive", func(b *testing.B) {
			benchmarkBlockedReport(b, flops, func() {
				clear(c)
				SgemmNNTo(c, a, bm, m, n, k, 1, k, n, n)
			})
		})
		b.Run("blocked", func(b *testing.B) {
			benchmarkBlockedReport(b, flops, func() {
				SgemmNNBlockedTo(c, a, bm, scratch, m, n, k, k, n, n)
			})
		})
	}
}

func benchmarkBlockedReport(b *testing.B, flops float64, fn func()) {
	fn()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		fn()
	}
	b.StopTimer()
	if ns := float64(b.Elapsed()) / float64(b.N); ns > 0 {
		b.ReportMetric(flops/ns, "GFLOP/s")
	}
}
