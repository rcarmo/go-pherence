package cohereasrv2

import (
	"os"
	"testing"
	"time"

	simd "github.com/rcarmo/go-pherence/backends/simd/runtime"
)

// TestGemmPathBench compares NT GEMM implementations on the encoder's real
// shapes (m=steps, n/k=hidden/inter). Not a real benchmark; prints GFLOP/s.
func TestGemmPathBench(t *testing.T) {
	if os.Getenv("GEMM_BENCH") == "" {
		t.Skip("GEMM_BENCH not set")
	}
	shapes := [][3]int{
		{126, 1280, 1280}, // q/k/v/out proj
		{126, 3840, 1280}, // gate/up fused
		{126, 1280, 3840}, // down
	}
	for _, s := range shapes {
		m, n, k := s[0], s[1], s[2]
		a := make([]float32, m*k)
		b := make([]float32, n*k)
		c := make([]float32, m*n)
		for i := range a {
			a[i] = float32(i%17) * 0.01
		}
		for i := range b {
			b[i] = float32(i%13) * 0.01
		}
		flops := 2.0 * float64(m) * float64(n) * float64(k)
		iters := 20

		// 1. blocked FMA (current model path via DenseNTTo)
		t0 := time.Now()
		for i := 0; i < iters; i++ {
			simd.DenseNTTo(c, a, b, m, n, k, 1, k, k, n)
		}
		dt := time.Since(t0).Seconds() / float64(iters)
		t.Logf("BlockedFMA  %dx%dx%d: %7.2f ms  %6.1f GFLOP/s", m, n, k, dt*1e3, flops/dt/1e9)

		// 2. GEBP packed
		packed := make([]float32, n*k)
		t0 = time.Now()
		for i := 0; i < iters; i++ {
			simd.SgemmNTPackedTo(c, a, b, packed, m, n, k, 1, k, k, n)
		}
		dt = time.Since(t0).Seconds() / float64(iters)
		t.Logf("GEBP-packed %dx%dx%d: %7.2f ms  %6.1f GFLOP/s", m, n, k, dt*1e3, flops/dt/1e9)

		// 3. prepacked only (pack amortized; upper bound of GEBP)
		okPre := simd.SgemmNTPackedOnlyTo(c, a, packed, m, n, k, 1, k, k)
		t.Logf("prepacked-only ok=%v", okPre)
		if okPre {
			t0 = time.Now()
			for i := 0; i < iters; i++ {
				simd.SgemmNTPackedOnlyTo(c, a, packed, m, n, k, 1, k, k)
			}
			dt = time.Since(t0).Seconds() / float64(iters)
			t.Logf("GEBP-prepk %dx%dx%d: %7.2f ms  %6.1f GFLOP/s", m, n, k, dt*1e3, flops/dt/1e9)
		}
	}
}

// TestGemmParallelBench compares the parallel paths on encoder shapes:
// current GemmRowsParallel (blocked FMA, all cores) vs prepacked GEBP
// (parallel, 4-worker cap) vs serial prepacked.
func TestGemmParallelBench(t *testing.T) {
	if os.Getenv("GEMM_BENCH") == "" {
		t.Skip("GEMM_BENCH not set")
	}
	shapes := [][3]int{
		{126, 1280, 1280},
		{126, 3840, 1280},
		{126, 1280, 3840},
		{126, 14965, 1280}, // CTC head
	}
	for _, s := range shapes {
		m, n, k := s[0], s[1], s[2]
		a := make([]float32, m*k)
		b := make([]float32, n*k)
		c := make([]float32, m*n)
		for i := range a {
			a[i] = float32(i%17) * 0.01
		}
		for i := range b {
			b[i] = float32(i%13) * 0.01
		}
		flops := 2.0 * float64(m) * float64(n) * float64(k)
		iters := 10

		packed, err := simd.PackSgemmNTWeights(b, n, k, k)
		if err != nil {
			t.Fatalf("pack: %v", err)
		}

		report := func(name string, fn func()) {
			// warmup
			fn()
			t0 := time.Now()
			for i := 0; i < iters; i++ {
				fn()
			}
			dt := time.Since(t0).Seconds() / float64(iters)
			t.Logf("%-22s %5dx%5dx%5d: %8.2f ms  %6.1f GFLOP/s", name, m, n, k, dt*1e3, flops/dt/1e9)
		}

		report("GemmRowsParallel", func() {
			if !simd.GemmRowsParallel(c, a, b, m, n, k) {
				t.Fatal("GemmRowsParallel rejected")
			}
		})
		report("PrepackedParallel", func() {
			clear(c)
			if !simd.SgemmNTPrepackedParallelTo(c, a, b, packed, m, n, k, 1, k, k, n) {
				t.Fatal("PrepackedParallel rejected")
			}
		})
		report("PrepackedSerial", func() {
			clear(c)
			if !simd.SgemmNTPrepackedTo(c, a, b, packed, m, n, k, 1, k, k, n) {
				t.Fatal("PrepackedSerial rejected")
			}
		})
	}
}
