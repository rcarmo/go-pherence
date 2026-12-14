package cohereasrv2

import (
	"math/rand"
	"os"
	"testing"
	"time"

	simd "github.com/rcarmo/go-pherence/backends/simd/runtime"
)

// TestZZSiluBench compares the full-size SiLUMulExpTo (6.5MB caller scratch,
// L3/DRAM round-trips) against 4096-element chunks over a 16KB stack scratch
// (L1-resident), at the real encoder GLU shape. Gated behind SILU_BENCH=1.
func TestZZSiluBench(t *testing.T) {
	if os.Getenv("SILU_BENCH") == "" {
		t.Skip("SILU_BENCH not set")
	}
	rows, width := 425, 3840
	n := rows * width
	rng := rand.New(rand.NewSource(42))
	const iters = 20
	for _, sigma := range []float64{2, 10, 30} {
		gate := make([]float32, n)
		up := make([]float32, n)
		for i := range gate {
			gate[i] = float32(rng.NormFloat64() * sigma)
			up[i] = float32(rng.NormFloat64() * 2)
		}
		scratchBig := make([]float32, n)

		// Mode A: one full-size call per iteration (in-place on gate).
		gA := append([]float32(nil), gate...)
		uA := append([]float32(nil), up...)
		t0 := time.Now()
		for it := 0; it < iters; it++ {
			copy(gA, gate)
			if !simd.SiLUMulExpTo(gA, gA, uA, scratchBig) {
				t.Fatal("full SiLUMulExpTo rejected")
			}
		}
		dA := time.Since(t0)

		// Mode B: 4096-element chunks over a stack scratch.
		var chunkScratch [4096]float32
		gB := append([]float32(nil), gate...)
		uB := append([]float32(nil), up...)
		t0 = time.Now()
		for it := 0; it < iters; it++ {
			copy(gB, gate)
			for off := 0; off < n; off += 4096 {
				end := off + 4096
				if end > n {
					end = n
				}
				if !simd.SiLUMulExpTo(gB[off:end], gB[off:end], uB[off:end], chunkScratch[:end-off]) {
					t.Fatal("chunked SiLUMulExpTo rejected")
				}
			}
		}
		dB := time.Since(t0)

		// Bit-identity probe: chunking is NOT expected to be bit-identical —
		// expF32To segments in-range runs per call, so a chunk boundary can
		// split a long run into pieces shorter than the 8-element kernel
		// threshold, sending those elements to the scalar f64 fallback.
		// Count the divergence instead of failing on it.
		mism := 0
		for i := range gA {
			if gA[i] != gB[i] {
				mism++
			}
		}
		t.Logf("sigma=%4.0f  full=%7.2f ns/el (%6.1f ms/iter)  chunked=%7.2f ns/el (%6.1f ms/iter)  speedup=%4.2fx  mismatched=%d",
			sigma,
			float64(dA.Nanoseconds())/iters/float64(n), float64(dA.Milliseconds())/iters,
			float64(dB.Nanoseconds())/iters/float64(n), float64(dB.Milliseconds())/iters,
			float64(dA)/float64(dB), mism)
	}
}
