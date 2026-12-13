package cohereasrv2

import (
	"os"
	"testing"
	"time"

	simd "github.com/rcarmo/go-pherence/backends/simd/runtime"
)

// TestZZAttBench compares the scalar scores@v loop used by attend against the
// runtime NN GEMM on the attention shapes the model actually runs. Gated.
func TestZZAttBench(t *testing.T) {
	if os.Getenv("ATT_BENCH") == "" {
		t.Skip("ATT_BENCH not set")
	}
	const stride, width = 1280, 1280
	shapes := [][3]int{
		{425, 160, 425}, // 35s-segment encoder self-attn per head
		{126, 160, 126}, // fixture encoder self-attn per head
		{1, 160, 425},   // decode cross-attn (1 row, 425 encoder keys)
		{6, 128, 431},   // decode prefill-ish
	}
	for _, s := range shapes {
		m, n, k := s[0], s[1], s[2]
		scores := make([]float32, m*k)
		val := make([]float32, k*stride)
		dst := make([]float32, m*width)
		for i := range scores {
			scores[i] = float32(i%13) * 0.001
		}
		for i := range val {
			val[i] = float32(i%7) * 0.01
		}
		flops := 2.0 * float64(m) * float64(n) * float64(k)
		iters := 50

		t0 := time.Now()
		for it := 0; it < iters; it++ {
			for r := 0; r < m; r++ {
				sr := scores[r*k : (r+1)*k]
				or := dst[r*width : r*width+n]
				for d := range or {
					or[d] = 0
				}
				for j := 0; j < k; j++ {
					s := sr[j]
					vr := val[j*stride : j*stride+n]
					for d := 0; d < n; d++ {
						or[d] += s * vr[d]
					}
				}
			}
		}
		dt := time.Since(t0).Seconds() / float64(iters)
		t.Logf("scalar     %4dx%4dx%4d: %8.3f ms %6.2f GFLOP/s", m, n, k, dt*1e3, flops/dt/1e9)

		t0 = time.Now()
		for it := 0; it < iters; it++ {
			clear(dst)
			if !simd.SgemmNNTo(dst, scores, val, m, n, k, 1, k, stride, width) {
				t.Fatal("SgemmNNTo rejected")
			}
		}
		dt = time.Since(t0).Seconds() / float64(iters)
		t.Logf("SgemmNNTo  %4dx%4dx%4d: %8.3f ms %6.2f GFLOP/s", m, n, k, dt*1e3, flops/dt/1e9)
	}
}
