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

// TestZZAttLayoutBench compares the row-major [keys][1024] cross-attn KV
// layout (current: each head reads 512B out of every 4KB) against a head-major
// [8][keys][128] layout (contiguous per head) for the decode cross-attn shape
// m=1, n=128, k=425 over all 8 heads. "hot" keeps one 1.7MB buffer resident;
// "pool" round-robins 4 layer-sized buffers (~7MB) to approximate the in-situ
// working set. Gated.
func TestZZAttLayoutBench(t *testing.T) {
	if os.Getenv("ATT_BENCH") == "" {
		t.Skip("ATT_BENCH not set")
	}
	const keys, dim, heads = 425, 128, 8
	const rowMajorStride = heads * dim // 1024, current layout
	iters := 200
	scores := make([]float32, keys)
	for i := range scores {
		scores[i] = float32(i%13) * 0.001
	}
	dst := make([]float32, dim)

	// fill constructs logical V[key][head][dim] in the requested layout.
	fill := func(buf []float32, headMajor bool) {
		for p := 0; p < keys; p++ {
			for h := 0; h < heads; h++ {
				for d := 0; d < dim; d++ {
					v := float32((p*7+h*13+d*3)%29) * 0.01
					if headMajor {
						buf[h*keys*dim+p*dim+d] = v
					} else {
						buf[p*rowMajorStride+h*dim+d] = v
					}
				}
			}
		}
	}

	for _, mode := range []string{"hot", "pool"} {
		for _, headMajor := range []bool{false, true} {
			name := "row-major"
			if headMajor {
				name = "head-major"
			}
			nBuf := 1
			if mode == "pool" {
				nBuf = 4
			}
			bufs := make([][]float32, nBuf)
			for b := range bufs {
				bufs[b] = make([]float32, keys*rowMajorStride)
				fill(bufs[b], headMajor)
			}
			// one pass = all 8 heads over one buffer
			pass := func(buf []float32) {
				clear(dst)
				for h := 0; h < heads; h++ {
					var b []float32
					var ldb int
					if headMajor {
						b = buf[h*keys*dim : h*keys*dim+keys*dim]
						ldb = dim
					} else {
						b = buf[h*dim:]
						ldb = rowMajorStride
					}
					if !simd.SgemmNNTo(dst, scores, b, 1, dim, keys, 1, keys, ldb, dim) {
						t.Fatal("SgemmNNTo rejected")
					}
				}
			}
			// warmup
			for b := range bufs {
				pass(bufs[b])
			}
			t0 := time.Now()
			for it := 0; it < iters; it++ {
				pass(bufs[it%nBuf])
			}
			dt := time.Since(t0).Seconds() / float64(iters)
			t.Logf("%-10s %-5s 8-head cross pass: %8.4f ms (%.2f GB/s over 1.74MB)",
				name, mode, dt*1e3, 1.74/dt/1e3)
		}
	}
}
