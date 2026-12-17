package simd

import (
	"fmt"
	"math"
	"os"
	"runtime"
	"testing"
	"time"
)

// TestZZGemvParDecodeShapes benchmarks the exact parallel GEMV path the Cohere
// decode loop uses (GemvRowsParallel -> gemmRowsParallelDots -> gemvRowsDense)
// at the real decode shapes, with rotating weight buffers so the weights stay
// DRAM-resident (as in real decode: ~600 MB streamed per token).
func TestZZGemvParDecodeShapes(t *testing.T) {
	if os.Getenv("ZZ_GEMV_PAR") == "" {
		t.Skip("set ZZ_GEMV_PAR=1")
	}
	// (rows, cols): Q/O 1024x1024, K/V 512x1024, gate/up 3072x1024,
	// down 1024x3072, LM head 16384x1024.
	shapes := [][2]int{{1024, 1024}, {512, 1024}, {3072, 1024}, {1024, 3072}, {16384, 1024}}
	const copies = 8 // rotate to defeat L3 residency on the small shapes
	for _, gp := range []int{12, 8, 4, 1} {
		old := runtime.GOMAXPROCS(0)
		runtime.GOMAXPROCS(gp)
		for _, s := range shapes {
			rows, cols := s[0], s[1]
			x := randFloats(cols, 42)
			ws := make([][]float32, copies)
			for c := range ws {
				ws[c] = randFloats(rows*cols, int64(43+c))
			}
			out := make([]float32, rows)
			perCall := int64(rows*cols*4 + cols*4 + rows*4)
			// Warmup.
			for i := 0; i < 16; i++ {
				GemvRowsParallel(out, x, ws[i%copies], rows, cols)
			}
			n := 300
			if rows*cols > 4_000_000 {
				n = 60
			}
			t0 := time.Now()
			for i := 0; i < n; i++ {
				GemvRowsParallel(out, x, ws[i%copies], rows, cols)
			}
			el := time.Since(t0)
			f32PerCall := el / time.Duration(n)
			gbs := float64(perCall) * float64(n) / el.Seconds() / 1e9

			// BF16 weights (same values truncated to BF16) through the parity-safe
			// inline-widen parallel path; the call deinterleaves x internally, so
			// this captures the real per-call overhead too.
			wbf := make([][]uint16, copies)
			for c := range wbf {
				wbf[c] = make([]uint16, rows*cols)
				for i := range ws[c] {
					wbf[c][i] = uint16(math.Float32bits(ws[c][i]) >> 16)
				}
			}
			for i := 0; i < 16; i++ {
				GemvRowsBF16Parallel(out, x, wbf[i%copies], rows, cols)
			}
			t1 := time.Now()
			for i := 0; i < n; i++ {
				GemvRowsBF16Parallel(out, x, wbf[i%copies], rows, cols)
			}
			elB := time.Since(t1)
			bf16PerCall := elB / time.Duration(n)
			perCallB := int64(rows*cols*2 + cols*4 + rows*4)
			gbsB := float64(perCallB) * float64(n) / elB.Seconds() / 1e9

			fmt.Printf("gp=%2d rows=%5d cols=%5d: F32 %6.2f GB/s (%9s) | BF16 %6.2f GB/s (%9s) | BF16/F32 %.2fx\n",
				gp, rows, cols, gbs, f32PerCall.Round(time.Microsecond), gbsB, bf16PerCall.Round(time.Microsecond), float64(bf16PerCall)/float64(f32PerCall))
		}
		runtime.GOMAXPROCS(old)
	}
}
