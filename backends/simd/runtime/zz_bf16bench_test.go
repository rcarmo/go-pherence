//go:build arm64

package simd

import (
	"math/rand"
	"testing"
)

// BenchBF16Kernel8x compares the 8-row BF16 NEON kernel against the F32
// dotRowsx8 path on decode-representative shapes. Weights are BF16-truncated
// so both paths do equivalent numeric work.
func BenchmarkBF16Kernel8x(b *testing.B) {
	rng := rand.New(rand.NewSource(1))
	for _, tc := range []struct{ rows, cols int }{
		{3072, 3072},   // qkv/o projections (fused qkv is 3072x5120; per-proj here)
		{3072, 8192},   // gate/up
		{8192, 3072},   // down
		{200064, 3072}, // lm head
	} {
		b.Run("", func(b *testing.B) {
			wf := make([]float32, tc.rows*tc.cols)
			w := make([]uint16, tc.rows*tc.cols)
			x := make([]float32, tc.cols)
			for i := range wf {
				wf[i] = rng.Float32()*4 - 2
				w[i] = bf16TruncF32(wf[i])
			}
			for i := range x {
				x[i] = rng.Float32()*4 - 2
			}
			half := tc.cols / 2
			xe := make([]float32, half)
			xo := make([]float32, half)
			for i := 0; i < half; i++ {
				xe[i] = x[2*i]
				xo[i] = x[2*i+1]
			}
			out := make([]float32, tc.rows)
			b.SetBytes(int64(tc.rows * tc.cols * 2)) // BF16 bytes touched per call
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				row := 0
				for ; row+8 <= tc.rows; row += 8 {
					bf16GemvRows8xAsm(out[row:row+8], w[row*tc.cols:(row+8)*tc.cols], xe, xo, half)
				}
			}
		})
	}
}

func BenchmarkF32Kernel8x(b *testing.B) {
	rng := rand.New(rand.NewSource(1))
	for _, tc := range []struct{ rows, cols int }{
		{3072, 3072},
		{3072, 8192},
		{8192, 3072},
		{200064, 3072},
	} {
		b.Run("", func(b *testing.B) {
			w := make([]float32, tc.rows*tc.cols)
			x := make([]float32, tc.cols)
			for i := range w {
				w[i] = rng.Float32()*4 - 2
			}
			for i := range x {
				x[i] = rng.Float32()*4 - 2
			}
			out := make([]float32, tc.rows)
			b.SetBytes(int64(tc.rows * tc.cols * 4))
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				gemvRowsDense(out, x, w, tc.rows, tc.cols)
			}
		})
	}
}

// BenchmarkParallelPath compares the full parallel entry points (what the
// model actually calls) at decode shapes, under the real GOMAXPROCS.
func BenchmarkParallelPath(b *testing.B) {
	rng := rand.New(rand.NewSource(1))
	for _, tc := range []struct{ rows, cols int }{
		{3072, 3072},
		{3072, 8192},
		{200064, 3072},
	} {
		b.Run("", func(b *testing.B) {
			wf := make([]float32, tc.rows*tc.cols)
			w := make([]uint16, tc.rows*tc.cols)
			x := make([]float32, tc.cols)
			for i := range wf {
				wf[i] = rng.Float32()*4 - 2
				w[i] = bf16TruncF32(wf[i])
			}
			for i := range x {
				x[i] = rng.Float32()*4 - 2
			}
			out := make([]float32, tc.rows)
			b.SetBytes(int64(tc.rows * tc.cols * 2))
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if !GemvRowsBF16Parallel(out, x, w, tc.rows, tc.cols) {
					b.Fatal("rejected")
				}
			}
		})
	}
}

func BenchmarkParallelPathF32(b *testing.B) {
	rng := rand.New(rand.NewSource(1))
	for _, tc := range []struct{ rows, cols int }{
		{3072, 3072},
		{3072, 8192},
		{200064, 3072},
	} {
		b.Run("", func(b *testing.B) {
			w := make([]float32, tc.rows*tc.cols)
			x := make([]float32, tc.cols)
			for i := range w {
				w[i] = rng.Float32()*4 - 2
			}
			for i := range x {
				x[i] = rng.Float32()*4 - 2
			}
			out := make([]float32, tc.rows)
			b.SetBytes(int64(tc.rows * tc.cols * 4))
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if !GemvRowsParallel(out, x, w, tc.rows, tc.cols) {
					b.Fatal("rejected")
				}
			}
		})
	}
}
