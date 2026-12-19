package simd

import (
	"fmt"
	"math"
	"runtime"
	"testing"

	"github.com/rcarmo/go-pherence/half"
)

func TestGemvBF16EightRowTails(t *testing.T) {
	var maxAbs, maxRelative, squaredError float64
	var samples, scheduleDifferences int
	for _, cols := range []int{1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 127, 128, 129, 512, 1024, 4096} {
		for rows := 1; rows <= 17; rows++ {
			x := make([]float32, cols+1)[1:] // unaligned loads
			w := make([]uint16, rows*cols+1)[1:]
			for i := range x {
				x[i] = float32(math.Sin(float64(i+3)*0.37) * math.Pow(2, float64(i%9-4)))
			}
			for i := range w {
				w[i] = half.F32ToBF16(float32(math.Cos(float64(i+7)*0.19) * math.Pow(2, float64(i%7-3))))
			}
			out := make([]float32, rows+2)
			out[0], out[rows+1] = -99, 99
			if !GemvRowsBF16(out[1:rows+1], x, w, rows, cols) {
				t.Fatal("valid shape rejected")
			}
			for r, got := range out[1 : rows+1] {
				var want, sumAbs float64
				for k, xv := range x {
					product := float64(half.BF16ToF32(w[r*cols+k])) * float64(xv)
					want += product
					sumAbs += math.Abs(product)
				}
				// Independent F64 reference; eight-lane F32 FMA accumulation
				// roundoff grows with per-lane depth. No generated-signal gate.
				tol := 1e-6 + (float64(cols)/8+4)*math.Ldexp(1, -24)*sumAbs
				if math.IsNaN(float64(got)) || math.IsInf(float64(got), 0) {
					t.Fatalf("nonfinite output rows=%d cols=%d row=%d got=%g", rows, cols, r, got)
				}
				diff := math.Abs(float64(got) - want)
				maxAbs = math.Max(maxAbs, diff)
				maxRelative = math.Max(maxRelative, diff/math.Max(1, math.Abs(want)))
				squaredError += diff * diff
				samples++
				if diff > tol {
					t.Fatalf("rows=%d cols=%d row=%d got=%g want=%g tol=%g", rows, cols, r, got, want, tol)
				}
			}
			if out[0] != -99 || out[rows+1] != 99 {
				t.Fatal("output sentinel overwritten")
			}
			if cols >= 8 && rows >= 8 && HasVecAsm && gemvRowsBF16x8(out[1:9], w, x, cols) {
				for r := 0; r < 8; r += 4 {
					a, b, c, d := bf16DotF32x4(w[r*cols:(r+4)*cols], x, cols)
					for j, want := range []float32{a, b, c, d} {
						// Schedule identity is diagnostic only; independent F64
						// numerical error above is the acceptance gate.
						if math.Float32bits(out[1+r+j]) != math.Float32bits(want) {
							scheduleDifferences++
						}
					}
				}
			}
		}
	}
	// Sentinels check writes only; this is not a guard-page/read-overrun proof.
	t.Logf("F64 reference: samples=%d max_abs=%g max_relative=%g rms=%g x4_schedule_differences=%d", samples, maxAbs, maxRelative, math.Sqrt(squaredError/float64(samples)), scheduleDifferences)
}

func TestGemvBF16EightRowFallbackAndReject(t *testing.T) {
	old := HasVecAsm
	defer func() { HasVecAsm = old }()
	HasVecAsm = false
	out, x, w := make([]float32, 9), make([]float32, 17), make([]uint16, 9*17)
	for i := range x {
		x[i] = float32(i) / 16
	}
	for i := range w {
		w[i] = half.F32ToBF16(float32(i%7) / 16)
	}
	if !GemvRowsBF16(out, x, w, 9, 17) {
		t.Fatal("fallback rejected")
	}
	for r, got := range out {
		if want := BF16DotF32(w[r*17:(r+1)*17], x); got != want {
			t.Fatalf("fallback row=%d got=%g want=%g", r, got, want)
		}
	}
	if GemvRowsBF16(out[:8], x, w, 9, 17) || GemvRowsBF16(out, x[:16], w, 9, 17) || GemvRowsBF16(out, x, w[:152], 9, 17) || GemvRowsBF16(out, x, w, 0, 17) || GemvRowsBF16(out, x, w, 9, int(^uint(0)>>1)) {
		t.Fatal("malformed/overflow shape accepted")
	}
}

func TestGemvBF16EightRowParallelHonorsVecGate(t *testing.T) {
	oldVec, oldProcs := HasVecAsm, runtime.GOMAXPROCS(2)
	defer func() { HasVecAsm, _ = oldVec, runtime.GOMAXPROCS(oldProcs) }()
	HasVecAsm = false
	const rows, cols = 512, 16
	out, x, w := make([]float32, rows), make([]float32, cols), make([]uint16, rows*cols)
	for i := range x {
		x[i] = float32(i) / 16
	}
	for i := range w {
		w[i] = half.F32ToBF16(float32(i%7) / 16)
	}
	if !GemvRowsBF16Parallel(out, x, w, rows, cols) {
		t.Fatal("parallel fallback rejected")
	}
	for r, got := range out {
		if want := BF16DotF32(w[r*cols:(r+1)*cols], x); got != want {
			t.Fatalf("fallback row=%d got=%g want=%g", r, got, want)
		}
	}
}

func BenchmarkBF16EightRowGEMV(b *testing.B) {
	for _, shape := range [][2]int{{512, 512}, {1024, 1024}, {3072, 1024}, {4096, 1024}, {1024, 4096}} {
		rows, cols := shape[0], shape[1]
		x, w, out := make([]float32, cols), make([]uint16, rows*cols), make([]float32, rows)
		for i := range x {
			x[i] = float32(i%23-11) / 16
		}
		for i := range w {
			w[i] = half.F32ToBF16(float32(i%29-14) / 32)
		}
		for _, mode := range []string{"x4", "dispatch"} {
			b.Run(fmt.Sprintf("%dx%d/%s", rows, cols, mode), func(b *testing.B) {
				b.ReportAllocs()
				b.SetBytes(int64(2 * len(w)))
				for b.Loop() {
					if mode == "dispatch" {
						GemvRowsBF16(out, x, w, rows, cols)
					} else {
						for r := 0; r < rows; r += 4 {
							out[r], out[r+1], out[r+2], out[r+3] = bf16DotF32x4(w[r*cols:(r+4)*cols], x, cols)
						}
					}
				}
			})
		}
	}
}
