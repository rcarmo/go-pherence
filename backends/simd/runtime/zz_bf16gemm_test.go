package simd

import (
	"math"
	"math/rand"
	"os"
	"testing"
)

// zzBF16GemmShapes are the encoder GEMM shapes for a ~35 s segment (batch is
// the encoder frame count). rows/cols cover FFN gate/up (1280->3840), FFN down
// (3840->1280) and the attention projections (1280x1280).
func zzBF16GemmShapes() [][3]int {
	return [][3]int{
		{438, 3840, 1280},
		{438, 1280, 3840},
		{438, 1280, 1280},
		{64, 1280, 1280},
	}
}

// zzBF16GemmSetup builds a random BF16 weight matrix and its lossless F32
// widening, plus a random F32 activation batch. The F32 path consumes the
// widened weights (exactly what the checkpoint widening does today); the BF16
// path consumes the native BF16 weights.
func zzBF16GemmSetup(batch, rows, cols int, rng *rand.Rand) (x []float32, wBF []uint16, wF []float32) {
	x = make([]float32, batch*cols)
	for i := range x {
		x[i] = rng.Float32()*2 - 1
	}
	wRand := make([]float32, rows*cols)
	for i := range wRand {
		wRand[i] = rng.Float32()*2 - 1*0.05
	}
	wBF = BF16FromF32Slice(wRand)
	wF = make([]float32, rows*cols)
	for i := range wBF {
		wF[i] = math.Float32frombits(uint32(wBF[i]) << 16)
	}
	return x, wBF, wF
}

// TestGemmRowsBF16MatchesF32 verifies the BF16-weight GEMM tracks the F32
// GEMM on the same (BF16-representable) weights. Accumulation order differs, so
// results agree only within F32 rounding; this guards against gross kernel
// errors. Transcript-level parity is confirmed by the Cohere parity suite.
func TestGemmRowsBF16MatchesF32(t *testing.T) {
	if os.Getenv("SIMD_BF16_GEMM_TEST") == "" {
		t.Skip("set SIMD_BF16_GEMM_TEST=1 to run the BF16-weight GEMM kernel check")
	}
	rng := rand.New(rand.NewSource(1))
	for _, sh := range zzBF16GemmShapes() {
		batch, rows, cols := sh[0], sh[1], sh[2]
		x, wBF, wF := zzBF16GemmSetup(batch, rows, cols, rng)
		outF := make([]float32, batch*rows)
		outBF := make([]float32, batch*rows)
		if !GemmRowsParallel(outF, x, wF, batch, rows, cols) {
			t.Fatalf("GemmRowsParallel rejected shape %v", sh)
		}
		if !GemmRowsBF16Parallel(outBF, x, wBF, batch, rows, cols) {
			t.Fatalf("GemmRowsBF16Parallel rejected shape %v", sh)
		}
		bit := true
		var maxAbs, maxOut, sumAbsErr float64
		for i := range outF {
			if outF[i] != outBF[i] {
				bit = false
			}
			d := math.Abs(float64(outF[i]) - float64(outBF[i]))
			if d > maxAbs {
				maxAbs = d
			}
			if a := math.Abs(float64(outF[i])); a > maxOut {
				maxOut = a
			}
			sumAbsErr += d
		}
		meanAbsErr := sumAbsErr / float64(len(outF))
		t.Logf("shape %v bitIdentical=%v maxAbs=%.3g maxOut=%.3g maxAbs/maxOut=%.3g meanAbs=%.3g",
			sh, bit, maxAbs, maxOut, maxAbs/(maxOut+1e-12), meanAbsErr)
		// Error must be at F32-rounding scale relative to the output magnitude.
		if maxAbs > 1e-3*maxOut {
			t.Errorf("shape %v: BF16 vs F32 maxAbs %.3g exceeds 1e-3*maxOut (%.3g)", sh, maxAbs, maxOut)
		}
	}
}

func BenchmarkGemmRowsBF16(b *testing.B) {
	rng := rand.New(rand.NewSource(1))
	for _, sh := range zzBF16GemmShapes() {
		batch, rows, cols := sh[0], sh[1], sh[2]
		x, wBF, wF := zzBF16GemmSetup(batch, rows, cols, rng)
		out := make([]float32, batch*rows)
		shape := [3]int{batch, rows, cols}
		b.Run("F32prepack", func(b *testing.B) {
			packed, err := PackSgemmNTWeights(wF, rows, cols, cols)
			if err != nil {
				b.Fatalf("pack: %v", err)
			}
			b.ReportMetric(float64(len(packed)*4)/(1<<20), "packedMB")
			for i := 0; i < b.N; i++ {
				clear(out)
				SgemmNTPrepackedParallelTo(out, x, wF, packed, batch, rows, cols, 1, cols, cols, rows)
			}
		})
		b.Run("BF16", func(b *testing.B) {
			b.ReportMetric(float64(len(wBF)*2)/(1<<20), "weightMB")
			for i := 0; i < b.N; i++ {
				GemmRowsBF16Parallel(out, x, wBF, batch, rows, cols)
			}
		})
		_ = shape
	}
}
