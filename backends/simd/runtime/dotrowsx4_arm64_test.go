//go:build arm64

package simd

import (
	"math"
	"math/rand"
	"testing"
)

// TestDotRowsx4Arm64BitExact verifies the arm64 interleaved kernel is
// bit-identical to four independent Sdot calls across main-loop, tail, and
// remainder shapes. gemvRowsDense and gemmRowsParallelDots rely on this for
// decode parity, so any drift fails here rather than in a transcript.
func TestDotRowsx4Arm64BitExact(t *testing.T) {
	if !HasDotAsm {
		t.Skip("dot asm unavailable on this arm64 runtime")
	}
	rng := rand.New(rand.NewSource(20261213))
	colsList := []int{1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16, 17, 20, 24, 31,
		32, 33, 40, 63, 64, 65, 68, 100, 127, 128, 129, 200, 255, 256, 257,
		500, 511, 512, 513, 1000, 1023, 1024, 1025, 2048, 2049, 4096, 4097}
	for _, cols := range colsList {
		w := make([]float32, 4*cols)
		x := make([]float32, cols)
		for i := range w {
			w[i] = rng.Float32()*2 - 1
		}
		for i := range x {
			x[i] = rng.Float32()*2 - 1
		}
		g0, g1, g2, g3 := dotRowsx4(w, x, cols)
		want := [4]float32{
			Sdot(x, w[:cols]),
			Sdot(x, w[cols:2*cols]),
			Sdot(x, w[2*cols:3*cols]),
			Sdot(x, w[3*cols:]),
		}
		got := [4]float32{g0, g1, g2, g3}
		for i := range got {
			if got[i] != want[i] {
				t.Fatalf("cols=%d row%d not bit-exact: got %v (%#08x) want %v (%#08x)",
					cols, i, got[i], math.Float32bits(got[i]), want[i], math.Float32bits(want[i]))
			}
		}
	}
}
