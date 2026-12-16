//go:build arm64

package simd

import (
	"math"
	"math/rand"
	"testing"
)

func bf16TruncF32(f float32) uint16 { return uint16(math.Float32bits(f) >> 16) }

func bf16ToFloat32(u uint16) float32 { return math.Float32frombits(uint32(u) << 16) }

// TestBF16Gemv8xAsmParity verifies the 8-row NEON kernel against an exact
// float64 reference: products of BF16-widened weights and F32 activations are
// exact in float64, so only the kernel's F32 accumulation order can deviate.
func TestBF16Gemv8xAsmParity(t *testing.T) {
	rng := rand.New(rand.NewSource(42))
	for _, cols := range []int{8, 64, 320} {
		const rows = 8
		wf := make([]float32, rows*cols)
		w := make([]uint16, rows*cols)
		x := make([]float32, cols)
		for i := range wf {
			wf[i] = rng.Float32()*4 - 2
			w[i] = bf16TruncF32(wf[i])
		}
		for i := range x {
			x[i] = rng.Float32()*4 - 2
		}
		half := cols / 2
		xe := make([]float32, half)
		xo := make([]float32, half)
		for i := 0; i < half; i++ {
			xe[i] = x[2*i]
			xo[i] = x[2*i+1]
		}
		got := make([]float32, rows)
		bf16GemvRows8xAsm(got, w, xe, xo, half)
		for r := 0; r < rows; r++ {
			var want float64
			for c := 0; c < cols; c++ {
				want += float64(bf16ToFloat32(w[r*cols+c])) * float64(x[c])
			}
			g := float64(got[r])
			tol := 1e-4 * math.Max(1.0, math.Abs(want))
			if math.Abs(g-want) > tol {
				t.Fatalf("cols=%d row=%d: got %v want %v (diff %v)", cols, r, got[r], want, math.Abs(g-want))
			}
		}
	}
}

// TestGemvRowsBF16ParallelFastParity compares the parallel fast path against
// the serial GemvRowsBF16 reference. Accumulation order differs (even/odd
// split, 4-lane vectors), so a rounding tolerance applies; {260, 64} covers
// worker chunks with 4-row and 1-row remainders, and cols=63 falls back to
// the generic path (must match the reference exactly).
func TestGemvRowsBF16ParallelFastParity(t *testing.T) {
	rng := rand.New(rand.NewSource(7))
	for _, tc := range []struct {
		rows, cols int
		exact      bool
	}{
		{256, 64, false},
		{260, 64, false},
		{300, 3072, false},
		{1024, 8192, false},
		{300, 63, true},
	} {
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
		ref := make([]float32, tc.rows)
		if !GemvRowsBF16(ref, x, w, tc.rows, tc.cols) {
			t.Fatalf("rows=%d cols=%d: GemvRowsBF16 rejected", tc.rows, tc.cols)
		}
		got := make([]float32, tc.rows)
		if !GemvRowsBF16Parallel(got, x, w, tc.rows, tc.cols) {
			t.Fatalf("rows=%d cols=%d: GemvRowsBF16Parallel rejected", tc.rows, tc.cols)
		}
		for r := 0; r < tc.rows; r++ {
			diff := math.Abs(float64(got[r] - ref[r]))
			tol := 1e-3 * math.Max(1.0, math.Abs(float64(ref[r])))
			if tc.exact {
				if got[r] != ref[r] {
					t.Fatalf("rows=%d cols=%d row=%d: exact mismatch got %v want %v", tc.rows, tc.cols, r, got[r], ref[r])
				}
				continue
			}
			if diff > tol {
				t.Fatalf("rows=%d cols=%d row=%d: got %v want %v (diff %v)", tc.rows, tc.cols, r, got[r], ref[r], diff)
			}
		}
	}
}

// TestBF16Gemv8xStructured checks row-pointer mapping and accumulation with
// controlled inputs (asserted, not logged).
func TestBF16Gemv8xStructured(t *testing.T) {
	const rows, cols = 8, 8
	half := cols / 2
	xe := make([]float32, half)
	xo := make([]float32, half)

	// Case A: x = [1,0,...] -> out[r] = w[r,0] = r+1.
	w := make([]uint16, rows*cols)
	for r := 0; r < rows; r++ {
		w[r*cols] = bf16TruncF32(float32(r + 1))
	}
	xe[0], xo[0] = 1, 0
	got := make([]float32, rows)
	bf16GemvRows8xAsm(got, w, xe, xo, half)
	for r := 0; r < rows; r++ {
		if got[r] != float32(r+1) {
			t.Fatalf("A: row %d got %v want %d", r, got[r], r+1)
		}
	}

	// Case B: x = [0,1,0,...] -> out[r] = w[r,1] = 10+r.
	for r := 0; r < rows; r++ {
		w[r*cols] = 0
		w[r*cols+1] = bf16TruncF32(float32(10 + r))
	}
	xe[0], xo[0] = 0, 1
	bf16GemvRows8xAsm(got, w, xe, xo, half)
	for r := 0; r < rows; r++ {
		if got[r] != float32(10+r) {
			t.Fatalf("B: row %d got %v want %d", r, got[r], 10+r)
		}
	}

	// Case C: w row r = const (r+1), x all ones -> out[r] = 8*(r+1).
	for r := 0; r < rows; r++ {
		v := bf16TruncF32(float32(r + 1))
		for c := 0; c < cols; c++ {
			w[r*cols+c] = v
		}
	}
	for i := 0; i < half; i++ {
		xe[i], xo[i] = 1, 1
	}
	bf16GemvRows8xAsm(got, w, xe, xo, half)
	for r := 0; r < rows; r++ {
		if want := float32(8 * (r + 1)); got[r] != want {
			t.Fatalf("C: row %d got %v want %v", r, got[r], want)
		}
	}
}

// TestBF16Gemv8xSingleRow isolates one output row at a time: row r set to
// const (r+1), all other rows zero, x all ones -> out = [8, 16, ..., 64] with
// the value only at index r. Regression cover for per-row store mapping
// (the F4/V4 scalar-aliasing bug showed up here first).
func TestBF16Gemv8xSingleRow(t *testing.T) {
	const rows, cols = 8, 8
	half := cols / 2
	xe := make([]float32, half)
	xo := make([]float32, half)
	for i := 0; i < half; i++ {
		xe[i], xo[i] = 1, 1
	}
	for target := 0; target < rows; target++ {
		w := make([]uint16, rows*cols)
		v := bf16TruncF32(float32(target + 1))
		for c := 0; c < cols; c++ {
			w[target*cols+c] = v
		}
		got := make([]float32, rows)
		bf16GemvRows8xAsm(got, w, xe, xo, half)
		for r := 0; r < rows; r++ {
			want := float32(0)
			if r == target {
				want = float32(8 * (target + 1))
			}
			if got[r] != want {
				t.Fatalf("target=%d: row %d got %v want %v (slots %v)", target, r, got[r], want, got)
			}
		}
	}
}
