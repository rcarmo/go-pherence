package simd

import (
	"math"
	"math/rand"
	"testing"
)

// convDW9Ref is the scalar reference: exactly the loop the model package's
// depthwiseSilu falls back to (taps in ascending j, bias added last).
func convDW9Ref(dst, src, kern, bias []float32, rows, width int) {
	for r := 0; r < rows; r++ {
		for c := 0; c < width; c++ {
			var s float32
			for j := 0; j < 9; j++ {
				tt := r + j - 4
				if tt < 0 || tt >= rows {
					continue
				}
				s += src[tt*width+c] * kern[c*9+j]
			}
			dst[r*width+c] = s + bias[c]
		}
	}
}

func TestConvDW9Bitwise(t *testing.T) {
	if !HasConvDWAsm {
		t.Skip("no conv DW9 asm on this architecture")
	}
	rng := rand.New(rand.NewSource(7))
	for _, width := range []int{32, 64, 128, 1280} {
		for _, rows := range []int{9, 10, 16, 33, 100} {
			kern := make([]float32, width*9)
			bias := make([]float32, width)
			src := make([]float32, rows*width)
			for i := range kern {
				kern[i] = float32(rng.NormFloat64())
			}
			for i := range bias {
				bias[i] = float32(rng.NormFloat64())
			}
			for i := range src {
				src[i] = float32(rng.NormFloat64())
			}
			kernT := make([]float32, 9*width)
			for c := 0; c < width; c++ {
				for j := 0; j < 9; j++ {
					kernT[j*width+c] = kern[c*9+j]
				}
			}
			want := make([]float32, rows*width)
			convDW9Ref(want, src, kern, bias, rows, width)
			got := make([]float32, rows*width)
			if !ConvDW9To(got, src, kernT, bias, rows, width) {
				t.Fatalf("width=%d rows=%d: ConvDW9To returned false", width, rows)
			}
			for i := range got {
				if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
					t.Fatalf("width=%d rows=%d: mismatch at %d: got %v want %v",
						width, rows, i, got[i], want[i])
				}
			}
		}
	}
}

func TestConvDW9Rejects(t *testing.T) {
	if !HasConvDWAsm {
		t.Skip("no conv DW9 asm on this architecture")
	}
	dst := make([]float32, 9*32)
	src := make([]float32, 9*32)
	kernT := make([]float32, 9*32)
	bias := make([]float32, 32)
	// rows < 9
	if ConvDW9To(dst, src, kernT, bias, 8, 32) {
		t.Error("rows=8: expected false")
	}
	// width not a multiple of 32
	if ConvDW9To(dst, src[:8*33], kernT, bias, 9, 33) {
		t.Error("width=33: expected false")
	}
	// short dst
	if ConvDW9To(dst[:8*32], src, kernT, bias, 9, 32) {
		t.Error("short dst: expected false")
	}
	// short kernT
	if ConvDW9To(dst, src, kernT[:8*32], bias, 9, 32) {
		t.Error("short kernT: expected false")
	}
	// happy path still works
	if !ConvDW9To(dst, src, kernT, bias, 9, 32) {
		t.Error("9x32: expected true")
	}
}

func TestSiLUFinishToBitwise(t *testing.T) {
	if !HasDivOnePlusAsm {
		t.Skip("no div-one-plus asm on this architecture")
	}
	rng := rand.New(rand.NewSource(11))
	for _, n := range []int{1, 3, 4, 8, 13, 1000} {
		x := make([]float32, n)
		exp := make([]float32, n)
		for i := range x {
			switch i % 5 {
			case 0:
				x[i] = 0 // exact
			case 1:
				x[i] = float32(rng.NormFloat64() * 30)
			case 2:
				x[i] = -float32(rng.NormFloat64() * 30)
			case 3:
				x[i] = float32(rng.NormFloat64()) * 1e-30 // tiny, near-subnormal outputs
			default:
				x[i] = float32(rng.NormFloat64())
			}
			exp[i] = float32(math.Exp(float64(-math.Abs(float64(x[i])))))
		}
		want := make([]float32, n)
		for i := range x {
			want[i] = x[i] / (1 + exp[i])
		}
		got := make([]float32, n)
		copy(got, x)
		if !SiLUFinishTo(got, exp) {
			t.Fatalf("n=%d: SiLUFinishTo returned false", n)
		}
		for i := range got {
			if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
				t.Fatalf("n=%d: mismatch at %d: got %v want %v", n, i, got[i], want[i])
			}
		}
	}
	// length mismatch -> false
	if SiLUFinishTo(make([]float32, 4), make([]float32, 5)) {
		t.Error("length mismatch: expected false")
	}
}
