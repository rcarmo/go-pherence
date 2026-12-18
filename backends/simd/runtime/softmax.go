package simd

import (
	"github.com/rcarmo/go-pherence/internal/checked"
	"math"
)

// SoftmaxInPlace normalizes x in-place with a numerically stable row softmax.
func SoftmaxInPlace(x []float32) bool {
	if len(x) == 0 {
		return false
	}
	mx := x[0]
	for _, v := range x[1:] {
		if v > mx {
			mx = v
		}
	}
	sum := float32(0)
	for i, v := range x {
		x[i] = float32(math.Exp(float64(v - mx)))
		sum += x[i]
	}
	if sum == 0 || math.IsNaN(float64(sum)) || math.IsInf(float64(sum), 0) {
		return false
	}
	inv := 1 / sum
	VecScale(x, x, inv)
	return true
}

// SoftmaxLastAxisTo writes a row-major last-axis softmax into out.
func SoftmaxLastAxisTo(out, x []float32, rows, cols int) bool {
	total, ok := checked.MulInt(rows, cols)
	if rows <= 0 || cols <= 0 || !ok || len(out) < total || len(x) < total {
		return false
	}
	copy(out[:total], x[:total])
	return SoftmaxRowsInPlace(out[:total], rows, cols)
}

// SoftmaxRowsInPlace normalizes a row-major [rows, cols] matrix in-place.
func SoftmaxRowsInPlace(x []float32, rows, cols int) bool {
	total, ok := checked.MulInt(rows, cols)
	if rows <= 0 || cols <= 0 || !ok || len(x) < total {
		return false
	}
	for r := 0; r < rows; r++ {
		if !SoftmaxInPlace(x[r*cols : (r+1)*cols]) {
			return false
		}
	}
	return true
}

// SoftmaxRowsSIMDInPlace is SoftmaxRowsInPlace with the bounded-error SIMD exp
// kernel (SoftmaxSIMDInPlace) per row. It is NOT bitwise equivalent to
// SoftmaxRowsInPlace — callers that require exact math.Exp semantics (golden
// tests, bit-parity oracles) must keep using SoftmaxRowsInPlace. The scalar
// fallback only triggers where ExpF32To is unsupported; because the row max was
// already subtracted and softmax is shift-invariant, falling back to
// SoftmaxInPlace on the shifted row still yields softmax(original).
func SoftmaxRowsSIMDInPlace(x []float32, rows, cols int) bool {
	total, ok := checked.MulInt(rows, cols)
	if rows <= 0 || cols <= 0 || !ok || len(x) < total {
		return false
	}
	for r := 0; r < rows; r++ {
		row := x[r*cols : (r+1)*cols]
		if !SoftmaxSIMDInPlace(row) && !SoftmaxInPlace(row) {
			return false
		}
	}
	return true
}
