package cohereasrv2

import (
	"math"

	simd "github.com/rcarmo/go-pherence/backends/simd/runtime"
)

// This file contains the small elementwise and reduction kernels used by the
// encoder. Everything delegates to the shared SIMD runtime (NEON/AVX2 assembly
// with checked scalar fallbacks) so the model package never duplicates kernel
// implementations and never gains architecture-specific assembly of its own.

// rmsNormRow computes y = w * x / sqrt(mean(x^2)+eps) for one row in place.
// It dispatches to the runtime RMSNorm kernel (NEON on arm64, AVX2 on amd64,
// checked scalar otherwise).
func rmsNormRow(x, w []float32, eps float32) {
	simd.RMSNormTo(x, w, eps)
}

// rmsNormNoScaleRow computes x / sqrt(mean(x^2)+eps) in place (weight=1).
func rmsNormNoScaleRow(x []float32, eps float32) {
	simd.RMSNormNoScaleTo(x, eps)
}

// vecAddRows computes dst = a + b elementwise via the checked runtime kernel.
func vecAddRows(dst, a, b []float32) {
	simd.VecAddTo(dst, a, b)
}

// vecScaleAddRows computes dst = a + scale*b elementwise.
func vecScaleAddRows(dst, a, b []float32, scale float32) {
	simd.VecScaleAddTo(dst, a, b, scale)
}

// siluRow computes dst[i] = a[i] * sigmoid(a[i]) in place.
func siluRow(x []float32) {
	siluScalar(x)
}

func siluScalar(x []float32) {
	for i, v := range x {
		x[i] = v / (1 + float32(math.Exp(float64(-v))))
	}
}

// siluMulRow computes dst = silu(a) * b elementwise via the runtime kernel.
func siluMulRow(dst, a, b []float32) {
	simd.VecSiLUMul(dst, a, b)
}

// siluInPlace computes x[i] = silu(x[i]) through the runtime exp kernel:
// negate, bounded SIMD exp, then divide — the same op order as the
// depthwiseSilu and SiLUMulExpTo live paths. The scalar fallback keeps the
// siluF32 reciprocal form. Work is chunked over a stack scratch so callers
// do not need a large auxiliary buffer.
func siluInPlace(x []float32) {
	const block = 4096
	// Blocks are independent (each reads/writes only its own x range plus a
	// goroutine-local scratch), so the block range is split across workers —
	// bit-identical at any worker count. Each worker owns its scratch copy.
	nblocks := (len(x) + block - 1) / block
	parallelRows(nblocks, 4, func(b0, b1 int) {
		var scratch [block]float32
		for b := b0; b < b1; b++ {
			off := b * block
			end := off + block
			if end > len(x) {
				end = len(x)
			}
			xb := x[off:end]
			sc := scratch[:len(xb)]
			if simd.VecScaleTo(sc, xb, -1) && simd.ExpF32To(sc, sc) {
				if simd.SiLUFinishTo(xb, sc) {
					continue
				}
				for i, v := range xb {
					xb[i] = v / (1 + sc[i])
				}
				continue
			}
			for i, v := range xb {
				xb[i] = siluF32(v)
			}
		}
	})
}

// softmaxRow computes in-place softmax over x[0:n] with max subtraction.
func softmaxRow(x []float32, n int) {
	if n <= 0 {
		return
	}
	maxV := x[0]
	for i := 1; i < n; i++ {
		if x[i] > maxV {
			maxV = x[i]
		}
	}
	var sum float32
	for i := 0; i < n; i++ {
		v := float32(math.Exp(float64(x[i] - maxV)))
		x[i] = v
		sum += v
	}
	inv := float32(1) / sum
	for i := 0; i < n; i++ {
		x[i] *= inv
	}
}

// applyRoPE applies rotary position embedding to one head's q or k vector of
// length headDim at position pos, using the standard theta convention
// (inverse frequencies theta^(-2i/headDim), pairs (i, i+headDim/2)).
func applyRoPE(x []float32, pos int, headDim int, theta float64) {
	half := headDim / 2
	for i := 0; i < half; i++ {
		freq := math.Pow(theta, -float64(2*i)/float64(headDim)) * float64(pos)
		cos := float32(math.Cos(freq))
		sin := float32(math.Sin(freq))
		xi, xiHalf := x[i], x[i+half]
		x[i] = xi*cos - xiHalf*sin
		x[i+half] = xi*sin + xiHalf*cos
	}
}

// ropeInvFreq precomputes inverse frequency table for headDim at theta.
func ropeInvFreq(headDim int, theta float64) []float32 {
	half := headDim / 2
	freqs := make([]float32, half)
	for i := 0; i < half; i++ {
		freqs[i] = float32(math.Pow(theta, -float64(2*i)/float64(headDim)))
	}
	return freqs
}

// applyRoPEFreq applies RoPE using a precomputed inverse-frequency table.
func applyRoPEFreq(x, freqs []float32, pos int, headDim int) {
	half := headDim / 2
	for i := 0; i < half; i++ {
		freq := float64(freqs[i]) * float64(pos)
		cos := float32(math.Cos(freq))
		sin := float32(math.Sin(freq))
		xi, xiHalf := x[i], x[i+half]
		x[i] = xi*cos - xiHalf*sin
		x[i+half] = xi*sin + xiHalf*cos
	}
}

// gemvRow computes out = W * x for one row-major weight matrix W [out,in] and
// vector x [in]. It uses the runtime dense GEMV (NEON/AVX2 dot kernels with
// scalar fallback) and falls back to a checked scalar loop on failure.
func gemvRow(out, x, w []float32, rows, cols int) bool {
	if simd.GemvRows(out, x, w, rows, cols) {
		return true
	}
	if len(out) < rows || len(x) < cols || len(w) < rows*cols {
		return false
	}
	for r := 0; r < rows; r++ {
		var acc float32
		row := w[r*cols : (r+1)*cols]
		for c, xv := range x {
			acc += row[c] * xv
		}
		out[r] = acc
	}
	return true
}

// gemvParallel computes out = W * x using the runtime parallel GEMV for large
// matrices (encoder projections); small matrices use gemvRow.
func gemvParallel(out, x, w []float32, rows, cols int) bool {
	if rows >= 256 && simd.GemvRowsParallel(out, x, w, rows, cols) {
		return true
	}
	return gemvRow(out, x, w, rows, cols)
}

// linearForward computes out[m] = W[m,k] * x[k] + bias[m] for a row-major
// [m,k] weight. bias may be nil.
func linearForward(out, x, w, bias []float32, m, k int) bool {
	if !gemvParallel(out, x, w, m, k) {
		return false
	}
	if bias != nil {
		if len(bias) < m {
			return false
		}
		for i := 0; i < m; i++ {
			out[i] += bias[i]
		}
	}
	return true
}
