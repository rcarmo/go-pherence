package simd

import (
	"github.com/rcarmo/go-pherence/internal/checked"
	"math"

	"github.com/rcarmo/go-pherence/backends/simd/kernels"
)

func GQAAttention(q, kCache, vCache []float32, seqLen, numHeads, numKVHeads, headDim int) []float32 {
	if headDim <= 0 {
		return nil
	}
	return GQAAttentionScale(q, kCache, vCache, seqLen, numHeads, numKVHeads, headDim, float32(1.0/math.Sqrt(float64(headDim))))
}

// GQAAttentionChecked allocates output with the standard 1/sqrt(headDim)
// scale and reports malformed inputs.
func GQAAttentionChecked(q, kCache, vCache []float32, seqLen, numHeads, numKVHeads, headDim int) ([]float32, bool) {
	if headDim <= 0 {
		return nil, false
	}
	return GQAAttentionScaleChecked(q, kCache, vCache, seqLen, numHeads, numKVHeads, headDim, float32(1.0/math.Sqrt(float64(headDim))))
}

func GQAAttentionScale(q, kCache, vCache []float32, seqLen, numHeads, numKVHeads, headDim int, scale float32) []float32 {
	if numHeads <= 0 || headDim <= 0 {
		return nil
	}
	out := make([]float32, numHeads*headDim)
	if seqLen <= 0 {
		return out
	}
	scores := make([]float32, seqLen)
	GQAAttentionScaleInto(out, scores, q, kCache, vCache, seqLen, numHeads, numKVHeads, headDim, scale)
	return out
}

// GQAAttentionScaleChecked allocates output and reports malformed inputs.
func GQAAttentionScaleChecked(q, kCache, vCache []float32, seqLen, numHeads, numKVHeads, headDim int, scale float32) ([]float32, bool) {
	h, ok := checked.MulInt(numHeads, headDim)
	if seqLen < 0 || numHeads <= 0 || numKVHeads <= 0 || headDim <= 0 || numHeads%numKVHeads != 0 || !ok {
		return nil, false
	}
	out := make([]float32, h)
	if seqLen == 0 {
		return out, true
	}
	if len(q) < h {
		return nil, false
	}
	scores := make([]float32, seqLen)
	if !GQAAttentionScaleTo(out, scores, q, kCache, vCache, seqLen, numHeads, numKVHeads, headDim, scale) {
		return nil, false
	}
	return out, true
}

// GQAAttentionScaleInto computes grouped-query attention into caller-owned
// buffers. It preserves the historical no-op-on-malformed-input behavior.
func GQAAttentionScaleInto(out, scores, q, kCache, vCache []float32, seqLen, numHeads, numKVHeads, headDim int, scale float32) {
	if !gqaAttentionScaleIntoSIMD(out, scores, q, kCache, vCache, seqLen, numHeads, numKVHeads, headDim, scale) {
		kernels.GQAAttentionScaleInto(out, scores, q, kCache, vCache, seqLen, numHeads, numKVHeads, headDim, scale, Sdot, Saxpy)
	}
}

// GQAAttentionScaleTo computes grouped-query attention into caller-owned
// buffers and reports malformed inputs.
func GQAAttentionScaleTo(out, scores, q, kCache, vCache []float32, seqLen, numHeads, numKVHeads, headDim int, scale float32) bool {
	if seqLen <= 0 || numHeads <= 0 || numKVHeads <= 0 || headDim <= 0 || numHeads%numKVHeads != 0 {
		return false
	}
	h, okH := checked.MulInt(numHeads, headDim)
	kvDim, okKV := checked.MulInt(numKVHeads, headDim)
	kvTotal, okTotal := checked.MulInt(seqLen, kvDim)
	if !okH || !okKV || !okTotal || len(out) < h || len(scores) < seqLen || len(q) < h || len(kCache) < kvTotal || len(vCache) < kvTotal {
		return false
	}
	return gqaAttentionScaleIntoSIMD(out[:h], scores[:seqLen], q[:h], kCache[:kvTotal], vCache[:kvTotal], seqLen, numHeads, numKVHeads, headDim, scale)
}

func gqaAttentionScaleIntoSIMD(out, scores, q, kCache, vCache []float32, seqLen, numHeads, numKVHeads, headDim int, scale float32) bool {
	if seqLen <= 0 || numHeads <= 0 || numKVHeads <= 0 || headDim <= 0 || numHeads%numKVHeads != 0 {
		return false
	}
	h, okH := checked.MulInt(numHeads, headDim)
	kvDim, okKV := checked.MulInt(numKVHeads, headDim)
	kvTotal, okTotal := checked.MulInt(seqLen, kvDim)
	if !okH || !okKV || !okTotal || len(out) < h || len(scores) < seqLen || len(q) < h || len(kCache) < kvTotal || len(vCache) < kvTotal {
		return false
	}
	headsPerKV := numHeads / numKVHeads
	out = out[:h]
	clear(out)
	scores = scores[:seqLen]
	for head := 0; head < numHeads; head++ {
		kvHead := head / headsPerKV
		qHead := q[head*headDim : (head+1)*headDim]
		for t := 0; t < seqLen; t++ {
			kHead := kCache[t*kvDim+kvHead*headDim : t*kvDim+(kvHead+1)*headDim]
			scores[t] = Sdot(qHead, kHead) * scale
		}
		if !SoftmaxSIMDInPlace(scores) {
			return false
		}
		outHead := out[head*headDim : (head+1)*headDim]
		for t := 0; t < seqLen; t++ {
			vHead := vCache[t*kvDim+kvHead*headDim : t*kvDim+(kvHead+1)*headDim]
			VecScaleAdd(outHead, outHead, vHead, scores[t])
		}
	}
	return true
}
