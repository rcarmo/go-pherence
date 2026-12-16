//go:build amd64 || arm64

package simd

import (
	"sync"

	"github.com/rcarmo/go-pherence/backends/simd/kernels"
)

//go:noescape
func snrm2Asm(x []float32) float32

//go:noescape
func vecAddAsm(dst, a, b []float32)

//go:noescape
func vecMulAsm(dst, a, b []float32)

//go:noescape
func vecScaleAddAsm(dst, a, b []float32, scale float32)

//go:noescape
func vecScaleAsm(dst, a []float32, scale float32)

//go:noescape
func rmsNormAsm(x, w []float32, eps float32)

//go:noescape
func toBF16Asm(x []float32)

//go:noescape
func rmsNormNoScaleAsm(x []float32, eps float32)

//go:noescape
func bf16DotAsm(x, y []uint16) float32

//go:noescape
func bf16VecAddAsm(dst, a, b []uint16)

//go:noescape
func bf16RMSNormAsm(x, w []uint16, eps float32)

//go:noescape
func bf16WidenToF32Asm(dst []float32, src []uint16)

//go:noescape
func bf16NarrowFromF32Asm(dst []uint16, src []float32)

// Snrm2 returns sqrt(sum(x[i]*x[i])). NOT the RMS — caller divides by sqrt(n).
func Snrm2(x []float32) float32 {
	if len(x) > 0 && HasVecAsm {
		return snrm2Asm(x)
	}
	return snrm2Go(x)
}

// VecAdd computes dst[i] = a[i] + b[i] for i in 0..len(a)-1. dst may alias a.
func VecAdd(dst, a, b []float32) {
	if len(a) > 0 && len(dst) == len(a) && len(b) == len(a) && HasVecAsm {
		vecAddAsm(dst, a, b)
		return
	}
	vecAddGo(dst, a, b)
}

// VecMul computes dst[i] = a[i] * b[i]. dst may alias a.
func VecMul(dst, a, b []float32) {
	if len(a) > 0 && len(dst) == len(a) && len(b) == len(a) && HasVecAsm {
		vecMulAsm(dst, a, b)
		return
	}
	vecMulGo(dst, a, b)
}

// VecScaleAdd computes dst[i] = a[i] + scale*b[i]. Used for residual + scaled output.
func VecScaleAdd(dst, a, b []float32, scale float32) {
	if len(a) > 0 && len(dst) == len(a) && len(b) == len(a) && HasVecAsm {
		vecScaleAddAsm(dst, a, b, scale)
		return
	}
	vecScaleAddGo(dst, a, b, scale)
}

// VecScale computes dst[i] = scale*a[i]. dst may alias a.
func VecScale(dst, a []float32, scale float32) {
	if len(a) > 0 && len(dst) == len(a) && HasVecAsm {
		vecScaleAsm(dst, a, scale)
		return
	}
	vecScaleGo(dst, a, scale)
}

// VecSiLUMul computes dst[i] = silu(a[i]) * b[i] where silu(x) = x/(1+exp(-x)).
// The non-linear SiLU step remains the scalar reference implementation; the
// fused multiply uses the active SIMD vector backend when available.
func VecSiLUMul(dst, a, b []float32) {
	if len(a) > 0 && len(dst) == len(a) && len(b) == len(a) && HasVecAsm {
		kernels.SiLU(dst, a)
		vecMulAsm(dst, dst, b)
		return
	}
	vecSiLUMulGo(dst, a, b)
}

// GELUTanhMul computes dst[i] = gelu_tanh(a[i]) * b[i]. The tanh GELU remains
// scalar-reference; the trailing multiply uses SIMD when available.
func GELUTanhMul(dst, a, b []float32) {
	if len(a) > 0 && len(dst) == len(a) && len(b) == len(a) && HasVecAsm {
		kernels.GELUTanh(dst, a)
		vecMulAsm(dst, dst, b)
		return
	}
	geluTanhMulGo(dst, a, b)
}

// RMSNorm computes x[i] = w[i] * x[i] / rms(x) in-place.
func RMSNorm(x, w []float32, eps float32) {
	if len(x) > 0 && len(x) == len(w) && HasVecAsm {
		rmsNormAsm(x, w, eps)
		return
	}
	rmsNormGo(x, w, eps)
}

// RMSNormBF16 is RMSNorm with each output rounded to BF16 precision.
// Composed at Go level from the two standalone kernels: an asm-to-asm
// BL pass-through would rely on frame-pointer aliasing between the two
// argument frames, which faulted on arm64 (wild w pointer).
func RMSNormBF16(x, w []float32, eps float32) {
	if len(x) > 0 && len(x) == len(w) && HasVecAsm {
		rmsNormAsm(x, w, eps)
		toBF16Asm(x)
		return
	}
	rmsNormBF16Go(x, w, eps)
}

// RMSNormNoScale normalizes x in-place by dividing by RMS, without weight.
func RMSNormNoScale(x []float32, eps float32) {
	if len(x) > 0 && HasVecAsm {
		rmsNormNoScaleAsm(x, eps)
		return
	}
	rmsNormNoScaleGo(x, eps)
}

// ToBF16 rounds each element to BF16 precision in-place.
func ToBF16(x []float32) {
	if len(x) > 0 && HasVecAsm {
		toBF16Asm(x)
		return
	}
	toBF16Go(x)
}

// BF16DotAsm computes dot product of two BF16 slices, accumulating in F32.
func BF16DotAsm(x, y []uint16) float32 {
	if len(x) > 0 && len(x) == len(y) && HasVecAsm {
		return bf16DotAsm(x, y)
	}
	return BF16Dot(x, y)
}

// BF16RMSNormAsm computes RMSNorm in-place on BF16 data with BF16 weights.
func BF16RMSNormAsm(x, w []uint16, eps float32) {
	if len(x) > 0 && len(x) == len(w) && HasVecAsm {
		bf16RMSNormAsm(x, w, eps)
		return
	}
	BF16RMSNorm(x, w, eps)
}

// BF16VecAddAsm computes dst = a + b for BF16 slices.
func BF16VecAddAsm(dst, a, b []uint16) {
	if len(a) > 0 && len(dst) == len(a) && len(b) == len(a) && HasVecAsm {
		bf16VecAddAsm(dst, a, b)
		return
	}
	BF16VecAdd(dst, a, b)
}

// BF16WidenToF32 converts []uint16 BF16 to []float32 using SIMD when available.
// Large buffers are spread across worker goroutines (the conversion is
// element-wise, so chunking is bit-identical); this is load-time critical —
// the Cohere checkpoint ships BF16 and every tensor is widened here (~1.2 s
// serial). Buffers under 64K elements stay serial to avoid spawn overhead.
func BF16WidenToF32(dst []float32, src []uint16) {
	if len(src) == 0 || len(dst) != len(src) || !HasVecAsm {
		bf16WidenToF32Go(dst, src)
		return
	}
	n := len(src)
	w := maxParallelWorkers()
	if w > n>>16 {
		w = n >> 16
	}
	if w > 1 {
		chunk := (n + w - 1) / w
		var wg sync.WaitGroup
		for wi := 0; wi < w; wi++ {
			lo := wi * chunk
			hi := lo + chunk
			if hi > n {
				hi = n
			}
			if lo >= hi {
				break
			}
			wg.Add(1)
			go func(lo, hi int) {
				defer wg.Done()
				bf16WidenToF32Asm(dst[lo:hi], src[lo:hi])
			}(lo, hi)
		}
		wg.Wait()
		return
	}
	bf16WidenToF32Asm(dst, src)
}

// BF16NarrowFromF32 converts []float32 to []uint16 BF16 using SIMD when available.
func BF16NarrowFromF32(dst []uint16, src []float32) {
	if len(src) > 0 && len(dst) == len(src) && HasVecAsm {
		bf16NarrowFromF32Asm(dst, src)
		return
	}
	bf16NarrowFromF32Go(dst, src)
}
