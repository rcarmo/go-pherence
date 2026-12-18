package cohereasrv2

import (
	"math"

	simd "github.com/rcarmo/go-pherence/backends/simd/runtime"
)

// toBF16Round converts F32 weights to BF16 with round-to-nearest-even (not
// truncation). The Cohere checkpoint is F32-native, so this conversion reduces
// precision; round-to-nearest-even halves the worst-case magnitude error
// (2^-9 -> 2^-10) and keeps it zero-mean, so dot-product errors partially
// cancel. That matters because decode parity is a byte-exact transcript versus
// the F32 C reference.
func toBF16Round(src []float32) []uint16 {
	dst := make([]uint16, len(src))
	for i, v := range src {
		bits := math.Float32bits(v)
		lsb := (bits >> 16) & 1
		dst[i] = uint16((bits + 0x7FFF + lsb) >> 16)
	}
	return dst
}

// EnableBF16Decode builds round-to-nearest BF16 copies of the nine matrices
// the autoregressive (batch=1) decode GEMV streams per layer, plus the tied LM
// head. Decode GEMVs then read half the weight bytes per token — decode is
// DRAM-bandwidth-bound (~570 MB/token) — via the 8-row NEON BF16 kernel. The
// F32 weights are retained: the batched prompt pass (rows=PromptLen), the
// encoder, and the cross-attention K/V (batch=steps) all keep using F32, so
// only the 169 single-vector generation GEMVs change. Peak RSS grows by ~2
// bytes/parameter for the decoder (~285 MB).
func (m *Model) EnableBF16Decode() {
	if m == nil || m.bf16Decode {
		return
	}
	m.embBf = toBF16Round(m.emb)
	for i := range m.dec {
		l := &m.dec[i]
		l.selfQWBf = toBF16Round(l.selfQW)
		l.selfKWBf = toBF16Round(l.selfKW)
		l.selfVWBf = toBF16Round(l.selfVW)
		l.selfOWBf = toBF16Round(l.selfOW)
		l.crossQWBf = toBF16Round(l.crossQW)
		l.crossOWBf = toBF16Round(l.crossOW)
		l.gateWBf = toBF16Round(l.gateW)
		l.upWBf = toBF16Round(l.upW)
		l.downWBf = toBF16Round(l.downW)
	}
	m.bf16Decode = true
}

// decGemm runs one decoder projection out[batch,rows] = x[batch,cols] @
// W[rows,cols]^T. When BF16 decode is enabled and the call is a single-vector
// (batch=1) GEMV with a BF16 copy available, it streams the BF16 weights
// through the parallel 8-row NEON kernel; otherwise — batched prompt rows, a
// missing copy, or a kernel shape rejection — it falls back to the F32 path.
// BF16 results differ from F32 only within BF16 rounding.
func (m *Model) decGemm(out, x, wF32 []float32, wBF16 []uint16, batch, rows, cols int) {
	if m.bf16Decode && batch == 1 && wBF16 != nil &&
		simd.GemvRowsBF16Parallel(out, x, wBF16, rows, cols) {
		return
	}
	gemmRows(out, x, wF32, batch, rows, cols)
}
