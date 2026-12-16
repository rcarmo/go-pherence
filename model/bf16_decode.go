package model

import (
	"fmt"
	"math"

	"github.com/rcarmo/go-pherence/backends/simd/runtime"
	"github.com/rcarmo/go-pherence/tensor"
)

// toBF16 truncates F32 values to BF16 (top 16 bits, no rounding). For
// BF16-native checkpoints the load path widens losslessly to F32, so this
// truncation round-trips exactly; for F32-native weights it is a normal
// precision-reducing conversion (callers gate it behind an opt-in).
func toBF16(src []float32) []uint16 {
	dst := make([]uint16, len(src))
	for i, v := range src {
		dst[i] = uint16(math.Float32bits(v) >> 16)
	}
	return dst
}

// bf16WeightOf converts a loaded projection tensor into a BF16Weight copy.
// Large (NT-layout) models store weights row-major [OutDim, InDim], which is
// what the BF16 decode GEMV expects; other layouts are rejected.
func bf16WeightOf(t *tensor.Tensor) *BF16Weight {
	if t == nil {
		return nil
	}
	s := t.Shape()
	if len(s) != 2 {
		return nil
	}
	rows, cols := s[0], s[1]
	if rows <= 0 || cols <= 0 || rows*cols != len(t.Data()) {
		return nil
	}
	return &BF16Weight{Data: toBF16(t.Data()), InDim: cols, OutDim: rows}
}

// EnableBF16Decode builds native-BF16 copies of every dense projection weight
// (and the LM head / embedding) used by the legacy CPU decode GEMV path. The
// F32 tensors are retained: the batched prefill path keeps using them, so peak
// RSS grows by ~2 bytes/parameter. Decode GEMVs then stream half the weight
// bytes per token, which is the dominant cost for bandwidth-bound decoding.
//
// Only large (NT-layout) models are supported; small models keep the F32 path.
func (m *LlamaModel) EnableBF16Decode() error {
	if m == nil {
		return fmt.Errorf("nil model")
	}
	if !m.Large {
		return fmt.Errorf("bf16 decode requires large (NT-layout) weights; hidden=%d", m.Config.HiddenSize)
	}
	if m.UseBF16Decode {
		return nil
	}
	for i := range m.Layers {
		l := &m.Layers[i]
		l.QWbf = bf16WeightOf(l.QW)
		l.KWbf = bf16WeightOf(l.KW)
		l.VWbf = bf16WeightOf(l.VW)
		l.OWbf = bf16WeightOf(l.OW)
		l.GateWbf = bf16WeightOf(l.GateW)
		l.UpWbf = bf16WeightOf(l.UpW)
		l.DownWbf = bf16WeightOf(l.DownW)
	}
	if m.LMHead != nil {
		m.LMHeadBF16 = bf16WeightOf(m.LMHead)
	}
	m.UseBF16Decode = true
	return nil
}

// mvBF16 runs one decode GEMV against a native-BF16 projection copy. It
// returns false (caller falls back to the F32 path) when the copy is unusable.
func (m *LlamaModel) mvBF16(out, x []float32, w *BF16Weight) bool {
	if w == nil || m == nil || !m.UseBF16Decode {
		return false
	}
	return simd.GemvRowsBF16Parallel(out, x, w.Data, w.OutDim, w.InDim)
}
