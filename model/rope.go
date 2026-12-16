package model

import (
	"math"
	"sync"
	"sync/atomic"
	"unsafe"

	simd "github.com/rcarmo/go-pherence/backends/simd/runtime"
	llmops "github.com/rcarmo/go-pherence/model/internal/ops"
)

const initialRoPESeqCap = 2048

type ropeCacheState struct {
	mu          sync.RWMutex
	fullFactors []float32
}

func loadRoPEState(slot **ropeCacheState) *ropeCacheState {
	ptr := (*unsafe.Pointer)(unsafe.Pointer(slot))
	if state := (*ropeCacheState)(atomic.LoadPointer(ptr)); state != nil {
		return state
	}
	created := &ropeCacheState{}
	if atomic.CompareAndSwapPointer(ptr, nil, unsafe.Pointer(created)) {
		return created
	}
	return (*ropeCacheState)(atomic.LoadPointer(ptr))
}

func (m *LlamaModel) ensureRoPEState() *ropeCacheState {
	return loadRoPEState(&m.ropeState)
}

func (d *Gemma4MTPDrafter) ensureRoPEState() *ropeCacheState {
	return loadRoPEState(&d.ropeState)
}

func gemma4LayerUsesSWA(layerTypes []string, layerIdx int) bool {
	return layerIdx < 0 || layerIdx >= len(layerTypes) || layerTypes[layerIdx] == "sliding_attention"
}

func initialRoPESeqLen(maxSeq int) int {
	if maxSeq > initialRoPESeqCap {
		return initialRoPESeqCap
	}
	return maxSeq
}

func nextRoPESeqLen(current, need, configuredMax int) int {
	if need <= current {
		return current
	}
	next := current
	if next < 1 {
		next = 1
	}
	for next < need {
		if next > int(^uint(0)>>1)/2 {
			return need
		}
		next *= 2
	}
	if configuredMax > 0 && next > configuredMax && need <= configuredMax {
		next = configuredMax
	}
	return next
}

func ropePositions(freqs []float32, halfDim int) int {
	if halfDim <= 0 {
		return 0
	}
	return len(freqs) / (halfDim * 2)
}

func cloneFloat32s(src []float32) []float32 {
	if len(src) == 0 {
		return nil
	}
	return append([]float32(nil), src...)
}

func (m *LlamaModel) genericRoPEDims() (headDim, halfDim int) {
	headDim = m.Config.HeadDim
	if headDim == 0 && m.Config.NumHeads > 0 {
		headDim = m.Config.HiddenSize / m.Config.NumHeads
	}
	if m.Config.GlobalHeadDim > headDim {
		headDim = m.Config.GlobalHeadDim
	}
	return headDim, headDim / 2
}

// ropeGeom returns the generic-path rotary geometry: effective head dim and
// rotary pair count. Models with PartialRotaryFactor (Phi-4 style) rotate
// only the leading PartialRotaryFactor*HeadDim dimensions; the tail passes
// through untouched.
func (m *LlamaModel) ropeGeom() (headDim, halfDim int) {
	headDim, halfDim = m.genericRoPEDims()
	if f := m.Config.PartialRotaryFactor; f > 0 && f < 1 {
		rotDim := int(f * float64(headDim))
		rotDim -= rotDim % 2
		if rotDim > 0 && rotDim < headDim {
			halfDim = rotDim / 2
		}
	}
	return headDim, halfDim
}

// buildRoPETable builds the generic cos/sin rotary table. LongRoPE models
// (Phi-4-mini) carry per-pair frequency factors and an attention scale that
// multiplies every cos/sin entry. Partial-rotary models without explicit
// factors still use the factors builder so the exponent divides by the rotary
// dim rather than the full head dim.
func (m *LlamaModel) buildRoPETable(maxSeq int) []float32 {
	headDim, halfDim := m.ropeGeom()
	var freqs []float32
	if len(m.ropeFactors) > 0 || halfDim*2 < headDim {
		freqs = buildRoPEFreqsWithFactors(maxSeq, halfDim, 2*halfDim, m.Config.RopeTheta, m.ropeFactors)
	} else {
		freqs = buildRoPEFreqs(maxSeq, halfDim, headDim, m.Config.RopeTheta)
	}
	if s := m.ropeAttnScale; s != 0 && s != 1 {
		for i := range freqs {
			freqs[i] *= s
		}
	}
	return freqs
}

func (m *LlamaModel) precomputeRoPE() {
	state := m.ensureRoPEState()
	state.mu.Lock()
	m.RopeFreqs = m.buildRoPETable(initialRoPESeqLen(m.Config.MaxSeqLen))
	state.mu.Unlock()
}

func (m *LlamaModel) ensureRoPE(pos int) []float32 {
	if m == nil || pos < 0 {
		return nil
	}
	_, halfDim := m.ropeGeom()
	state := m.ensureRoPEState()
	state.mu.RLock()
	freqs := m.RopeFreqs
	covered := ropePositions(freqs, halfDim)
	state.mu.RUnlock()
	if covered > pos {
		return freqs
	}
	state.mu.Lock()
	defer state.mu.Unlock()
	covered = ropePositions(m.RopeFreqs, halfDim)
	if covered <= pos {
		seqLen := nextRoPESeqLen(covered, pos+1, m.Config.MaxSeqLen)
		m.RopeFreqs = m.buildRoPETable(seqLen)
	}
	return m.RopeFreqs
}

// RoPEFreqsAt returns an immutable table covering pos. It exists for model
// subpackages such as Qwen native MTP that cannot call the internal helper.
func (m *LlamaModel) RoPEFreqsAt(pos int) []float32 {
	return m.ensureRoPE(pos)
}

func (m *LlamaModel) precomputeGemma4RoPE() {
	m.precomputeGemma4RoPEWithFullFactors(nil)
}

func (m *LlamaModel) precomputeGemma4RoPEWithFullFactors(fullFactors []float32) {
	if m.Config.ModelType != "gemma4_text" {
		return
	}
	state := m.ensureRoPEState()
	state.mu.Lock()
	state.fullFactors = cloneFloat32s(fullFactors)
	m.RopeFreqsSWA, m.RopeHalfSWA, m.RopeFreqsFull, m.RopeHalfFull = gemma4RoPETables(m.Config, initialRoPESeqLen(m.Config.MaxSeqLen), state.fullFactors)
	state.mu.Unlock()
}

func (m *LlamaModel) ensureGemma4RoPE(layerIdx, pos int) ([]float32, int) {
	if m == nil || pos < 0 || m.Config.ModelType != "gemma4_text" {
		return nil, 0
	}
	isSWA := gemma4LayerUsesSWA(m.Config.LayerTypes, layerIdx)
	state := m.ensureRoPEState()
	state.mu.RLock()
	freqs, half := m.RopeFreqsSWA, m.RopeHalfSWA
	if !isSWA {
		freqs, half = m.RopeFreqsFull, m.RopeHalfFull
	}
	covered := ropePositions(freqs, half)
	state.mu.RUnlock()
	if covered > pos {
		return freqs, half
	}
	state.mu.Lock()
	defer state.mu.Unlock()
	freqs, half = m.RopeFreqsSWA, m.RopeHalfSWA
	if !isSWA {
		freqs, half = m.RopeFreqsFull, m.RopeHalfFull
	}
	covered = ropePositions(freqs, half)
	if covered <= pos {
		seqLen := nextRoPESeqLen(covered, pos+1, m.Config.MaxSeqLen)
		swa, swaHalf, full, fullHalf := gemma4RoPETables(m.Config, seqLen, state.fullFactors)
		m.RopeFreqsSWA, m.RopeHalfSWA = swa, swaHalf
		m.RopeFreqsFull, m.RopeHalfFull = full, fullHalf
		if isSWA {
			freqs, half = swa, swaHalf
		} else {
			freqs, half = full, fullHalf
		}
	}
	return freqs, half
}

func (d *Gemma4MTPDrafter) precomputeGemma4RoPEWithFullFactors(fullFactors []float32) {
	if d == nil || d.Config.ModelType != "gemma4_text" {
		return
	}
	state := d.ensureRoPEState()
	state.mu.Lock()
	state.fullFactors = cloneFloat32s(fullFactors)
	d.RopeFreqsSWA, d.RopeHalfSWA, d.RopeFreqsFull, d.RopeHalfFull = gemma4RoPETables(d.Config, initialRoPESeqLen(d.Config.MaxSeqLen), state.fullFactors)
	state.mu.Unlock()
}

func (d *Gemma4MTPDrafter) ensureGemma4RoPE(layerIdx, pos int) ([]float32, int) {
	if d == nil || pos < 0 || d.Config.ModelType != "gemma4_text" {
		return nil, 0
	}
	isSWA := gemma4LayerUsesSWA(d.Config.LayerTypes, layerIdx)
	state := d.ensureRoPEState()
	state.mu.RLock()
	freqs, half := d.RopeFreqsSWA, d.RopeHalfSWA
	if !isSWA {
		freqs, half = d.RopeFreqsFull, d.RopeHalfFull
	}
	covered := ropePositions(freqs, half)
	state.mu.RUnlock()
	if covered > pos {
		return freqs, half
	}
	state.mu.Lock()
	defer state.mu.Unlock()
	freqs, half = d.RopeFreqsSWA, d.RopeHalfSWA
	if !isSWA {
		freqs, half = d.RopeFreqsFull, d.RopeHalfFull
	}
	covered = ropePositions(freqs, half)
	if covered <= pos {
		seqLen := nextRoPESeqLen(covered, pos+1, d.Config.MaxSeqLen)
		swa, swaHalf, full, fullHalf := gemma4RoPETables(d.Config, seqLen, state.fullFactors)
		d.RopeFreqsSWA, d.RopeHalfSWA = swa, swaHalf
		d.RopeFreqsFull, d.RopeHalfFull = full, fullHalf
		if isSWA {
			freqs, half = swa, swaHalf
		} else {
			freqs, half = full, fullHalf
		}
	}
	return freqs, half
}

func gemma4RoPETables(cfg LlamaConfig, maxSeq int, fullFactors []float32) (swa []float32, swaHalf int, full []float32, fullHalf int) {
	if cfg.HeadDim > 0 {
		swaHalf = cfg.HeadDim / 2
		swa = buildGemma4GGMLRoPEFreqs(maxSeq, swaHalf, cfg.HeadDim, 10000)
	}
	if cfg.GlobalHeadDim > 0 {
		// llama.cpp applies Gemma4 full-attention RoPE across the whole global
		// head dimension (n_rot=head_dim) and uses rope_freqs.weight as
		// proportional factors. The first quarter of pairs normally has factor 1;
		// the rest has a very large factor, making them effectively identity while
		// preserving llama.cpp's full-head pairing layout.
		fullHalf = cfg.GlobalHeadDim / 2
		if len(fullFactors) == 0 {
			fullFactors = synthesizedGemma4FullAttentionRoPEFactors(cfg.GlobalHeadDim)
		}
		full = buildGemma4GGMLRoPEFreqsWithFactors(maxSeq, fullHalf, cfg.GlobalHeadDim, 1000000, fullFactors)
	}
	return swa, swaHalf, full, fullHalf
}

func synthesizedGemma4FullAttentionRoPEFactors(headDim int) []float32 {
	half := headDim / 2
	if half <= 0 {
		return nil
	}
	factors := make([]float32, half)
	enabledPairs := int(float64(headDim)*0.25) / 2
	if enabledPairs < 0 {
		enabledPairs = 0
	}
	if enabledPairs > half {
		enabledPairs = half
	}
	for i := range factors {
		if i < enabledPairs {
			factors[i] = 1
		} else {
			factors[i] = 1e30
		}
	}
	return factors
}

func buildGemma4GGMLRoPEFreqs(maxSeq, halfDim, headDim int, theta float64) []float32 {
	n, ok := simd.CheckedRoPEFreqLen(maxSeq, halfDim)
	if !ok || headDim <= 0 {
		return nil
	}
	if theta <= 0 {
		theta = 10000
	}
	freqs := make([]float32, n)
	thetaScale := float32(math.Pow(theta, -2.0/float64(headDim)))
	for pos := 0; pos < maxSeq; pos++ {
		thetaCur := float32(pos)
		for i := 0; i < halfDim; i++ {
			off := (pos*halfDim + i) * 2
			freqs[off] = float32(math.Cos(float64(thetaCur)))
			freqs[off+1] = float32(math.Sin(float64(thetaCur)))
			thetaCur *= thetaScale
		}
	}
	return freqs
}

func buildGemma4GGMLRoPEFreqsWithFactors(maxSeq, halfDim, nDims int, theta float64, factors []float32) []float32 {
	n, ok := simd.CheckedRoPEFreqLen(maxSeq, halfDim)
	if !ok || nDims <= 0 {
		return nil
	}
	if theta <= 0 {
		theta = 10000
	}
	freqs := make([]float32, n)
	thetaScale := float32(math.Pow(theta, -2.0/float64(nDims)))
	for pos := 0; pos < maxSeq; pos++ {
		thetaCur := float32(pos)
		for i := 0; i < halfDim; i++ {
			factor := float32(1)
			if i < len(factors) && factors[i] != 0 {
				factor = factors[i]
			}
			angle := thetaCur / factor
			off := (pos*halfDim + i) * 2
			freqs[off] = float32(math.Cos(float64(angle)))
			freqs[off+1] = float32(math.Sin(float64(angle)))
			thetaCur *= thetaScale
		}
	}
	return freqs
}

func buildRoPEFreqs(maxSeq, halfDim, headDim int, theta float64) []float32 {
	return simd.BuildRoPEFreqs(maxSeq, halfDim, headDim, theta)
}

func applyRoPE(x, freqs []float32, pos, numHeads, headDim int) {
	simd.ApplyRoPE(x, freqs, pos, numHeads, headDim)
}

func applyRoPEPartial(x, freqs []float32, pos, numHeads, headDim, rotHalf int) {
	llmops.ApplyRoPEPartial(x, freqs, pos, numHeads, headDim, rotHalf)
}

func buildRoPEFreqsWithFactors(maxSeq, halfDim, nDims int, theta float64, factors []float32) []float32 {
	return simd.BuildRoPEFreqsWithFactors(maxSeq, halfDim, nDims, theta, factors)
}

// applyRoPEQK applies rotary embeddings in place to Q and, when present, K.
// Partial-rotary models (Phi-4 style) rotate only the leading rotary
// dimensions; the head tail passes through. Gemma4 has its own dual-table
// path and does not use this helper.
func (m *LlamaModel) applyRoPEQK(q, k []float32, pos, numHeads, numKVHeads, headDim int) {
	freqs := m.ensureRoPE(pos)
	if _, halfDim := m.ropeGeom(); halfDim*2 < headDim {
		applyRoPEPartial(q, freqs, pos, numHeads, headDim, halfDim)
		if k != nil {
			applyRoPEPartial(k, freqs, pos, numKVHeads, headDim, halfDim)
		}
		return
	}
	applyRoPE(q, freqs, pos, numHeads, headDim)
	if k != nil {
		applyRoPE(k, freqs, pos, numKVHeads, headDim)
	}
}
