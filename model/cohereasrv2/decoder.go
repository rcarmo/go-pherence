package cohereasrv2

import (
	"fmt"
	"math"
)

// decoderState holds the per-layer self-attention KV cache and the scratch
// buffers for one greedy generation run.
type decoderState struct {
	key   [][]float32 // [ndec][LIMIT][KVHidden]
	value [][]float32 // [ndec][LIMIT][KVHidden]
	x     []float32   // [LIMIT][DecHidden] (only PROMPT rows used)
	z     []float32
	q     []float32
	k     []float32
	val   []float32
	att   []float32
	u     []float32 // [LIMIT][DecInter]
	v     []float32
	// siluScratch backs the exp(-x) temporary in SiLUMulExpTo.
	siluScratch []float32
	scores      []float32 // [8][LIMIT*LIMIT]
	logits      []float32 // [VocabSize]
}

func newDecoderState(ndec int) *decoderState {
	d := &decoderState{
		key:         make([][]float32, ndec),
		value:       make([][]float32, ndec),
		x:           make([]float32, MaxNewLimit*DecHidden),
		z:           make([]float32, MaxNewLimit*DecHidden),
		q:           make([]float32, MaxNewLimit*DecHidden),
		k:           make([]float32, MaxNewLimit*KVHidden),
		val:         make([]float32, MaxNewLimit*KVHidden),
		att:         make([]float32, MaxNewLimit*DecHidden),
		u:           make([]float32, MaxNewLimit*DecInter),
		v:           make([]float32, MaxNewLimit*DecInter),
		siluScratch: make([]float32, MaxNewLimit*DecInter),
		scores:      make([]float32, 8*MaxNewLimit*MaxNewLimit),
		logits:      make([]float32, VocabSize),
	}
	for i := range d.key {
		d.key[i] = make([]float32, MaxNewLimit*KVHidden)
		d.value[i] = make([]float32, MaxNewLimit*KVHidden)
	}
	return d
}

// decodeStep evaluates rows token rows starting at position pos (decode_step).
// Only the last row's logits are produced.
func (m *Model) decodeStep(d *decoderState, s *session, tokens []int, pos, rows int) {
	w := DecHidden
	for r := 0; r < rows; r++ {
		tok := tokens[r]
		copy(d.x[r*w:(r+1)*w], m.emb[tok*w:(tok+1)*w])
	}
	for i := range m.dec {
		l := &m.dec[i]
		// Self-attention with KV cache: 4 KV heads, causal mask when rows > 1.
		rmsNormRows(d.z[:rows*w], d.x[:rows*w], l.selfNorm, rows, w, rmsEps)
		m.decGemm(d.q[:rows*w], d.z[:rows*w], l.selfQW, l.selfQWBf, rows, w, w)
		m.decGemm(d.k[:rows*KVHidden], d.z[:rows*w], l.selfKW, l.selfKWBf, rows, KVHidden, w)
		m.decGemm(d.val[:rows*KVHidden], d.z[:rows*w], l.selfVW, l.selfVWBf, rows, KVHidden, w)
		headNormRows(d.q[:rows*w], l.selfQN, rows, 128, 8, pos, s.m.ropeDec)
		headNormRows(d.k[:rows*KVHidden], l.selfKN, rows, 128, 4, pos, s.m.ropeDec)
		// CACHE: append values at pos.
		cacheKey := d.key[i]
		cacheVal := d.value[i]
		copy(cacheKey[pos*KVHidden:(pos+rows)*KVHidden], d.k[:rows*KVHidden])
		copy(cacheVal[pos*KVHidden:(pos+rows)*KVHidden], d.val[:rows*KVHidden])
		scratch := d.scores[i*MaxNewLimit*MaxNewLimit : (i+1)*MaxNewLimit*MaxNewLimit]
		attend(d.att[:rows*w], d.q[:rows*w], cacheKey, cacheVal, rows, pos+rows, 128, 4, false, scratch, nil)
		m.decGemm(d.z[:rows*w], d.att[:rows*w], l.selfOW, l.selfOWBf, rows, w, w)
		biasResidualAdd(d.x[:rows*w], d.z[:rows*w], nil, rows, w)
		// Cross-attention over the encoder session.
		rmsNormRows(d.z[:rows*w], d.x[:rows*w], l.crossNorm, rows, w, rmsEps)
		m.decGemm(d.q[:rows*w], d.z[:rows*w], l.crossQW, l.crossQWBf, rows, w, w)
		headNormRows(d.q[:rows*w], l.crossQN, rows, 128, 8, 0, nil)
		// Cross-attention K/V are head-major: contiguous per head, ~15x the
		// effective bandwidth of the old row-major layout under cold cache.
		attend(d.att[:rows*w], d.q[:rows*w], s.audioKey[i], s.audioVal[i], rows, s.t, 128, 8, true, scratch, nil)
		m.decGemm(d.z[:rows*w], d.att[:rows*w], l.crossOW, l.crossOWBf, rows, w, w)
		biasResidualAdd(d.x[:rows*w], d.z[:rows*w], nil, rows, w)
		// FFN (no biases, full residual).
		rmsNormRows(d.z[:rows*w], d.x[:rows*w], l.ffnNorm, rows, w, rmsEps)
		m.decGemm(d.u[:rows*DecInter], d.z[:rows*w], l.gateW, l.gateWBf, rows, DecInter, w)
		m.decGemm(d.v[:rows*DecInter], d.z[:rows*w], l.upW, l.upWBf, rows, DecInter, w)
		siluGateInPlace(d.u[:rows*DecInter], d.v[:rows*DecInter], d.siluScratch[:rows*DecInter], rows, DecInter)
		m.decGemm(d.z[:rows*w], d.u[:rows*DecInter], l.downW, l.downWBf, rows, w, DecInter)
		scaleResidualAdd(d.x[:rows*w], d.z[:rows*w], nil, rows, w, 1)
	}
	// Final norm on the last row, then tied-embedding logits. The projection
	// is a single-vector GEMV; gemmRows' batch=1 path runs parallel Sdot dots,
	// which uses the NEON lanes fully, while the m=1 tile kernel wastes most
	// of its vector width.
	last := d.x[(rows-1)*w : rows*w]
	normed := d.z[:w]
	rmsNormInto(normed, last, m.decNorm, rmsEps)
	m.decGemm(d.logits, normed, m.emb, m.embBf, 1, VocabSize, DecHidden)
}

// topToken mirrors the reference argmax: strictly-greater comparisons, -1 on
// non-finite maximum.
func topToken(logits []float32) int {
	best := 0
	for i := 1; i < len(logits); i++ {
		if logits[i] > logits[best] {
			best = i
		}
	}
	if math.IsNaN(float64(logits[best])) || math.IsInf(float64(logits[best]), 0) {
		return -1
	}
	return best
}

// generate runs greedy decoding over the prompt and returns the generated
// token IDs (excluding the prompt). It stops at EOS (3) or after
// MaxNewLimit-PromptLen tokens. onToken, if set, receives each generated ID
// before it is returned (used for streaming piece output).
func (m *Model) generate(d *decoderState, s *session, prompt []int, onToken func(int)) ([]int, error) {
	if len(prompt) != PromptLen {
		return nil, fmt.Errorf("cohereasrv2: prompt length %d, want %d", len(prompt), PromptLen)
	}
	var ids []int
	// Prefill all prompt rows at position 0.
	m.decodeStep(d, s, prompt, 0, PromptLen)
	id := topToken(d.logits)
	if id < 0 || id >= VocabSize {
		return nil, fmt.Errorf("cohereasrv2: decoder produced non-finite logits")
	}
	if id == EOSTokenID {
		return ids, nil
	}
	if onToken != nil {
		onToken(id)
	}
	ids = append(ids, id)
	for pos := PromptLen; pos < MaxNewLimit-1; pos++ {
		tok := []int{id}
		m.decodeStep(d, s, tok, pos, 1)
		id = topToken(d.logits)
		if id < 0 || id >= VocabSize {
			return nil, fmt.Errorf("cohereasrv2: decoder produced non-finite logits")
		}
		if id == EOSTokenID {
			return ids, nil
		}
		if onToken != nil {
			onToken(id)
		}
		ids = append(ids, id)
	}
	return nil, fmt.Errorf("cohereasrv2: decoder reached the %d-token limit; try a shorter segment", MaxNewLimit)
}
