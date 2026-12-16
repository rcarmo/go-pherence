package model

import (
	"encoding/json"
	"math"
	"os"
	"testing"

	"github.com/rcarmo/go-pherence/model/common"
)

// TestPhi4RopeMatchesHFReference numerically validates the LongRoPE +
// partial-rotary path against a scalar reference transcribed from Hugging
// Face transformers:
//
//	rope_utils.py::_compute_longrope_parameters
//	  dim            = head_dim * partial_rotary_factor        (96 for Phi-4)
//	  factor         = max_position_embeddings / original_max_position_embeddings
//	  attention_f    = sqrt(1 + ln(factor) / ln(original_max))
//	  inv_freq[i]    = 1 / (long_factor[i] * theta^(2i/dim))
//
//	rope_utils.py::LongRoPE::_longrope_frequency_update
//	  Both branches (seq > original and seq <= original) register the same
//	  long_factor-based inv_freq for type "longrope" — seq_len is explicitly
//	  unused in _compute_longrope_parameters — so LoadLlama's static
//	  long-factor selection matches HF behavior.
//
//	phi4_modeling.py::rotate_half application
//	  out[i]         = q[i]*cos_i - q[i+rotHalf]*sin_i
//	  out[i+rotHalf] = q[i]*sin_i + q[i+rotHalf]*cos_i
//	  cos/sin scaled by attention_factor; dims >= rot dim pass through.
func TestPhi4RopeMatchesHFReference(t *testing.T) {
	dir := os.Getenv("PHI4_MODEL_DIR")
	if dir == "" {
		dir = "/home/me/scratch/phi-4-mini-instruct"
	}
	cfgBytes, err := os.ReadFile(dir + "/config.json")
	if err != nil {
		t.Skipf("phi-4 config not available: %v", err)
	}
	var cfg common.Config
	if err := json.Unmarshal(cfgBytes, &cfg); err != nil {
		t.Fatalf("parse config: %v", err)
	}
	rs := cfg.RopeScaling
	if rs == nil || rs.Type != "longrope" || len(rs.LongFactor) == 0 {
		t.Skipf("config has no longrope rope_scaling")
	}
	headDim := cfg.HeadDim
	if headDim == 0 {
		headDim = cfg.HiddenSize / cfg.NumHeads
	}
	dim := int(float64(headDim) * cfg.PartialRotaryFactor)
	halfDim := dim / 2
	if dim/2 != len(rs.LongFactor) {
		t.Fatalf("rotary pairs %d != long_factor len %d", dim/2, len(rs.LongFactor))
	}

	// HF reference, transcribed above (float64).
	factor := float64(cfg.MaxSeqLen) / float64(cfg.OriginalMaxPositionEmbeddings)
	attnScale := math.Sqrt(1 + math.Log(factor)/math.Log(float64(cfg.OriginalMaxPositionEmbeddings)))
	invFreq := make([]float64, halfDim)
	for i := range invFreq {
		// HF materializes ext_factors as a float32 torch tensor, and the Go
		// model stores ropeFactors as float32; mirror that rounding so the
		// comparison isolates formula/layout, not float64-vs-float32 factors.
		lf := float64(float32(rs.LongFactor[i]))
		invFreq[i] = 1.0 / (lf * math.Pow(cfg.RopeTheta, float64(2*i)/float64(dim)))
	}

	// Model side: mirror LoadLlama's LongRoPE block (llama.go).
	m := &LlamaModel{Config: cfg}
	m.ropeFactors = make([]float32, len(rs.LongFactor))
	for i, v := range rs.LongFactor {
		m.ropeFactors[i] = float32(v)
	}
	m.ropeAttnScale = float32(attnScale)

	if gh, ghalf := m.ropeGeom(); gh != headDim || ghalf != halfDim {
		t.Fatalf("ropeGeom: got (%d,%d) want (%d,%d)", gh, ghalf, headDim, halfDim)
	}

	// Table comparison: interleaved cos/sin per pair, attention-scaled.
	const tol = 2e-6
	for _, pos := range []int{0, 1, 7, 63, 128, 1000, 2047, 4095} {
		freqs := m.ensureRoPE(pos)
		for i := 0; i < halfDim; i++ {
			off := (pos*halfDim + i) * 2
			angle := float64(pos) * invFreq[i]
			wantCos := float32(math.Cos(angle)) * float32(attnScale)
			wantSin := float32(math.Sin(angle)) * float32(attnScale)
			if dc := math.Abs(float64(freqs[off]) - float64(wantCos)); dc > tol {
				t.Errorf("pos=%d pair=%d cos: got %v want %v (d=%g)", pos, i, freqs[off], wantCos, dc)
			}
			if ds := math.Abs(float64(freqs[off+1]) - float64(wantSin)); ds > tol {
				t.Errorf("pos=%d pair=%d sin: got %v want %v (d=%g)", pos, i, freqs[off+1], wantSin, ds)
			}
		}
	}

	// Partial-rotation application through the real model path
	// (applyRoPEQK -> llmops.ApplyRoPEPartial), 2 heads x headDim.
	const pos = 42
	q := make([]float32, 2*headDim)
	for i := range q {
		q[i] = float32(math.Sin(float64(i)*0.37)) + float32(i)*0.011
	}
	qWant := append([]float32(nil), q...)
	m.applyRoPEQK(q, nil, pos, 2, 1, headDim)

	freqs := m.ensureRoPE(pos)
	for h := 0; h < 2; h++ {
		base := h * headDim
		for i := 0; i < halfDim; i++ {
			off := (pos*halfDim + i) * 2
			cos, sin := float64(freqs[off]), float64(freqs[off+1])
			x0, x1 := float64(qWant[base+i]), float64(qWant[base+i+halfDim])
			want0 := float32(x0*cos - x1*sin)
			want1 := float32(x0*sin + x1*cos)
			if d := math.Abs(float64(q[base+i]) - float64(want0)); d > tol {
				t.Errorf("head=%d dim=%d: got %v want %v (d=%g)", h, i, q[base+i], want0, d)
			}
			if d := math.Abs(float64(q[base+i+halfDim]) - float64(want1)); d > tol {
				t.Errorf("head=%d dim=%d: got %v want %v (d=%g)", h, i+halfDim, q[base+i+halfDim], want1, d)
			}
		}
		// Tail dimensions (>= rotary dim) must pass through untouched.
		for i := dim; i < headDim; i++ {
			if q[base+i] != qWant[base+i] {
				t.Errorf("head=%d tail dim=%d: got %v want pass-through %v", h, i, q[base+i], qWant[base+i])
			}
		}
	}
}
