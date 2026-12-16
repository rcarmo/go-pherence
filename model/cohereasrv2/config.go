// Package cohereasrv2 implements the pinned Cohere Transcribe 2.0 (ASR v2)
// checkpoints entirely in native Go: the 128-bin log-mel frontend, the
// subsampled Conformer encoder, the CTC/word-boundary auxiliary heads, and the
// encoder-bridged cross-attention text decoder with greedy decoding. Both
// pinned sizes are supported — the full 2.0 model and the nano variant — which
// share every structural constant except the encoder widths, the layer counts
// and the word-boundary head layer (see Variants).
//
// The checkpoint is the parity oracle. Configurations that differ from the
// pinned contract fail explicitly at load instead of approximating behaviour.
package cohereasrv2

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
)

const (
	UpstreamModelType    = "cohere_asr_v2"
	UpstreamArchitecture = "CohereAsrV2ForConditionalGeneration"

	// CheckpointPin is the Hugging Face revision of
	// CohereLabs/cohere-transcribe-2.0 used as the parity oracle.
	CheckpointPin = "48365bd792a8542f8a833ee468c261106a9dc80d"

	// NanoCheckpointPin is the Hugging Face revision of
	// CohereLabs/cohere-transcribe-2.0-nano.
	NanoCheckpointPin = "d99838e261282b5198596c33d7a106ca66230ff0"

	AudioSampleRate = 16000

	// Special token contract from generation_config.json / tokenizer_config.
	PadTokenID      = 2
	EOSTokenID      = 3
	BOSTokenID      = 4
	DecoderStartID  = 13764
	DefaultMaxNew   = 512
	DefaultLanguage = "unklang"
	DefaultMode     = "verbatim"
)

// Config is the checkpoint architecture contract. It mirrors
// config.json verbatim; unknown deviations are rejected by Check.
type Config struct {
	Architectures  []string `json:"architectures"`
	ModelType      string   `json:"model_type"`
	DType          string   `json:"dtype"`
	VocabSize      int      `json:"vocab_size"`
	PadTokenID     int      `json:"pad_token_id"`
	BOSTokenID     int      `json:"bos_token_id"`
	EOSTokenID     int      `json:"eos_token_id"`
	DecoderStartID int      `json:"decoder_start_token_id"`
	TieWords       bool     `json:"tie_word_embeddings"`

	Encoder   EncoderConfig   `json:"encoder_config"`
	Decoder   DecoderConfig   `json:"decoder_config"`
	Alignment AlignmentConfig `json:"alignment_head_config"`
}

// RopeParams pins the rotary embedding contract (config nests it under
// "rope_parameters").
type RopeParams struct {
	RopeType  string  `json:"rope_type"`
	RopeTheta float64 `json:"rope_theta"`
}

// AlignmentConfig pins the CTC word-timestamp and word-boundary head layers.
type AlignmentConfig struct {
	ModelType             string `json:"model_type"`
	WordTimestampLayer    int    `json:"word_timestamp_layer"`
	VocabSize             int    `json:"vocab_size"`
	WordBoundaryLayer     int    `json:"word_boundary_layer"`
	HiddenSize            int    `json:"hidden_size"`
	KernelSize            int    `json:"kernel_size"`
	WordBoundaryDilations []int  `json:"word_boundary_dilations"`
}

// EncoderConfig pins the Conformer-style audio encoder contract.
type EncoderConfig struct {
	ModelType        string     `json:"model_type"`
	HiddenSize       int        `json:"hidden_size"`
	NumHiddenLayers  int        `json:"num_hidden_layers"`
	NumHeads         int        `json:"num_attention_heads"`
	IntermediateSize int        `json:"intermediate_size"`
	HiddenAct        string     `json:"hidden_act"`
	AttentionBias    bool       `json:"attention_bias"`
	MLPBias          bool       `json:"mlp_bias"`
	RMSNormEps       float64    `json:"rms_norm_eps"`
	QKNorm           bool       `json:"qk_norm"`
	NumMelBins       int        `json:"num_mel_bins"`
	ConvKernelSize   int        `json:"conv_kernel_size"`
	ConvolutionBias  bool       `json:"convolution_bias"`
	SubsamplingConv  int        `json:"subsampling_conv_channels"`
	SubsampleStride  int        `json:"subsampling_conv_stride"`
	SubsampleKernel  int        `json:"subsampling_conv_kernel_size"`
	FFResidualScale  float64    `json:"feed_forward_residual_scale"`
	RopeParams       RopeParams `json:"rope_parameters"`
}

// DecoderConfig pins the encoder-bridged decoder contract.
type DecoderConfig struct {
	ModelType         string     `json:"model_type"`
	HiddenSize        int        `json:"hidden_size"`
	NumHiddenLayers   int        `json:"num_hidden_layers"`
	NumHeads          int        `json:"num_attention_heads"`
	NumKVHeads        int        `json:"num_key_value_heads"`
	HeadDim           int        `json:"head_dim"`
	IntermediateSize  int        `json:"intermediate_size"`
	HiddenAct         string     `json:"hidden_act"`
	AttentionBias     bool       `json:"attention_bias"`
	MLPBias           bool       `json:"mlp_bias"`
	RMSNormEps        float64    `json:"rms_norm_eps"`
	MaxPositions      int        `json:"max_position_embeddings"`
	EncoderHiddenSize int        `json:"encoder_hidden_size"`
	RopeParams        RopeParams `json:"rope_parameters"`
}

// LoadConfig reads and validates <dir>/config.json against the pinned
// Cohere Transcribe 2.0 contract.
func LoadConfig(dir string) (Config, error) {
	data, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return Config{}, err
	}
	var cfg Config
	if err := json.Unmarshal(data, &cfg); err != nil {
		return Config{}, fmt.Errorf("cohereasrv2: decode config: %w", err)
	}
	if err := cfg.Check(); err != nil {
		return Config{}, err
	}
	return cfg, nil
}

// Variant names the architecture constants that differ between the pinned
// Cohere Transcribe 2.0 checkpoints. Everything else is part of the shared
// contract pinned by Check. EncHeads*EncHeadDim == EncHidden holds for both
// variants (8 heads), so the head count stays shared.
type Variant struct {
	Name          string
	EncHidden     int // encoder hidden width
	EncInter      int // encoder FFN intermediate width
	EncLayers     int // encoder layer count
	EncHeadDim    int // encoder attention head dim
	DecLayers     int // decoder layer count
	BoundaryLayer int // encoder layer index feeding the word-boundary head
}

// Variants are the pinned checkpoint variants, in declaration order.
var Variants = []Variant{
	{Name: "2.0", EncHidden: 1280, EncInter: 3840, EncLayers: 48, EncHeadDim: 160, DecLayers: 8, BoundaryLayer: 24},
	{Name: "nano", EncHidden: 768, EncInter: 2304, EncLayers: 24, EncHeadDim: 96, DecLayers: 4, BoundaryLayer: 18},
}

// matchVariant reports the pinned variant whose dimensions equal the
// checkpoint's. It is only consulted after Check has validated the shared
// contract, so a true result guarantees the config is renderable.
func (c Config) matchVariant() (Variant, bool) {
	for _, v := range Variants {
		if c.Encoder.HiddenSize == v.EncHidden && c.Encoder.IntermediateSize == v.EncInter &&
			c.Encoder.NumHiddenLayers == v.EncLayers &&
			c.Decoder.NumHiddenLayers == v.DecLayers &&
			c.Alignment.WordBoundaryLayer == v.BoundaryLayer {
			return v, true
		}
	}
	return Variant{}, false
}

// Check rejects any deviation from the pinned architecture. The native graph
// hard-codes the structural constants below; silently accepting a different
// checkpoint would render a different contract. The variant-varying widths
// must match exactly one entry of Variants.
func (c Config) Check() error {
	if c.ModelType != UpstreamModelType {
		return fmt.Errorf("cohereasrv2: model_type %q, want %q", c.ModelType, UpstreamModelType)
	}
	if len(c.Architectures) != 1 || c.Architectures[0] != UpstreamArchitecture {
		return fmt.Errorf("cohereasrv2: architectures %v, want [%s]", c.Architectures, UpstreamArchitecture)
	}
	if c.VocabSize != 16384 || c.PadTokenID != PadTokenID || c.BOSTokenID != BOSTokenID ||
		c.EOSTokenID != EOSTokenID || c.DecoderStartID != DecoderStartID {
		return fmt.Errorf("cohereasrv2: token contract mismatch: vocab=%d pad=%d bos=%d eos=%d start=%d",
			c.VocabSize, c.PadTokenID, c.BOSTokenID, c.EOSTokenID, c.DecoderStartID)
	}
	v, ok := c.matchVariant()
	if !ok {
		return fmt.Errorf("cohereasrv2: checkpoint matches no pinned variant (encoder hidden=%d inter=%d layers=%d, decoder layers=%d, boundary layer=%d); pinned variants: 2.0 and nano",
			c.Encoder.HiddenSize, c.Encoder.IntermediateSize, c.Encoder.NumHiddenLayers,
			c.Decoder.NumHiddenLayers, c.Alignment.WordBoundaryLayer)
	}
	e := c.Encoder
	if e.ModelType != "cohere_asr_v2_encoder" || e.NumHeads != 8 || e.HiddenAct != "silu" ||
		e.AttentionBias || !e.MLPBias || !e.QKNorm || e.NumMelBins != 128 ||
		e.ConvKernelSize != 9 || !e.ConvolutionBias || e.SubsamplingConv != 256 ||
		e.SubsampleStride != 2 || e.SubsampleKernel != 3 || e.FFResidualScale != 0.5 {
		return fmt.Errorf("cohereasrv2: encoder contract mismatch: %+v", e)
	}
	if e.RMSNormEps <= 0 || e.RopeParams.RopeTheta <= 0 {
		return fmt.Errorf("cohereasrv2: encoder numeric contract mismatch: %+v", e)
	}
	d := c.Decoder
	if d.ModelType != "cohere_asr_v2_decoder" || d.HiddenSize != 1024 ||
		d.NumHeads != 8 || d.NumKVHeads != 4 || d.HeadDim != 128 || d.IntermediateSize != 3072 ||
		d.HiddenAct != "silu" || d.AttentionBias || d.MLPBias || d.MaxPositions != 4096 ||
		d.EncoderHiddenSize != v.EncHidden {
		return fmt.Errorf("cohereasrv2: decoder contract mismatch: %+v", d)
	}
	if d.RMSNormEps <= 0 || d.RopeParams.RopeTheta <= 0 {
		return fmt.Errorf("cohereasrv2: decoder numeric contract mismatch: %+v", d)
	}
	a := c.Alignment
	if a.ModelType != "cohere_asr_v2_alignment_head" || a.WordTimestampLayer != 8 ||
		a.VocabSize != 14965 || a.WordBoundaryLayer != v.BoundaryLayer || a.HiddenSize != 256 ||
		a.KernelSize != 5 || len(a.WordBoundaryDilations) != 4 ||
		a.WordBoundaryDilations[0] != 1 || a.WordBoundaryDilations[1] != 2 ||
		a.WordBoundaryDilations[2] != 4 || a.WordBoundaryDilations[3] != 8 {
		return fmt.Errorf("cohereasrv2: alignment contract mismatch: %+v", a)
	}
	return nil
}
