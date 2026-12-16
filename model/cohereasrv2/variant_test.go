package cohereasrv2

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

// TestLoadConfigPinnedFixtures loads the real config.json files of both pinned
// checkpoints (vendored under testdata/) and requires Check to accept them.
// The fixtures are the contract: if a future edit to Check rejects either
// file, the regression is caught offline without any model download.
func TestLoadConfigPinnedFixtures(t *testing.T) {
	for _, dir := range []string{"testdata/2.0", "testdata/nano"} {
		cfg, err := LoadConfig(dir)
		if err != nil {
			t.Errorf("%s: LoadConfig: %v", dir, err)
			continue
		}
		v, ok := cfg.matchVariant()
		if !ok {
			t.Errorf("%s: config matched no variant after Check passed", dir)
			continue
		}
		t.Logf("%s: variant %s (enc %d/%d/%d, dec %d, boundary %d)",
			dir, v.Name, v.EncHidden, v.EncInter, v.EncLayers, v.DecLayers, v.BoundaryLayer)
		if v.Name == "nano" && cfg.Decoder.EncoderHiddenSize != 768 {
			t.Errorf("nano fixture: encoder_hidden_size %d, want 768", cfg.Decoder.EncoderHiddenSize)
		}
		if v.Name == "2.0" && cfg.Encoder.HiddenSize != 1280 {
			t.Errorf("2.0 fixture: encoder hidden %d, want 1280", cfg.Encoder.HiddenSize)
		}
	}
}

// validVariantConfig builds a config that satisfies the shared contract for
// the given variant, used as the base for rejection tests.
func validVariantConfig(v Variant) Config {
	return Config{
		Architectures:  []string{UpstreamArchitecture},
		ModelType:      UpstreamModelType,
		VocabSize:      16384,
		PadTokenID:     PadTokenID,
		BOSTokenID:     BOSTokenID,
		EOSTokenID:     EOSTokenID,
		DecoderStartID: DecoderStartID,
		Encoder: EncoderConfig{
			ModelType:        "cohere_asr_v2_encoder",
			HiddenSize:       v.EncHidden,
			NumHiddenLayers:  v.EncLayers,
			NumHeads:         8,
			IntermediateSize: v.EncInter,
			HiddenAct:        "silu",
			MLPBias:          true,
			QKNorm:           true,
			NumMelBins:       128,
			ConvKernelSize:   9,
			ConvolutionBias:  true,
			SubsamplingConv:  256,
			SubsampleStride:  2,
			SubsampleKernel:  3,
			FFResidualScale:  0.5,
			RMSNormEps:       rmsEps,
			RopeParams:       RopeParams{RopeType: "default", RopeTheta: 10000},
		},
		Decoder: DecoderConfig{
			ModelType:         "cohere_asr_v2_decoder",
			HiddenSize:        DecHidden,
			NumHiddenLayers:   v.DecLayers,
			NumHeads:          8,
			NumKVHeads:        4,
			HeadDim:           128,
			IntermediateSize:  DecInter,
			HiddenAct:         "silu",
			MaxPositions:      4096,
			EncoderHiddenSize: v.EncHidden,
			RMSNormEps:        rmsEps,
			RopeParams:        RopeParams{RopeType: "default", RopeTheta: 10000},
		},
		Alignment: AlignmentConfig{
			ModelType:             "cohere_asr_v2_alignment_head",
			WordTimestampLayer:    8,
			VocabSize:             14965,
			WordBoundaryLayer:     v.BoundaryLayer,
			HiddenSize:            256,
			KernelSize:            5,
			WordBoundaryDilations: []int{1, 2, 4, 8},
		},
	}
}

// TestCheckAcceptsBothVariants verifies every pinned variant passes Check.
func TestCheckAcceptsBothVariants(t *testing.T) {
	for _, v := range Variants {
		if err := validVariantConfig(v).Check(); err != nil {
			t.Errorf("variant %s: Check: %v", v.Name, err)
		}
	}
}

// TestCheckRejectsUnpinnedVariants mutates valid configs in ways that must
// fail: unpinned widths, mixed variants, and broken shared-contract fields.
func TestCheckRejectsUnpinnedVariants(t *testing.T) {
	nano := validVariantConfig(Variants[1])
	full := validVariantConfig(Variants[0])

	cases := []struct {
		name string
		base Config
		mut  func(c *Config)
	}{
		{"nano with 2.0 encoder width", nano, func(c *Config) {
			c.Encoder.HiddenSize = 1280
			c.Decoder.EncoderHiddenSize = 1280
		}},
		{"nano with 48 encoder layers", nano, func(c *Config) { c.Encoder.NumHiddenLayers = 48 }},
		{"nano with 3840 intermediate", nano, func(c *Config) { c.Encoder.IntermediateSize = 3840 }},
		{"nano with 8 decoder layers", nano, func(c *Config) { c.Decoder.NumHiddenLayers = 8 }},
		{"nano with 2.0 boundary layer", nano, func(c *Config) { c.Alignment.WordBoundaryLayer = 24 }},
		{"2.0 with nano boundary layer", full, func(c *Config) { c.Alignment.WordBoundaryLayer = 18 }},
		{"2.0 with nano encoder width", full, func(c *Config) {
			c.Encoder.HiddenSize = 768
			c.Encoder.IntermediateSize = 2304
			c.Decoder.EncoderHiddenSize = 768
		}},
		{"2.0 with 24 decoder layers", full, func(c *Config) { c.Decoder.NumHiddenLayers = 24 }},
		{"unknown encoder width", nano, func(c *Config) {
			c.Encoder.HiddenSize = 1024
			c.Decoder.EncoderHiddenSize = 1024
		}},
		{"wrong model type", nano, func(c *Config) { c.ModelType = "whisper" }},
		{"wrong vocab", nano, func(c *Config) { c.VocabSize = 51872 }},
		{"wrong mel bins", nano, func(c *Config) { c.Encoder.NumMelBins = 80 }},
		{"decoder encoder-hidden disagrees with variant", nano, func(c *Config) {
			c.Decoder.EncoderHiddenSize = 512
		}},
		{"alignment vocab drift", nano, func(c *Config) { c.Alignment.VocabSize = 14964 }},
	}
	for _, tc := range cases {
		cfg := tc.base
		tc.mut(&cfg)
		if err := cfg.Check(); err == nil {
			t.Errorf("%s: Check passed, want error", tc.name)
		}
	}
}

// TestLoadConfigRejectsTamperedFixture swaps the nano fixture's encoder width
// for the 2.0 value (keeping nano's layer counts) and requires LoadConfig to
// reject the mix through the JSON path: no pinned variant matches.
func TestLoadConfigRejectsTamperedFixture(t *testing.T) {
	path := filepath.Join("testdata", "nano", "config.json")
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var cfg Config
	if err := json.Unmarshal(data, &cfg); err != nil {
		t.Fatal(err)
	}
	cfg.Encoder.HiddenSize = 1280
	cfg.Decoder.EncoderHiddenSize = 1280
	tampered, err := json.Marshal(cfg)
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "config.json"), tampered, 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadConfig(dir); err == nil {
		t.Fatal("tampered config (2.0 width + nano layer counts): LoadConfig passed, want error")
	}
}
