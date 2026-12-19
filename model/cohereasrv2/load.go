package cohereasrv2

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"unsafe"

	"github.com/rcarmo/go-pherence/loader/weights"
)

// Pinned graph constants. They mirror the reference contract exactly; a
// checkpoint that disagrees fails at load instead of silently changing shape.
// The Enc* entries are the 2.0 variant's widths, kept for compatibility and
// documentation; the renderable widths come from the resolved Variant
// (Model.encH/encI/encD) because nano differs.
const (
	VocabSize   = 16384
	DecHidden   = 1024
	KVHidden    = 512
	MaxNewLimit = 512
	PromptLen   = 6
	MelBands    = 128
	BlankID     = 14964
	CTCPad      = 14976
	WordWidth   = 256
	EncHidden   = 1280
	EncHeads    = 8
	EncHeadDim  = 160
	EncInter    = 3840
	DecInter    = 3072
)

// Model is the complete native Cohere Transcribe 2.0 graph: widened F32
// weights, the decoder vocabulary, and (optionally) the alignment heads with
// their BPE. Close releases the mapped checkpoint.
type Model struct {
	Config Config
	Vocab  []string // [VocabSize] token strings with ▁ already mapped to space
	source weights.Source

	// Variant-resolved encoder widths (set in Load from the matched
	// Variant; Check guarantees a match before Load renders anything).
	encH int // encoder hidden width
	encI int // encoder FFN intermediate width
	encD int // encoder attention head dim

	pre     preEncodeWeights
	enc     []encLayer
	encNorm []float32
	bridge  []float32 // [DecHidden,EncHidden]
	bridgeP []float32 // prepacked bridge panels (nil when unpacked)

	emb     []float32 // [VocabSize,DecHidden] (tied LM head)
	decNorm []float32
	dec     []decLayer
	// embBf is the BF16 round-to-nearest copy of emb for the batch=1 LM-head
	// GEMV; bf16Decode gates the BF16 decode path (see EnableBF16Decode).
	embBf      []uint16
	bf16Decode bool
	// ropeEnc/ropeDec hold precomputed cos/sin rotary tables (see
	// buildRoPETable) so attention head-norm never recomputes pow/cos/sin
	// per element. Encoder positions stay below 512 (35 s audio caps the
	// subsampled step count at 438); decoder positions below 1024
	// (prompt 6 + MaxNewLimit 512).
	ropeEnc []float32
	ropeDec []float32

	timing *timingWeights // non-nil only for timed loads
}

type preEncodeWeights struct {
	// conv0: 2D stride-2 conv 1→256 k3; conv2/5: depthwise k3 s2; conv3/6: pointwise 1×1.
	conv0W, conv0B []float32 // [256*9], [256]
	conv2W, conv2B []float32
	conv3W, conv3B []float32 // [256*256], [256]
	conv5W, conv5B []float32
	conv6W, conv6B []float32
	outW           []float32 // [EncHidden,4096]
	outB           []float32 // [EncHidden]
	// outP/conv3P/conv6P hold prepacked panels (see encFF).
	outP           []float32
	conv3P, conv6P []float32
}

type encFF struct {
	norm []float32 // [EncHidden]
	// gateW/upW/downW are zero-copy BF16 views into the mmap'd checkpoint;
	// gemmRowsPBf16 widens each into scratch per call. Biases stay F32.
	gateW      []uint16 // [EncInter,EncHidden]
	upW        []uint16 // [EncInter,EncHidden]
	downW      []uint16 // [EncHidden,EncInter]
	gateB, upB []float32
	downB      []float32 // [EncHidden]
}

type encAttn struct {
	norm []float32 // [EncHidden]
	// qW/kW/vW/outW are zero-copy BF16 views (see encFF); norms/bias stay F32.
	qW, kW, vW []uint16 // [EncHidden,EncHidden] (no bias)
	outW       []uint16
	qN, kN     []float32 // [EncHeadDim]
	outB       []float32
}

type encLayer struct {
	ff1      encFF
	ff2      encFF
	self     encAttn
	normConv []float32
	pw1W     []uint16  // [2*EncHidden,EncHidden] BF16 view
	pw1B     []float32 // [2*EncHidden]
	// dwW/dwB carry the BatchNorm folded into the depthwise kernel.
	dwW  []float32 // [EncHidden*9]
	dwB  []float32 // [EncHidden]
	pw2W []uint16  // [EncHidden,EncHidden] BF16 view
	pw2B []float32
}

type decLayer struct {
	selfNorm []float32 // [DecHidden]
	selfQW   []float32 // [DecHidden,DecHidden]
	selfKW   []float32 // [KVHidden,DecHidden]
	selfVW   []float32
	selfQN   []float32 // [128]
	selfKN   []float32
	selfOW   []float32 // [DecHidden,DecHidden]

	crossNorm []float32
	crossQW   []float32 // [DecHidden,DecHidden]
	crossKW   []float32 // [DecHidden,DecHidden]
	crossVW   []float32
	// crossKP/crossVP hold prepacked panels; these weights run at
	// batch=steps during the encoder pass (see pack.go).
	crossKP, crossVP []float32
	crossQN          []float32 // [128]
	crossKN          []float32
	crossOW          []float32

	ffnNorm []float32
	gateW   []float32 // [DecInter,DecHidden]
	upW     []float32
	downW   []float32 // [DecHidden,DecInter]

	// BF16 round-to-nearest copies of the nine matrices the autoregressive
	// (batch=1) decode GEMV streams, so decode can read half the weight bytes
	// per token. Populated by EnableBF16Decode; nil keeps the F32 path. The
	// batched prompt pass and the encoder keep using the F32 weights.
	selfQWBf, selfKWBf, selfVWBf, selfOWBf []uint16
	crossQWBf, crossOWBf                   []uint16
	gateWBf, upWBf, downWBf                []uint16
}

type timingBlock struct {
	normW, normB []float32 // [WordWidth]
	convW        []float32 // [WordWidth,WordWidth*5]
	convB        []float32 // [WordWidth]
	pwW, pwB     []float32 // [WordWidth,WordWidth], [WordWidth]
	convP, pwP   []float32 // prepacked panels (see encFF)
}

type timingWeights struct {
	ctcW    []float32 // [BlankID+1,EncHidden]
	ctcBias []float32 // [BlankID+1]
	encW    []float32 // [WordWidth,EncHidden]
	melW    []float32 // [WordWidth,MelBands*5]
	// ctcP/encWP/melP hold prepacked panels (see encFF).
	ctcP   []float32
	encWP  []float32
	melP   []float32
	sub    []float32 // [8*WordWidth] (sub + enc_proj.bias + mel_proj.bias folded)
	blocks [4]timingBlock
	classW []float32 // [2,WordWidth]
	classB []float32 // [2]
	bpe    *alignBPE
}

// Load opens the pinned checkpoint directory, widens every BF16 tensor to F32
// execution weights and validates names/shapes against the pinned contract.
// When timed is true the auxiliary CTC/boundary heads and the alignment BPE
// are loaded as well.
func Load(modelDir string, timed bool) (*Model, error) {
	cfg, err := LoadConfig(modelDir)
	if err != nil {
		return nil, err
	}
	source, err := weights.OpenSafetensors(modelDir)
	if err != nil {
		return nil, fmt.Errorf("cohereasrv2: open weights: %w", err)
	}
	fail := func(err error) (*Model, error) {
		_ = source.Close()
		return nil, err
	}
	m := &Model{Config: cfg, source: source}
	v, _ := cfg.matchVariant() // Check already rejected non-matching configs
	m.encH, m.encI, m.encD = v.EncHidden, v.EncInter, v.EncHeadDim

	vocab, err := loadVocabulary(modelDir)
	if err != nil {
		return fail(err)
	}
	m.Vocab = vocab

	if err := m.loadPreEncode(source); err != nil {
		return fail(err)
	}
	m.enc, err = m.loadEncoderLayers(source, cfg.Encoder.NumHiddenLayers)
	if err != nil {
		return fail(err)
	}
	m.encNorm, err = getF32(source, "encoder.final_norm.weight", m.encH)
	if err != nil {
		return fail(err)
	}
	m.bridge, err = getF32(source, "transf_decoder._decoder.encoder_bridge.weight", DecHidden, m.encH)
	if err != nil {
		return fail(err)
	}
	m.emb, err = getF32(source, "transf_decoder._decoder.embedding.token_embedding.weight", VocabSize, DecHidden)
	if err != nil {
		return fail(err)
	}
	m.decNorm, err = getF32(source, "transf_decoder._decoder.final_norm.weight", DecHidden)
	if err != nil {
		return fail(err)
	}
	m.dec, err = loadDecoderLayers(source, cfg.Decoder.NumHiddenLayers)
	if err != nil {
		return fail(err)
	}
	if timed {
		if err := m.loadTimingWeights(source, modelDir); err != nil {
			return fail(err)
		}
	}
	// The encoder GEMM weights are retained as zero-copy BF16 views into this
	// memory-mapped checkpoint (getBF16View), so the mapping must stay alive for
	// the model's lifetime. Those pages are reclaimable file cache rather than
	// anonymous heap — the point of this design. Close() unmaps them at teardown.
	// (Earlier revisions unmap'd here once every tensor had been copied to the
	// heap; that is reversed now that the heap F32/prepacked copies are gone.)

	if err := packExecutionWeights(m); err != nil {
		return fail(err)
	}
	m.ropeEnc = buildRoPETable(512, m.encD)
	m.ropeDec = buildRoPETable(1024, 128)
	return m, nil
}

// Close releases the mapped checkpoint source. Load already unmaps it once the
// weights are copied into the heap, so this is normally an idempotent no-op; it
// is kept for API compatibility and to guard against future lazy readers.
func (m *Model) Close() error {
	if m == nil || m.source == nil {
		return nil
	}
	err := m.source.Close()
	m.source = nil
	return err
}

func getF32(source weights.Source, name string, shape ...int) ([]float32, error) {
	values, got, err := source.GetFloat32(name)
	if err != nil {
		return nil, fmt.Errorf("cohereasrv2: load %s: %w", name, err)
	}
	if len(shape) > 0 && !sameShape(got, shape) {
		return nil, fmt.Errorf("cohereasrv2: tensor %s shape %v, want %v", name, got, shape)
	}
	return values, nil
}

// getBF16View returns a zero-copy BF16 view of a checkpoint tensor, borrowing
// bytes directly from the memory-mapped source with no heap copy. The view is
// valid only until the source is closed, so Load must retain the source for the
// model's lifetime; this keeps multi-gigabyte weights as reclaimable page cache
// rather than anonymous RAM. The tensor must be BF16 dtype.
func getBF16View(source weights.Source, name string, shape ...int) ([]uint16, error) {
	raw, dtype, got, err := source.GetRaw(name)
	if err != nil {
		return nil, fmt.Errorf("cohereasrv2: load %s: %w", name, err)
	}
	if dtype != "BF16" {
		return nil, fmt.Errorf("cohereasrv2: tensor %s is %s, want BF16", name, dtype)
	}
	if len(shape) > 0 && !sameShape(got, shape) {
		return nil, fmt.Errorf("cohereasrv2: tensor %s shape %v, want %v", name, got, shape)
	}
	if len(raw)%2 != 0 {
		return nil, fmt.Errorf("cohereasrv2: tensor %s byte length %d not divisible by 2", name, len(raw))
	}
	// BF16 is stored little-endian, identical to the native uint16 layout on
	// arm64/amd64, so reinterpreting the borrowed bytes is exact and lossless.
	return unsafe.Slice((*uint16)(unsafe.Pointer(unsafe.SliceData(raw))), len(raw)/2), nil
}

func sameShape(got, want []int) bool {
	if len(got) != len(want) {
		return false
	}
	for i := range got {
		if got[i] != want[i] {
			return false
		}
	}
	return true
}

func (m *Model) loadPreEncode(source weights.Source) error {
	var err error
	m.pre.conv0W, err = getF32(source, "encoder.pre_encode.conv.0.weight", 256, 1, 3, 3)
	if err != nil {
		return err
	}
	m.pre.conv0B, err = getF32(source, "encoder.pre_encode.conv.0.bias", 256)
	if err != nil {
		return err
	}
	m.pre.conv2W, err = getF32(source, "encoder.pre_encode.conv.2.weight", 256, 1, 3, 3)
	if err != nil {
		return err
	}
	m.pre.conv2B, err = getF32(source, "encoder.pre_encode.conv.2.bias", 256)
	if err != nil {
		return err
	}
	m.pre.conv3W, err = getF32(source, "encoder.pre_encode.conv.3.weight", 256, 256, 1, 1)
	if err != nil {
		return err
	}
	m.pre.conv3B, err = getF32(source, "encoder.pre_encode.conv.3.bias", 256)
	if err != nil {
		return err
	}
	m.pre.conv5W, err = getF32(source, "encoder.pre_encode.conv.5.weight", 256, 1, 3, 3)
	if err != nil {
		return err
	}
	m.pre.conv5B, err = getF32(source, "encoder.pre_encode.conv.5.bias", 256)
	if err != nil {
		return err
	}
	m.pre.conv6W, err = getF32(source, "encoder.pre_encode.conv.6.weight", 256, 256, 1, 1)
	if err != nil {
		return err
	}
	m.pre.conv6B, err = getF32(source, "encoder.pre_encode.conv.6.bias", 256)
	if err != nil {
		return err
	}
	m.pre.outW, err = getF32(source, "encoder.pre_encode.out.weight", m.encH, 4096)
	if err != nil {
		return err
	}
	m.pre.outB, err = getF32(source, "encoder.pre_encode.out.bias", m.encH)
	return err
}

func (m *Model) loadEncoderLayers(source weights.Source, n int) ([]encLayer, error) {
	layers := make([]encLayer, 0, n)
	for i := 0; i < n; i++ {
		p := fmt.Sprintf("encoder.layers.%d.", i)
		var l encLayer
		var err error
		l.ff1.norm, err = getF32(source, p+"norm_feed_forward1.weight", m.encH)
		if err != nil {
			return nil, err
		}
		if l.ff1.gateW, err = getBF16View(source, p+"feed_forward1.gate_proj.weight", m.encI, m.encH); err != nil {
			return nil, err
		}
		if l.ff1.gateB, err = getF32(source, p+"feed_forward1.gate_proj.bias", m.encI); err != nil {
			return nil, err
		}
		if l.ff1.upW, err = getBF16View(source, p+"feed_forward1.up_proj.weight", m.encI, m.encH); err != nil {
			return nil, err
		}
		if l.ff1.upB, err = getF32(source, p+"feed_forward1.up_proj.bias", m.encI); err != nil {
			return nil, err
		}
		if l.ff1.downW, err = getBF16View(source, p+"feed_forward1.down_proj.weight", m.encH, m.encI); err != nil {
			return nil, err
		}
		if l.ff1.downB, err = getF32(source, p+"feed_forward1.down_proj.bias", m.encH); err != nil {
			return nil, err
		}
		l.ff2.norm, err = getF32(source, p+"norm_feed_forward2.weight", m.encH)
		if err != nil {
			return nil, err
		}
		if l.ff2.gateW, err = getBF16View(source, p+"feed_forward2.gate_proj.weight", m.encI, m.encH); err != nil {
			return nil, err
		}
		if l.ff2.gateB, err = getF32(source, p+"feed_forward2.gate_proj.bias", m.encI); err != nil {
			return nil, err
		}
		if l.ff2.upW, err = getBF16View(source, p+"feed_forward2.up_proj.weight", m.encI, m.encH); err != nil {
			return nil, err
		}
		if l.ff2.upB, err = getF32(source, p+"feed_forward2.up_proj.bias", m.encI); err != nil {
			return nil, err
		}
		if l.ff2.downW, err = getBF16View(source, p+"feed_forward2.down_proj.weight", m.encH, m.encI); err != nil {
			return nil, err
		}
		if l.ff2.downB, err = getF32(source, p+"feed_forward2.down_proj.bias", m.encH); err != nil {
			return nil, err
		}
		l.self.norm, err = getF32(source, p+"norm_self_att.weight", m.encH)
		if err != nil {
			return nil, err
		}
		if l.self.qW, err = getBF16View(source, p+"self_attn.linear_q.weight", m.encH, m.encH); err != nil {
			return nil, err
		}
		if l.self.kW, err = getBF16View(source, p+"self_attn.linear_k.weight", m.encH, m.encH); err != nil {
			return nil, err
		}
		if l.self.vW, err = getBF16View(source, p+"self_attn.linear_v.weight", m.encH, m.encH); err != nil {
			return nil, err
		}
		if l.self.qN, err = getF32(source, p+"self_attn.q_norm.weight", m.encD); err != nil {
			return nil, err
		}
		if l.self.kN, err = getF32(source, p+"self_attn.k_norm.weight", m.encD); err != nil {
			return nil, err
		}
		if l.self.outW, err = getBF16View(source, p+"self_attn.linear_out.weight", m.encH, m.encH); err != nil {
			return nil, err
		}
		if l.self.outB, err = getF32(source, p+"self_attn.linear_out.bias", m.encH); err != nil {
			return nil, err
		}
		l.normConv, err = getF32(source, p+"norm_conv.weight", m.encH)
		if err != nil {
			return nil, err
		}
		if l.pw1W, err = getBF16View(source, p+"conv.pointwise_conv1.weight", 2*m.encH, m.encH, 1); err != nil {
			return nil, err
		}
		if l.pw1B, err = getF32(source, p+"conv.pointwise_conv1.bias", 2*m.encH); err != nil {
			return nil, err
		}
		dwW, err := getF32(source, p+"conv.depthwise_conv.weight", m.encH, 1, 9)
		if err != nil {
			return nil, err
		}
		dwB, err := getF32(source, p+"conv.depthwise_conv.bias", m.encH)
		if err != nil {
			return nil, err
		}
		mu, err := getF32(source, p+"conv.batch_norm.running_mean", m.encH)
		if err != nil {
			return nil, err
		}
		varVar, err := getF32(source, p+"conv.batch_norm.running_var", m.encH)
		if err != nil {
			return nil, err
		}
		gain, err := getF32(source, p+"conv.batch_norm.weight", m.encH)
		if err != nil {
			return nil, err
		}
		bnB, err := getF32(source, p+"conv.batch_norm.bias", m.encH)
		if err != nil {
			return nil, err
		}
		// Fold BatchNorm into the per-channel depthwise kernel once at load.
		l.dwW = make([]float32, m.encH*9)
		l.dwB = make([]float32, m.encH)
		foldDepthwise(&l.dwW, &l.dwB, dwW, dwB, mu, varVar, gain, bnB, m.encH)
		if l.pw2W, err = getBF16View(source, p+"conv.pointwise_conv2.weight", m.encH, m.encH, 1); err != nil {
			return nil, err
		}
		if l.pw2B, err = getF32(source, p+"conv.pointwise_conv2.bias", m.encH); err != nil {
			return nil, err
		}
		layers = append(layers, l)
	}
	return layers, nil
}

// foldDepthwise writes the BatchNorm-folded depthwise kernel and bias.
// BatchNorm over a depthwise conv output channel c is
//
//	y = gain[c] * (u - mu[c]) / sqrt(var[c] + eps) + bnBias[c]
//
// with u = conv(x). Folding into the kernel (multiplied by s = gain/sqrt(...))
// gives kernel' = s * kernel and bias' = s * (convBias[c] - mu[c]) + bnBias[c].
func foldDepthwise(kernW, kernB *[]float32, dwW, dwB, mu, varVar, gain, bnB []float32, width int) {
	k := *kernW
	b := *kernB
	for c := 0; c < width; c++ {
		s := gain[c] / float32(math.Sqrt(float64(varVar[c])+1e-5))
		b[c] = s*(dwB[c]-mu[c]) + bnB[c]
		for j := 0; j < 9; j++ {
			k[c*9+j] = s * dwW[c*9+j]
		}
	}
}

func loadDecoderLayers(source weights.Source, n int) ([]decLayer, error) {
	layers := make([]decLayer, 0, n)
	for i := 0; i < n; i++ {
		p := fmt.Sprintf("transf_decoder._decoder.layers.%d.", i)
		var l decLayer
		var err error
		if l.selfNorm, err = getF32(source, p+"self_norm.weight", DecHidden); err != nil {
			return nil, err
		}
		if l.selfQW, err = getF32(source, p+"self_attention.q_proj.weight", DecHidden, DecHidden); err != nil {
			return nil, err
		}
		if l.selfKW, err = getF32(source, p+"self_attention.k_proj.weight", KVHidden, DecHidden); err != nil {
			return nil, err
		}
		if l.selfVW, err = getF32(source, p+"self_attention.v_proj.weight", KVHidden, DecHidden); err != nil {
			return nil, err
		}
		if l.selfQN, err = getF32(source, p+"self_attention.q_norm.weight", 128); err != nil {
			return nil, err
		}
		if l.selfKN, err = getF32(source, p+"self_attention.k_norm.weight", 128); err != nil {
			return nil, err
		}
		if l.selfOW, err = getF32(source, p+"self_attention.o_proj.weight", DecHidden, DecHidden); err != nil {
			return nil, err
		}
		if l.crossNorm, err = getF32(source, p+"cross_norm.weight", DecHidden); err != nil {
			return nil, err
		}
		if l.crossQW, err = getF32(source, p+"cross_attention.q_proj.weight", DecHidden, DecHidden); err != nil {
			return nil, err
		}
		if l.crossKW, err = getF32(source, p+"cross_attention.k_proj.weight", DecHidden, DecHidden); err != nil {
			return nil, err
		}
		if l.crossVW, err = getF32(source, p+"cross_attention.v_proj.weight", DecHidden, DecHidden); err != nil {
			return nil, err
		}
		if l.crossQN, err = getF32(source, p+"cross_attention.q_norm.weight", 128); err != nil {
			return nil, err
		}
		if l.crossKN, err = getF32(source, p+"cross_attention.k_norm.weight", 128); err != nil {
			return nil, err
		}
		if l.crossOW, err = getF32(source, p+"cross_attention.o_proj.weight", DecHidden, DecHidden); err != nil {
			return nil, err
		}
		if l.ffnNorm, err = getF32(source, p+"ffn_norm.weight", DecHidden); err != nil {
			return nil, err
		}
		if l.gateW, err = getF32(source, p+"ffn.gate_proj.weight", DecInter, DecHidden); err != nil {
			return nil, err
		}
		if l.upW, err = getF32(source, p+"ffn.up_proj.weight", DecInter, DecHidden); err != nil {
			return nil, err
		}
		if l.downW, err = getF32(source, p+"ffn.down_proj.weight", DecHidden, DecInter); err != nil {
			return nil, err
		}
		layers = append(layers, l)
	}
	return layers, nil
}

func (m *Model) loadTimingWeights(source weights.Source, modelDir string) error {
	tw := &timingWeights{}
	var err error
	if tw.ctcW, err = getF32(source, "aux_ctc.heads.8.net.1.weight", BlankID+1, m.encH, 1); err != nil {
		return err
	}
	if tw.ctcBias, err = getF32(source, "aux_ctc.heads.8.net.1.bias", BlankID+1); err != nil {
		return err
	}
	const base = "aux_ctc.boundary_head."
	encW, err := getF32(source, base+"enc_proj.weight", WordWidth, m.encH)
	if err != nil {
		return err
	}
	encB, err := getF32(source, base+"enc_proj.bias", WordWidth)
	if err != nil {
		return err
	}
	melW, err := getF32(source, base+"mel_proj.weight", WordWidth, MelBands, 5)
	if err != nil {
		return err
	}
	melB, err := getF32(source, base+"mel_proj.bias", WordWidth)
	if err != nil {
		return err
	}
	sub, err := getF32(source, base+"sub", 8, WordWidth)
	if err != nil {
		return err
	}
	tw.encW = encW
	tw.melW = melW
	// Fold the two projection biases into the 8×256 sub tensor once.
	tw.sub = make([]float32, 8*WordWidth)
	for i := range tw.sub {
		tw.sub[i] = sub[i] + encB[i%WordWidth] + melB[i%WordWidth]
	}
	for i := 0; i < 4; i++ {
		p := fmt.Sprintf("%sblocks.%d.", base, i)
		var blk timingBlock
		if blk.normW, err = getF32(source, p+"norm.weight", WordWidth); err != nil {
			return err
		}
		if blk.normB, err = getF32(source, p+"norm.bias", WordWidth); err != nil {
			return err
		}
		if blk.convW, err = getF32(source, p+"conv.weight", WordWidth, WordWidth, 5); err != nil {
			return err
		}
		if blk.convB, err = getF32(source, p+"conv.bias", WordWidth); err != nil {
			return err
		}
		if blk.pwW, err = getF32(source, p+"pw.weight", WordWidth, WordWidth, 1); err != nil {
			return err
		}
		if blk.pwB, err = getF32(source, p+"pw.bias", WordWidth); err != nil {
			return err
		}
		tw.blocks[i] = blk
	}
	if tw.classW, err = getF32(source, base+"out.weight", 2, WordWidth, 1); err != nil {
		return err
	}
	if tw.classB, err = getF32(source, base+"out.bias", 2); err != nil {
		return err
	}
	bpe, err := loadAlignBPE(filepath.Join(modelDir, "alignment_tokenizer", "tokenizer.json"))
	if err != nil {
		return err
	}
	tw.bpe = bpe
	m.timing = tw
	return nil
}

// loadVocabulary reads model.vocab from tokenizer.json and maps every ▁ to a
// space, matching the reference decoder's piece rendering. It validates the
// pinned sentinel entries.
func loadVocabulary(modelDir string) ([]string, error) {
	data, err := os.ReadFile(filepath.Join(modelDir, "tokenizer.json"))
	if err != nil {
		return nil, fmt.Errorf("cohereasrv2: read tokenizer.json: %w", err)
	}
	var raw struct {
		Model struct {
			Vocab map[string]int `json:"vocab"`
		} `json:"model"`
	}
	if err := json.Unmarshal(data, &raw); err != nil {
		return nil, fmt.Errorf("cohereasrv2: decode tokenizer.json: %w", err)
	}
	if len(raw.Model.Vocab) != VocabSize {
		return nil, fmt.Errorf("cohereasrv2: tokenizer vocab size %d, want %d", len(raw.Model.Vocab), VocabSize)
	}
	vocab := make([]string, VocabSize)
	for word, id := range raw.Model.Vocab {
		if id < 0 || id >= VocabSize {
			return nil, fmt.Errorf("cohereasrv2: tokenizer id %d out of range for %q", id, word)
		}
		if vocab[id] != "" {
			return nil, fmt.Errorf("cohereasrv2: duplicate tokenizer id %d", id)
		}
		vocab[id] = strings.ReplaceAll(word, "▁", " ")
	}
	if vocab[13764] != " " || vocab[3] != "<|endoftext|>" || vocab[221] != "<|verbatim|>" || vocab[222] != "<|clean|>" {
		return nil, fmt.Errorf("cohereasrv2: tokenizer sentinel contract mismatch")
	}
	return vocab, nil
}

// finiteF32 reports whether every value is finite (no NaN/Inf).
func finiteF32(values []float32) bool {
	for _, v := range values {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return false
		}
	}
	return true
}
