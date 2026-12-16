package model

import (
	"github.com/rcarmo/go-pherence/backends/mlx"
	"github.com/rcarmo/go-pherence/loader/gguf"
	"github.com/rcarmo/go-pherence/loader/tokenizer"
	"github.com/rcarmo/go-pherence/model/common"
	"github.com/rcarmo/go-pherence/runtime/kv"
	"github.com/rcarmo/go-pherence/tensor"
)

// QuantWeight holds GPTQ INT4 weight data for on-the-fly dequantization.
type QuantWeight struct {
	QWeight []int32   // [inDim/8, outDim] packed
	GIdx    []int32   // [inDim] group index
	Scales  []float32 // [numGroups, outDim]
	InDim   int
	OutDim  int
}

// BF16Weight holds a projection weight in native BF16 (raw uint16) form,
// row-major [OutDim, InDim], for bandwidth-bound decode GEMV: streaming
// weights at 2 bytes instead of 4 halves per-token DRAM traffic. For
// BF16-native checkpoints the F32→BF16 truncation round-trips losslessly.
type BF16Weight struct {
	Data   []uint16 // row-major [OutDim, InDim]
	InDim  int
	OutDim int
}

type LlamaConfig = common.Config

// LlamaModel holds loaded weights for a LLaMA-style decoder.
type LlamaModel struct {
	Config LlamaConfig
	Tok    *tokenizer.Tokenizer // optional, for chat templates

	EmbedTokens     *tensor.Tensor    // [vocab, hidden]
	EmbedTokensGGUF *gguf.QuantMatrix // [vocab, hidden] quantized GGUF matrix

	EmbedPerLayer      []float32
	EmbedPerLayerGGUF  *gguf.QuantMatrix
	PerLayerModelProj  []float32
	PerLayerProjNorm   []float32
	PerLayerInputScale float32
	PerLayerProjScale  float32
	EmbedPerLayerScale float32
	Norm               *tensor.Tensor
	LMHead             *tensor.Tensor
	LMHeadMLX          *mlx.QuantWeight
	LMHeadGGUF         *gguf.QuantMatrix
	LMHeadBF16         *BF16Weight
	SuppressTokens     []int

	Layers []LlamaLayer

	RopeFreqs     []float32
	RopeFreqsSWA  []float32
	RopeFreqsFull []float32
	RopeHalfSWA   int
	RopeHalfFull  int
	ropeState     *ropeCacheState
	// ropeFactors are per-pair frequency divisors (LongRoPE long_factor); nil
	// means the standard theta^(-2i/nDims) spectrum. ropeAttnScale multiplies
	// every cos/sin entry (LongRoPE attention scaling); 1 means no scaling.
	ropeFactors   []float32
	ropeAttnScale float32
	Large         bool
	Quantized     bool
	OnTheFlyQuant bool
	// UseBF16Decode routes legacy-CPU decode GEMVs (and LM-head logits)
	// through the native-BF16 weight copies built by EnableBF16Decode.
	UseBF16Decode bool

	EnableTurboQuant bool
	TurboQuantConfig *kv.TurboQuantConfig
	TurboQuantStates map[int]*kv.TurboQuantState
	REAP             *REAPConfig
}

type LlamaLayer struct {
	InputNorm     *tensor.Tensor
	PostNorm      *tensor.Tensor
	PreFFNNorm    *tensor.Tensor
	VNorm         *tensor.Tensor
	LayerScalar   float32
	HeadDimLocal  int
	HasKV         bool
	KVSourceLayer int

	PLIGate     []float32
	PLIProj     []float32
	PLIGateGGUF *gguf.QuantMatrix
	PLIProjGGUF *gguf.QuantMatrix
	PLIPostNorm []float32
	PostFFNNorm *tensor.Tensor

	QW, KW, VW, OW                 *tensor.Tensor
	QWGGUF, KWGGUF, VWGGUF, OWGGUF *gguf.QuantMatrix
	QB, KB, VB                     *tensor.Tensor
	QNorm, KNorm                   *tensor.Tensor

	QWq, KWq, VWq, OWq   *QuantWeight
	GateWq, UpWq, DownWq *QuantWeight

	QWm, KWm, VWm, OWm   *mlx.QuantWeight
	GateWm, UpWm, DownWm *mlx.QuantWeight

	QWbf, KWbf, VWbf, OWbf  *BF16Weight
	GateWbf, UpWbf, DownWbf *BF16Weight

	GateW, UpW, DownW             *tensor.Tensor
	GateWGGUF, UpWGGUF, DownWGGUF *gguf.QuantMatrix

	IsMoE       bool
	RouterW     *mlx.QuantWeight
	ExpertGateW []*mlx.QuantWeight
	ExpertUpW   []*mlx.QuantWeight
	ExpertDownW []*mlx.QuantWeight
}
