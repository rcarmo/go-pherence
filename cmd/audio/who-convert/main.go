// Command who-convert converts the desert-ant-labs/who ONNX exports (plus
// LiteRT sidecars) into the native model directory consumed by model/who.
//
// Usage:
//
//	who-convert -src /path/to/who-model -out /path/to/who-native
//
// -src must contain the published artifacts:
//
//	onnx-int8/encoder_6000.onnx      onnx-int8/encoder_30000.onnx
//	onnx-int8/queries_6000.onnx      onnx-int8/queries_30000.onnx
//	onnx-int8/voice_3256.onnx
//	litert-int8/who_meta.json        litert-int8/who_mel_banks.f32
//	litert-int8/who_voice_banks.f32  litert-int8/who_embed.f16
//
// Output (-out):
//
//	who.json                        meta + conversion record
//	graphs.json                     all five graphs in native form
//	weights_<graph>.safetensors    per-graph tensors
//	weights_frontend.safetensors   mel banks, voice banks, embed MLP
//
// MatMulNBits weights are dequantized to float32 in NT-GEMM layout:
//
//	W[n, k] = (float32(B[n, k/block, k%block]) - 128) * scale[n, k/block]
//
// where B is uint8 holding the int8 codes with a +128 offset (verified
// bit-exact against onnxruntime). Stored [N, K] row-major so C = A @ Wᵀ runs
// through the packed NT GEMM in backends/simd. Constant node tensors are materialized as named tensors and
// the node is rewritten to reference them. Everything else passes through
// with its attributes copied verbatim.
//
// The weights are NOT redistributed by this repository; -src points at a
// local copy of the published artifacts (see /home/me/plan.md).
package main

import (
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"time"

	"github.com/rcarmo/go-pherence/loader/onnx"
	safetensors "github.com/rcarmo/go-pherence/loader/safetensors"
)

const graphFormat = 1

var graphFiles = []string{
	"encoder_6000", "encoder_30000",
	"queries_6000", "queries_30000",
	"voice_3256",
}

type nodeJSON struct {
	Op      string         `json:"op"`
	Name    string         `json:"name,omitempty"`
	Inputs  []string       `json:"inputs"`
	Outputs []string       `json:"outputs"`
	Attrs   map[string]any `json:"attrs,omitempty"`
}

type ioJSON struct {
	Name  string `json:"name"`
	Elem  string `json:"elem"`
	Shape []int  `json:"shape,omitempty"`
}

type graphJSON struct {
	Weights string     `json:"weights"`
	Inputs  []ioJSON   `json:"inputs"`
	Outputs []ioJSON   `json:"outputs"`
	Nodes   []nodeJSON `json:"nodes"`
}

type graphsFile struct {
	Format int                   `json:"format"`
	Graphs map[string]*graphJSON `json:"graphs"`
}

func main() {
	if err := run(os.Args[1:], os.Stdout, os.Stderr); err != nil {
		fmt.Fprintln(os.Stderr, "who-convert:", err)
		os.Exit(1)
	}
}

func run(args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("who-convert", flag.ContinueOnError)
	fs.SetOutput(stderr)
	src := fs.String("src", "", "source directory containing onnx-int8/ and litert-int8/")
	out := fs.String("out", "", "output directory for the native model")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() != 0 {
		return fmt.Errorf("unexpected positional arguments: %v", fs.Args())
	}
	if *src == "" || *out == "" {
		return fmt.Errorf("both -src and -out are required")
	}
	if err := os.MkdirAll(*out, 0o755); err != nil {
		return err
	}

	// who_meta.json is carried over verbatim plus a conversion record.
	metaRaw, err := os.ReadFile(filepath.Join(*src, "litert-int8", "who_meta.json"))
	if err != nil {
		return fmt.Errorf("reading who_meta.json: %w", err)
	}
	var meta map[string]any
	if err := json.Unmarshal(metaRaw, &meta); err != nil {
		return fmt.Errorf("parsing who_meta.json: %w", err)
	}

	gf := &graphsFile{Format: graphFormat, Graphs: map[string]*graphJSON{}}
	weights := map[string]map[string]safetensors.WriteTensor{} // graph name -> tensors
	frontend := map[string]safetensors.WriteTensor{}
	stats := map[string]any{}

	for _, name := range graphFiles {
		path := filepath.Join(*src, "onnx-int8", name+".onnx")
		m, err := onnx.ReadFile(path)
		if err != nil {
			return fmt.Errorf("reading %s: %w", path, err)
		}
		gj, tensors, err := convertGraph(name, m)
		if err != nil {
			return fmt.Errorf("converting %s: %w", name, err)
		}
		gf.Graphs[name] = gj
		weights[name] = tensors
		stats[name] = map[string]any{
			"nodes":   len(gj.Nodes),
			"tensors": len(tensors),
		}
		fmt.Fprintf(stdout, "%s: %d nodes, %d tensors\n", name, len(gj.Nodes), len(tensors))
	}

	if err := convertFrontend(filepath.Join(*src, "litert-int8"), frontend, stdout); err != nil {
		return err
	}

	// Write per-graph weight files.
	for name, tensors := range weights {
		file := "weights_" + name + ".safetensors"
		if err := safetensors.WriteFile(filepath.Join(*out, file), tensors); err != nil {
			return fmt.Errorf("writing %s: %w", file, err)
		}
		gf.Graphs[name].Weights = file
	}
	if err := safetensors.WriteFile(filepath.Join(*out, "weights_frontend.safetensors"), frontend); err != nil {
		return err
	}

	gb, err := json.MarshalIndent(gf, "", "  ")
	if err != nil {
		return err
	}
	if err := os.WriteFile(filepath.Join(*out, "graphs.json"), gb, 0o644); err != nil {
		return err
	}

	meta["conversion"] = map[string]any{
		"tool":       "who-convert",
		"converted":  time.Now().UTC().Format(time.RFC3339),
		"source_dir": *src,
		"graphs":     stats,
		"frontend":   "weights_frontend.safetensors",
		"notes": []string{
			"MatMulNBits dequantized to float32 NT layout W[n,k]=(uint8(B[n,k/blk,k%blk])-128)*scale[n,k/blk]",
			"Constant node tensors materialized as <node>#const",
			"mel/voice bank 8-byte shape headers stripped",
		},
	}
	mb, err := json.MarshalIndent(meta, "", "  ")
	if err != nil {
		return err
	}
	if err := os.WriteFile(filepath.Join(*out, "who.json"), mb, 0o644); err != nil {
		return err
	}
	fmt.Fprintf(stdout, "wrote %s (graphs.json, who.json, %d weight files)\n", *out, len(weights)+1)
	return nil
}

// convertGraph translates one ONNX model into the native graph form.
func convertGraph(name string, m *onnx.Model) (*graphJSON, map[string]safetensors.WriteTensor, error) {
	g := m.Graph
	gj := &graphJSON{}
	tensors := map[string]safetensors.WriteTensor{}

	for _, vi := range g.Input {
		gj.Inputs = append(gj.Inputs, ioJSON{Name: vi.Name, Elem: elemName(vi.ElemType), Shape: dimsInt(vi.Shape)})
	}
	for _, vi := range g.Output {
		gj.Outputs = append(gj.Outputs, ioJSON{Name: vi.Name, Elem: elemName(vi.ElemType), Shape: dimsInt(vi.Shape)})
	}

	initByName := map[string]*onnx.Tensor{}
	for i := range g.Initializer {
		t := &g.Initializer[i]
		initByName[t.Name] = t
		// MatMulNBits weight bytes and scales are consumed by the node
		// rewrite below; skip storing them raw.
	}
	// Mark initializers consumed by MatMulNBits.
	consumed := map[string]bool{}
	for _, n := range g.Node {
		if n.OpType == "MatMulNBits" && len(n.Input) >= 3 {
			consumed[n.Input[1]] = true
			consumed[n.Input[2]] = true
		}
	}
	for tName, t := range initByName {
		if consumed[tName] {
			continue
		}
		wt, err := tensorToWrite(t)
		if err != nil {
			return nil, nil, fmt.Errorf("initializer %q: %w", tName, err)
		}
		tensors[tName] = wt
	}

	// Validation: every node input must be a graph input, an initializer, a
	// constant produced earlier, or empty (optional input).
	defined := map[string]bool{}
	for _, vi := range g.Input {
		defined[vi.Name] = true
	}
	for tName := range initByName {
		defined[tName] = true
	}

	for _, n := range g.Node {
		switch n.OpType {
		case "MatMulNBits":
			nj, wt, err := convertMatMulNBits(n, initByName)
			if err != nil {
				return nil, nil, err
			}
			for k, v := range wt {
				tensors[k] = v
			}
			for _, o := range nj.Outputs {
				defined[o] = true
			}
			gj.Nodes = append(gj.Nodes, nj)
		case "Constant":
			nj, err := convertConstant(n, tensors)
			if err != nil {
				return nil, nil, err
			}
			for _, o := range nj.Outputs {
				defined[o] = true
			}
			gj.Nodes = append(gj.Nodes, nj)
		case "ConstantOfShape":
			nj, err := convertConstantOfShape(n, tensors)
			if err != nil {
				return nil, nil, err
			}
			for _, o := range nj.Outputs {
				defined[o] = true
			}
			gj.Nodes = append(gj.Nodes, nj)
		default:
			attrs, err := attrsToJSON(n.Attribute)
			if err != nil {
				return nil, nil, fmt.Errorf("node %q attr %q: %w", n.Name, "", err)
			}
			for _, in := range n.Input {
				if in == "" {
					continue // optional input not provided
				}
				if !defined[in] {
					return nil, nil, fmt.Errorf("node %q (%s) input %q is not defined", n.Name, n.OpType, in)
				}
			}
			for _, o := range n.Output {
				defined[o] = true
			}
			gj.Nodes = append(gj.Nodes, nodeJSON{Op: n.OpType, Name: n.Name, Inputs: n.Input, Outputs: n.Output, Attrs: attrs})
		}
	}
	return gj, tensors, nil
}

// convertMatMulNBits dequantizes one MatMulNBits node into an NT GEMM weight.
func convertMatMulNBits(n onnx.Node, initByName map[string]*onnx.Tensor) (nodeJSON, map[string]safetensors.WriteTensor, error) {
	if len(n.Input) != 3 {
		return nodeJSON{}, nil, fmt.Errorf("MatMulNBits %q has %d inputs, want 3 (A, B, scales)", n.Name, len(n.Input))
	}
	aName, bName, sName := n.Input[0], n.Input[1], n.Input[2]
	b := initByName[bName]
	s := initByName[sName]
	if b == nil || s == nil {
		return nodeJSON{}, nil, fmt.Errorf("MatMulNBits %q: missing weight/scales initializer", n.Name)
	}
	attrs := map[string]int64{}
	for _, a := range n.Attribute {
		if a.Type == 2 { // INT
			attrs[a.Name] = a.I
		}
	}
	k, okK := attrs["K"]
	nb, okN := attrs["N"]
	bits, okBits := attrs["bits"]
	blk, okBlk := attrs["block_size"]
	if !okK || !okN || !okBits || !okBlk {
		return nodeJSON{}, nil, fmt.Errorf("MatMulNBits %q missing K/N/bits/block_size attrs", n.Name)
	}
	if bits != 8 {
		return nodeJSON{}, nil, fmt.Errorf("MatMulNBits %q: bits=%d, only 8 supported", n.Name, bits)
	}
	w, err := dequantNBits(b, s, int(k), int(nb), int(blk))
	if err != nil {
		return nodeJSON{}, nil, fmt.Errorf("MatMulNBits %q: %w", n.Name, err)
	}
	wName := bName + "#dequant"
	tensors := map[string]safetensors.WriteTensor{
		wName: {DType: "F32", Shape: []int{int(nb), int(k)}, Data: float32Bytes(w)},
	}
	nj := nodeJSON{
		Op:      "MatMulNT",
		Name:    n.Name,
		Inputs:  []string{aName, wName},
		Outputs: n.Output,
		Attrs:   map[string]any{"K": k, "N": nb},
	}
	return nj, tensors, nil
}

// dequantNBits expands a block-quantized weight matrix. B is uint8
// [N, K/blk, blk] holding int8 codes stored with a +128 offset (the true code
// is B-128; verified bit-exact against onnxruntime). scales is float32
// [N, K/blk]. The result is float32 [N, K] row-major (NT-GEMM layout).
func dequantNBits(b, s *onnx.Tensor, k, n, blk int) ([]float32, error) {
	if k%blk != 0 {
		return nil, fmt.Errorf("K=%d not divisible by block_size=%d", k, blk)
	}
	kBlk := k / blk
	bRaw := b.Raw
	if bRaw == nil {
		return nil, fmt.Errorf("weight tensor %q has no raw_data", b.Name)
	}
	if len(bRaw) != n*kBlk*blk {
		return nil, fmt.Errorf("weight raw length %d, want %d", len(bRaw), n*kBlk*blk)
	}
	sRaw := s.Raw
	if sRaw == nil && len(s.Floats) > 0 {
		sRaw = float32Bytes(s.Floats)
	}
	if len(sRaw) != n*kBlk*4 {
		return nil, fmt.Errorf("scales raw length %d, want %d", len(sRaw), n*kBlk*4)
	}
	w := make([]float32, n*k)
	for nn := 0; nn < n; nn++ {
		for kb := 0; kb < kBlk; kb++ {
			sv := math.Float32frombits(binary.LittleEndian.Uint32(sRaw[(nn*kBlk+kb)*4:]))
			base := (nn*kBlk + kb) * blk
			row := nn*k + kb*blk
			for i := 0; i < blk; i++ {
				w[row+i] = (float32(bRaw[base+i]) - 128) * sv
			}
		}
	}
	return w, nil
}

// convertConstantOfShape materializes a ConstantOfShape node's `value` tensor
// attribute (a 1-element tensor giving the fill value and its dtype). The node
// keeps its shape input; the executor reads the fill scalar from the named
// tensor.
func convertConstantOfShape(n onnx.Node, tensors map[string]safetensors.WriteTensor) (nodeJSON, error) {
	var val *onnx.Tensor
	for _, a := range n.Attribute {
		if a.Name == "value" && a.T != nil {
			val = a.T
		}
	}
	if val == nil {
		// No value attribute: ONNX defaults to a 0 fill of the shape dtype.
		// Materialize an int64 zero so the executor has an explicit scalar.
		val = &onnx.Tensor{DataType: onnx.Int64, Dims: []int64{1}, Raw: make([]byte, 8)}
	}
	tName := n.Name + "#value"
	wt, err := tensorToWrite(val)
	if err != nil {
		return nodeJSON{}, fmt.Errorf("ConstantOfShape %q: %w", n.Name, err)
	}
	tensors[tName] = wt
	return nodeJSON{
		Op:      "ConstantOfShape",
		Name:    n.Name,
		Inputs:  n.Input,
		Outputs: n.Output,
		Attrs:   map[string]any{"value": tName},
	}, nil
}

// convertConstant materializes a Constant node's tensor attribute.
func convertConstant(n onnx.Node, tensors map[string]safetensors.WriteTensor) (nodeJSON, error) {
	var val *onnx.Tensor
	for _, a := range n.Attribute {
		if a.Name == "value" && a.T != nil {
			val = a.T
		}
	}
	if val == nil {
		return nodeJSON{}, fmt.Errorf("Constant %q has no value attribute", n.Name)
	}
	tName := n.Name + "#const"
	wt, err := tensorToWrite(val)
	if err != nil {
		return nodeJSON{}, fmt.Errorf("Constant %q: %w", n.Name, err)
	}
	tensors[tName] = wt
	return nodeJSON{
		Op:      "Constant",
		Name:    n.Name,
		Inputs:  nil,
		Outputs: n.Output,
		Attrs:   map[string]any{"tensor": tName},
	}, nil
}

func attrsToJSON(attrs []onnx.Attribute) (map[string]any, error) {
	if len(attrs) == 0 {
		return nil, nil
	}
	out := map[string]any{}
	for _, a := range attrs {
		switch a.Type {
		case 1: // FLOAT
			out[a.Name] = float64(a.F)
		case 2: // INT
			out[a.Name] = a.I
		case 3: // STRING
			out[a.Name] = string(a.S)
		case 6: // FLOATS
			fs := make([]float64, len(a.Floats))
			for i, f := range a.Floats {
				fs[i] = float64(f)
			}
			out[a.Name] = fs
		case 7: // INTS
			out[a.Name] = a.Ints
		case 8: // STRINGS
			ss := make([]string, len(a.Strings))
			for i, s := range a.Strings {
				ss[i] = string(s)
			}
			out[a.Name] = ss
		case 0, 4, 5, 9, 10: // UNDEFINED / TENSOR / GRAPH / TENSORS / GRAPHS: handled elsewhere or unused
		default:
			return nil, fmt.Errorf("unsupported attribute type %d for %q", a.Type, a.Name)
		}
	}
	return out, nil
}

// tensorToWrite converts an ONNX tensor into safetensors write form.
func tensorToWrite(t *onnx.Tensor) (safetensors.WriteTensor, error) {
	shape := dimsInt(t.Dims)
	switch t.DataType {
	case onnx.Float32:
		raw := t.Raw
		if raw == nil {
			raw = float32Bytes(t.Floats)
		}
		if len(raw) != numel(shape)*4 {
			return safetensors.WriteTensor{}, fmt.Errorf("F32 raw length %d, want %d", len(raw), numel(shape)*4)
		}
		return safetensors.WriteTensor{DType: "F32", Shape: shape, Data: raw}, nil
	case onnx.Int64:
		raw := t.Raw
		if raw == nil {
			raw = make([]byte, len(t.Int64s)*8)
			for i, v := range t.Int64s {
				binary.LittleEndian.PutUint64(raw[i*8:], uint64(v))
			}
		}
		if len(raw) != numel(shape)*8 {
			return safetensors.WriteTensor{}, fmt.Errorf("I64 raw length %d, want %d", len(raw), numel(shape)*8)
		}
		return safetensors.WriteTensor{DType: "I64", Shape: shape, Data: raw}, nil
	case onnx.Int32:
		raw := t.Raw
		if raw == nil {
			raw = make([]byte, len(t.Int32s)*4)
			for i, v := range t.Int32s {
				binary.LittleEndian.PutUint32(raw[i*4:], uint32(v))
			}
		}
		if len(raw) != numel(shape)*4 {
			return safetensors.WriteTensor{}, fmt.Errorf("I32 raw length %d, want %d", len(raw), numel(shape)*4)
		}
		return safetensors.WriteTensor{DType: "I32", Shape: shape, Data: raw}, nil
	case onnx.Float16:
		raw := t.Raw
		if len(raw) != numel(shape)*2 {
			return safetensors.WriteTensor{}, fmt.Errorf("F16 raw length %d, want %d", len(raw), numel(shape)*2)
		}
		return safetensors.WriteTensor{DType: "F16", Shape: shape, Data: raw}, nil
	case onnx.UByte:
		if len(t.Raw) != numel(shape) {
			return safetensors.WriteTensor{}, fmt.Errorf("U8 raw length %d, want %d", len(t.Raw), numel(shape))
		}
		return safetensors.WriteTensor{DType: "U8", Shape: shape, Data: t.Raw}, nil
	default:
		return safetensors.WriteTensor{}, fmt.Errorf("unsupported dtype %d for %q", t.DataType, t.Name)
	}
}

// bankGrid checks a mel/voice bank sidecar's 8-byte header (mels, bins as LE
// u32) against the expected shape and returns the float count that follows it.
// The banks are stored Kaldi-style with a shape header, not as bare floats.
func bankGrid(name string, raw []byte, wantMels, wantBins int) (int, error) {
	if len(raw) < 8 {
		return 0, fmt.Errorf("%s is truncated", name)
	}
	mels := int(binary.LittleEndian.Uint32(raw))
	bins := int(binary.LittleEndian.Uint32(raw[4:]))
	if mels != wantMels || bins != wantBins {
		return 0, fmt.Errorf("%s header says %d x %d, want %d x %d", name, mels, bins, wantMels, wantBins)
	}
	if want := 8 + 4*mels*bins; len(raw) != want {
		return 0, fmt.Errorf("%s has %d bytes, want %d", name, len(raw), want)
	}
	return mels * bins, nil
}

// convertFrontend converts the mel/voice banks and embed MLP sidecars.
func convertFrontend(dir string, out map[string]safetensors.WriteTensor, stdout io.Writer) error {
	// who_mel_banks.f32: 8-byte header (mels, bins as LE u32), then [mels, bins]
	// float32 row-major.
	melRaw, err := os.ReadFile(filepath.Join(dir, "who_mel_banks.f32"))
	if err != nil {
		return err
	}
	melGrid, err := bankGrid("who_mel_banks.f32", melRaw, 23, 257)
	if err != nil {
		return err
	}
	mel := make([]float32, melGrid)
	for i := 0; i < melGrid; i++ {
		mel[i] = math.Float32frombits(binary.LittleEndian.Uint32(melRaw[8+i*4:]))
	}
	out["frontend.mel_banks"] = safetensors.WriteTensor{DType: "F32", Shape: []int{23, 257}, Data: float32Bytes(mel)}

	// who_voice_banks.f32: 8-byte header (mels, bins as LE u32), then [mels, bins]
	// float32 row-major.
	vbRaw, err := os.ReadFile(filepath.Join(dir, "who_voice_banks.f32"))
	if err != nil {
		return err
	}
	vbGrid, err := bankGrid("who_voice_banks.f32", vbRaw, 80, 257)
	if err != nil {
		return err
	}
	vb := make([]float32, vbGrid)
	for i := 0; i < vbGrid; i++ {
		vb[i] = math.Float32frombits(binary.LittleEndian.Uint32(vbRaw[8+i*4:]))
	}
	out["frontend.voice_banks"] = safetensors.WriteTensor{DType: "F32", Shape: []int{80, 257}, Data: float32Bytes(vb)}

	// who_embed.f16: header (out, in) as two LE u32, then W [out,in] f16,
	// then bias [out] f16.
	ebRaw, err := os.ReadFile(filepath.Join(dir, "who_embed.f16"))
	if err != nil {
		return err
	}
	if len(ebRaw) < 8 {
		return fmt.Errorf("who_embed.f16 too short")
	}
	eOut := int(binary.LittleEndian.Uint32(ebRaw[0:4]))
	eIn := int(binary.LittleEndian.Uint32(ebRaw[4:8]))
	wLen := eOut * eIn * 2
	if len(ebRaw) != 8+wLen+eOut*2 {
		return fmt.Errorf("who_embed.f16 length %d, want %d (out=%d in=%d)", len(ebRaw), 8+wLen+eOut*2, eOut, eIn)
	}
	out["voice.embed.weight"] = safetensors.WriteTensor{DType: "F16", Shape: []int{eOut, eIn}, Data: ebRaw[8 : 8+wLen]}
	out["voice.embed.bias"] = safetensors.WriteTensor{DType: "F16", Shape: []int{eOut}, Data: ebRaw[8+wLen:]}
	fmt.Fprintf(stdout, "frontend: mel [23,257], voice [80,257], embed [%d,%d]\n", eOut, eIn)
	return nil
}

func float32Bytes(v []float32) []byte {
	b := make([]byte, len(v)*4)
	for i, f := range v {
		binary.LittleEndian.PutUint32(b[i*4:], math.Float32bits(f))
	}
	return b
}

func elemName(t int32) string {
	switch t {
	case onnx.Float32:
		return "float32"
	case onnx.Int64:
		return "int64"
	case onnx.Int32:
		return "int32"
	case onnx.UByte:
		return "uint8"
	case onnx.Float16:
		return "float16"
	default:
		return fmt.Sprintf("dtype%d", t)
	}
}

func dimsInt(d []int64) []int {
	if d == nil {
		return nil
	}
	out := make([]int, len(d))
	for i, v := range d {
		out[i] = int(v)
	}
	return out
}

func numel(shape []int) int {
	n := 1
	for _, d := range shape {
		n *= d
	}
	return n
}
