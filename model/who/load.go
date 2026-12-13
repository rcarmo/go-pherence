package who

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"

	"github.com/rcarmo/go-pherence/loader/safetensors"
)

// decodeTensor reads one safetensors tensor into the graph value type that
// matches its dtype. F32/F16 become float32, integer dtypes become int64, and
// BOOL becomes bool. F16→F32 is exact (F16 is a subset of F32).
func decodeTensor(sf *safetensors.File, name string) (*value, error) {
	raw, dtype, shape, err := sf.GetRaw(name)
	if err != nil {
		return nil, err
	}
	switch dtype {
	case "F32":
		if len(raw)%4 != 0 {
			return nil, fmt.Errorf("F32 byte length %d not divisible by 4", len(raw))
		}
		n := len(raw) / 4
		out := make([]float32, n)
		for i := 0; i < n; i++ {
			out[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:]))
		}
		return f32Value(shape, out), nil
	case "F16":
		if len(raw)%2 != 0 {
			return nil, fmt.Errorf("F16 byte length %d not divisible by 2", len(raw))
		}
		n := len(raw) / 2
		out := make([]float32, n)
		for i := 0; i < n; i++ {
			out[i] = float16ToFloat32(binary.LittleEndian.Uint16(raw[i*2:]))
		}
		return f32Value(shape, out), nil
	case "I64":
		if len(raw)%8 != 0 {
			return nil, fmt.Errorf("I64 byte length %d not divisible by 8", len(raw))
		}
		n := len(raw) / 8
		out := make([]int64, n)
		for i := 0; i < n; i++ {
			out[i] = int64(binary.LittleEndian.Uint64(raw[i*8:]))
		}
		return i64Value(shape, out), nil
	case "I32":
		if len(raw)%4 != 0 {
			return nil, fmt.Errorf("I32 byte length %d not divisible by 4", len(raw))
		}
		n := len(raw) / 4
		out := make([]int64, n)
		for i := 0; i < n; i++ {
			out[i] = int64(int32(binary.LittleEndian.Uint32(raw[i*4:])))
		}
		return i64Value(shape, out), nil
	case "U8", "BOOL":
		out := make([]int64, len(raw))
		for i, b := range raw {
			out[i] = int64(b)
		}
		return i64Value(shape, out), nil
	default:
		return nil, fmt.Errorf("unsupported dtype %q", dtype)
	}
}

// float16ToFloat32 converts an IEEE half-precision bit pattern to float32.
func float16ToFloat32(h uint16) float32 {
	sign := uint32(h&0x8000) << 16
	exp := uint32(h>>10) & 0x1F
	man := uint32(h & 0x3FF)
	switch exp {
	case 0:
		if man == 0 {
			return math.Float32frombits(sign)
		}
		// Subnormal: renormalize.
		e := uint32(127 - 15 + 1)
		for man&0x400 == 0 {
			man <<= 1
			e--
		}
		man &= 0x3FF
		return math.Float32frombits(sign | e<<23 | man<<13)
	case 0x1F:
		return math.Float32frombits(sign | 0xFF<<23 | man<<13)
	default:
		return math.Float32frombits(sign | (exp+127-15)<<23 | man<<13)
	}
}

// graphSpec is one executable graph from graphs.json (format 1).
type graphSpec struct {
	name    string            // graph key within graphs.json; set at load time
	Weights string            `json:"weights"`
	Inputs  []ioSpec          `json:"inputs"`
	Outputs []ioSpec          `json:"outputs"`
	Nodes   []nodeSpec        `json:"nodes"`
	tensors map[string]*value // initialized weights/constants
}

type ioSpec struct {
	Name  string `json:"name"`
	Elem  string `json:"elem"`
	Shape []int  `json:"shape"`
}

type nodeSpec struct {
	Op      string                 `json:"op"`
	Name    string                 `json:"name"`
	Inputs  []string               `json:"inputs"`
	Outputs []string               `json:"outputs"`
	Attrs   map[string]interface{} `json:"attrs"`
}

// model is a loaded native Who model directory.
type model struct {
	dir    string
	graphs map[string]*graphSpec
	// frontend weights
	melBank   []float32 // [23,257]
	voiceBank []float32 // [80,257]
	embedW    []float32 // [256,5120]
	embedB    []float32 // [256]
}

// Load reads the native model directory produced by who-convert.
func Load(dir string) (*model, error) {
	graphBytes, err := os.ReadFile(filepath.Join(dir, "graphs.json"))
	if err != nil {
		return nil, fmt.Errorf("who: read graphs.json: %w", err)
	}
	var doc struct {
		Format int                   `json:"format"`
		Graphs map[string]*graphSpec `json:"graphs"`
	}
	if err := json.Unmarshal(graphBytes, &doc); err != nil {
		return nil, fmt.Errorf("who: parse graphs.json: %w", err)
	}
	if doc.Format != 1 {
		return nil, fmt.Errorf("who: unsupported graphs.json format %d", doc.Format)
	}
	graphs := doc.Graphs
	m := &model{dir: dir, graphs: graphs}
	// Load each graph's weights and materialize initializers as constant values.
	for name, g := range graphs {
		g.name = name
		sf, err := safetensors.Open(filepath.Join(dir, g.Weights))
		if err != nil {
			return nil, fmt.Errorf("who: open %s weights: %w", name, err)
		}
		defer sf.Close()
		g.tensors = make(map[string]*value)
		for _, tname := range sf.Names() {
			v, err := decodeTensor(sf, tname)
			if err != nil {
				return nil, fmt.Errorf("who: tensor %s in %s: %w", tname, name, err)
			}
			g.tensors[tname] = v
		}
	}
	// Frontend.
	fe, err := safetensors.Open(filepath.Join(dir, "weights_frontend.safetensors"))
	if err != nil {
		return nil, fmt.Errorf("who: open frontend weights: %w", err)
	}
	defer fe.Close()
	melBank, _, err := fe.GetFloat32("frontend.mel_banks")
	if err != nil {
		return nil, fmt.Errorf("who: mel bank: %w", err)
	}
	voiceBank, _, err := fe.GetFloat32("frontend.voice_banks")
	if err != nil {
		return nil, fmt.Errorf("who: voice bank: %w", err)
	}
	embedW, _, err := fe.GetFloat32("voice.embed.weight")
	if err != nil {
		return nil, fmt.Errorf("who: embed w: %w", err)
	}
	embedB, _, err := fe.GetFloat32("voice.embed.bias")
	if err != nil {
		return nil, fmt.Errorf("who: embed b: %w", err)
	}
	m.melBank = melBank
	m.voiceBank = voiceBank
	m.embedW = embedW
	m.embedB = embedB
	return m, nil
}

// Graph returns the named graph spec.
func (m *model) Graph(name string) (*graphSpec, bool) {
	g, ok := m.graphs[name]
	return g, ok
}
