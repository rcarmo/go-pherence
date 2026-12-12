package who

import (
	"math"
	"math/rand"
	"os"
	"testing"
)

// TestSmokeGraphs runs each converted graph on synthetic float input and checks
// output shapes and finiteness. Gated on WHO_NATIVE_DIR pointing at a directory
// produced by cmd/audio/who-convert.
func TestSmokeGraphs(t *testing.T) {
	dir := os.Getenv("WHO_NATIVE_DIR")
	if dir == "" {
		t.Skip("set WHO_NATIVE_DIR to run")
	}
	m, err := Load(dir)
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	rng := rand.New(rand.NewSource(42))
	synth := func(shape ...int) *value {
		n := prodDims(shape)
		data := make([]float32, n)
		for i := range data {
			data[i] = float32(rng.NormFloat64()) * 0.1
		}
		return f32Value(shape, data)
	}

	t.Run("encoder_6000", func(t *testing.T) {
		g, ok := m.Graph("encoder_6000")
		if !ok {
			t.Skip("no encoder_6000")
		}
		out, err := g.Run(map[string]*value{"mel": synth(1, 6000, 23)})
		if err != nil {
			t.Fatalf("run: %v", err)
		}
		checkShape(t, out, "memory", []int{1, 600, 256})
		checkShape(t, out, "frames", []int{1, 6000, 256})
		checkFinite(t, out["memory"])
		checkFinite(t, out["frames"])
	})

	t.Run("voice_3256", func(t *testing.T) {
		g, ok := m.Graph("voice_3256")
		if !ok {
			t.Skip("no voice_3256")
		}
		out, err := g.Run(map[string]*value{"mel": synth(1, 3256, 80)})
		if err != nil {
			t.Fatalf("run: %v", err)
		}
		checkShape(t, out, "columns", []int{1, 407, 2560})
		checkFinite(t, out["columns"])
	})

	t.Run("queries_6000", func(t *testing.T) {
		g, ok := m.Graph("queries_6000")
		if !ok {
			t.Skip("no queries_6000")
		}
		// queries needs memory [1,600,256] and frames_0 [1,6000,256].
		out, err := g.Run(map[string]*value{
			"memory":   synth(1, 600, 256),
			"frames_0": synth(1, 6000, 256),
		})
		if err != nil {
			t.Fatalf("run: %v", err)
		}
		checkShape(t, out, "presence", []int{1, 50})
		checkShape(t, out, "queries", []int{1, 50, 256})
		checkShape(t, out, "masks_0", []int{1, 50, 6000})
	})
}

func checkShape(t *testing.T, out map[string]*value, name string, want []int) {
	t.Helper()
	v, ok := out[name]
	if !ok {
		t.Fatalf("output %q missing (have %v)", name, keys(out))
	}
	if !equalDims(v.shape, want) {
		t.Fatalf("output %q shape %v != want %v", name, v.shape, want)
	}
}

func checkFinite(t *testing.T, v *value) {
	t.Helper()
	if v == nil {
		t.Fatal("nil value")
	}
	f, err := v.toF32()
	if err != nil {
		t.Fatal(err)
	}
	nan := 0
	inf := 0
	for _, x := range f {
		if math.IsNaN(float64(x)) {
			nan++
		} else if math.IsInf(float64(x), 0) {
			inf++
		}
	}
	if nan > 0 || inf > 0 {
		t.Fatalf("value has %d NaN, %d Inf", nan, inf)
	}
}

func keys(m map[string]*value) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	return out
}
