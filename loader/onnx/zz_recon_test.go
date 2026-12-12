package onnx

import (
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"testing"
)

// TestReconWho dumps the structure of the desert-ant-labs/who ONNX exports.
// Gated: WHO_ONNX_DIR must point at the onnx-int8 directory.
func TestReconWho(t *testing.T) {
	dir := os.Getenv("WHO_ONNX_DIR")
	if dir == "" {
		t.Skip("WHO_ONNX_DIR not set")
	}
	files, _ := filepath.Glob(filepath.Join(dir, "*.onnx"))
	sort.Strings(files)
	for _, f := range files {
		m, err := ReadFile(f)
		if err != nil {
			t.Fatalf("%s: %v", f, err)
		}
		t.Logf("== %s  ir=%d producer=%q opsets=%v nodes=%d inits=%d",
			filepath.Base(f), m.IRVersion, m.ProducerName, m.Opset, len(m.Graph.Node), len(m.Graph.Initializer))
		for _, v := range m.Graph.Input {
			t.Logf("  in  %s elem=%d shape=%v", v.Name, v.ElemType, v.Shape)
		}
		for _, v := range m.Graph.Output {
			t.Logf("  out %s elem=%d shape=%v", v.Name, v.ElemType, v.Shape)
		}
		ops := map[string]int{}
		for _, n := range m.Graph.Node {
			ops[n.OpType]++
		}
		var keys []string
		for k := range ops {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, k := range keys {
			t.Logf("  op  %-22s %d", k, ops[k])
		}
		dts := map[int32]int{}
		var total int
		for _, ti := range m.Graph.Initializer {
			dts[ti.DataType]++
			total += len(ti.Raw)
		}
		t.Logf("  init dtypes=%v rawbytes=%d", dts, total)
	}
}

// TestReconWhoNodes dumps the full node sequence of one file (WHO_ONNX_FILE).
func TestReconWhoNodes(t *testing.T) {
	dir := os.Getenv("WHO_ONNX_DIR")
	file := os.Getenv("WHO_ONNX_FILE")
	if dir == "" || file == "" {
		t.Skip("WHO_ONNX_DIR/WHO_ONNX_FILE not set")
	}
	m, err := ReadFile(filepath.Join(dir, file))
	if err != nil {
		t.Fatal(err)
	}
	initShape := map[string]string{}
	for _, ti := range m.Graph.Initializer {
		initShape[ti.Name] = shapeString(ti.Dims)
	}
	viShape := map[string]string{}
	for _, v := range append(append([]ValueInfo{}, m.Graph.ValueInfo...), append(m.Graph.Input, m.Graph.Output...)...) {
		viShape[v.Name] = shapeString(v.Shape)
	}
	for i, n := range m.Graph.Node {
		attrs := ""
		for _, a := range n.Attribute {
			attrs += " " + a.Name + attrString(a)
		}
		t.Logf("%3d %-20s %-14s in=%s out=%s%s", i, n.OpType, n.Name,
			joinInputs(n.Input, initShape, viShape), joinInputs(n.Output, initShape, viShape), attrs)
	}
}

func shapeString(d []int64) string {
	s := ""
	for _, x := range d {
		if s != "" {
			s += "x"
		}
		if x < 0 {
			s += "?"
		} else {
			s += itoa(int(x))
		}
	}
	return s
}

func attrString(a Attribute) string {
	switch a.Type {
	case 1: // FLOAT
		return "=" + strconv.FormatFloat(float64(a.F), 'g', -1, 32)
	case 2: // INT
		return "=" + itoa(int(a.I))
	case 3: // STRING
		return "=" + string(a.S)
	case 4: // TENSOR
		if a.T != nil {
			return "=tensor" + shapeString(a.T.Dims)
		}
		return "=tensor?"
	case 6: // FLOATS
		return "=floats[" + itoa(len(a.Floats)) + "]"
	case 7: // INTS
		return "=ints[" + itoa(len(a.Ints)) + "]"
	case 8: // STRINGS
		return "=strings[" + itoa(len(a.Strings)) + "]"
	}
	return "=type" + itoa(int(a.Type))
}

func joinInputs(names []string, init, vi map[string]string) string {
	s := ""
	for i, n := range names {
		if i > 0 {
			s += ","
		}
		s += n
		if sh, ok := init[n]; ok {
			s += ":" + sh
		} else if sh, ok := vi[n]; ok && sh != "" {
			s += ":" + sh
		}
	}
	return s
}

func itoa(v int) string { return strconv.Itoa(v) }
