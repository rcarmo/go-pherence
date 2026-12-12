// Package onnx reads the minimal slice of the ONNX protobuf model format
// needed to inspect and convert exported graphs: the graph node list, the
// initializer tensors, and the declared inputs/outputs. It is a hand-rolled
// wire-format reader (the repository carries no protobuf dependency); unknown
// fields are skipped, and only the fields the converter consumes are decoded.
//
// The layout follows onnx.TensorProto / onnx.GraphProto / onnx.NodeProto as
// documented in the ONNX repository (onnx.proto3). Numeric repeated fields
// accept both packed (length-delimited) and unpacked (repeated scalar)
// encodings, as export tools vary.
//
// Every sub-message is walked by an independent walker over its own slice, so
// nesting never shares cursor state.
package onnx

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
)

// ONNX TensorProto.DataType values (subset).
const (
	Float32 = 1
	UByte   = 2
	Int8    = 3
	UShort  = 4
	Short   = 5
	Int32   = 6
	Int64   = 7
	Float16 = 10
	Double  = 11
	U32     = 12
	U64     = 13
)

// Tensor is one initializer or constant tensor. Exactly one payload form is
// populated: Raw (TensorProto.raw_data) for bulk weights, or the typed slices
// for tensors exported through the packed scalar fields.
type Tensor struct {
	Name     string
	Dims     []int64
	DataType int32
	Raw      []byte
	Floats   []float32
	Int32s   []int32
	Int64s   []int64
	Strings  [][]byte
}

// NumElements returns the element count implied by Dims.
func (t *Tensor) NumElements() int {
	n := 1
	for _, d := range t.Dims {
		n *= int(d)
	}
	return n
}

// Attribute is one NodeProto attribute. Sub-graph attributes are recorded by
// name only; tensor attributes (Constant nodes) carry their payload in T.
type Attribute struct {
	Name    string
	Type    int32 // AttributeProto.AttributeType
	F       float32
	I       int64
	S       []byte
	Floats  []float32
	Ints    []int64
	Strings [][]byte
	T       *Tensor // field 5 (t): tensor attribute payload (e.g. Constant's value)
}

// Node is one graph operation.
type Node struct {
	OpType    string
	Name      string
	Domain    string
	Input     []string
	Output    []string
	Attribute []Attribute
}

// ValueInfo is a declared graph input/output or intermediate value.
type ValueInfo struct {
	Name     string
	ElemType int32
	Shape    []int64 // -1 marks a dimension exported as a parameter
}

// OpsetImport records one opset domain/version pair.
type OpsetImport struct {
	Domain  string
	Version int64
}

// Graph is the decoded onnx.GraphProto.
type Graph struct {
	Name        string
	Node        []Node
	Initializer []Tensor
	Input       []ValueInfo
	Output      []ValueInfo
	ValueInfo   []ValueInfo
}

// Model is the decoded onnx.ModelProto (graph plus opset metadata).
type Model struct {
	IRVersion    int64
	ProducerName string
	Opset        []OpsetImport
	Graph        Graph
}

// ReadFile loads and decodes an ONNX model file.
func ReadFile(path string) (*Model, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	return Read(b)
}

// Read decodes an ONNX model from memory.
func Read(b []byte) (*Model, error) {
	var m Model
	err := walk(b, func(field, wire int, data []byte, val uint64) error {
		switch field {
		case 1: // ir_version
			m.IRVersion = int64(val)
		case 2: // producer_name
			m.ProducerName = string(data)
		case 8: // opset_import
			var oi OpsetImport
			if err := walkOpset(data, &oi); err != nil {
				return err
			}
			m.Opset = append(m.Opset, oi)
		case 7: // graph
			return walkGraph(data, &m.Graph)
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	return &m, nil
}

func walkOpset(b []byte, oi *OpsetImport) error {
	return walk(b, func(field, wire int, data []byte, val uint64) error {
		switch field {
		case 1: // domain
			oi.Domain = string(data)
		case 2: // version
			oi.Version = int64(val)
		}
		return nil
	})
}

func walkGraph(b []byte, g *Graph) error {
	return walk(b, func(field, wire int, data []byte, val uint64) error {
		switch field {
		case 1: // node
			var n Node
			if err := walkNode(data, &n); err != nil {
				return err
			}
			g.Node = append(g.Node, n)
		case 2: // name
			g.Name = string(data)
		case 5: // initializer
			var t Tensor
			if err := walkTensor(data, &t); err != nil {
				return err
			}
			g.Initializer = append(g.Initializer, t)
		case 11: // input
			var v ValueInfo
			if err := walkValueInfo(data, &v); err != nil {
				return err
			}
			g.Input = append(g.Input, v)
		case 12: // output
			var v ValueInfo
			if err := walkValueInfo(data, &v); err != nil {
				return err
			}
			g.Output = append(g.Output, v)
		case 13: // value_info
			var v ValueInfo
			if err := walkValueInfo(data, &v); err != nil {
				return err
			}
			g.ValueInfo = append(g.ValueInfo, v)
		}
		return nil
	})
}

func walkNode(b []byte, n *Node) error {
	return walk(b, func(field, wire int, data []byte, val uint64) error {
		switch field {
		case 1: // input
			n.Input = append(n.Input, string(data))
		case 2: // output
			n.Output = append(n.Output, string(data))
		case 3: // name
			n.Name = string(data)
		case 4: // op_type
			n.OpType = string(data)
		case 5: // attribute
			var a Attribute
			if err := walkAttribute(data, &a); err != nil {
				return err
			}
			n.Attribute = append(n.Attribute, a)
		case 7: // domain
			n.Domain = string(data)
		}
		return nil
	})
}

func walkAttribute(b []byte, a *Attribute) error {
	return walk(b, func(field, wire int, data []byte, val uint64) error {
		switch field {
		case 1: // name
			a.Name = string(data)
		case 2: // f
			a.F = math.Float32frombits(uint32(val))
			a.Type = 1 // FLOAT
		case 3: // i
			a.I = int64(val)
			a.Type = 2 // INT
		case 4: // s
			a.S = data
			a.Type = 3 // STRING
		case 5: // t (tensor attribute, e.g. Constant's value)
			var t Tensor
			if err := walkTensor(data, &t); err != nil {
				return err
			}
			a.T = &t
			a.Type = 4 // TENSOR
		case 7: // floats
			if wire == 2 {
				a.Floats = append(a.Floats, readFloats(data)...)
			} else {
				a.Floats = append(a.Floats, math.Float32frombits(uint32(val)))
			}
			a.Type = 6 // FLOATS
		case 8: // ints
			if wire == 2 {
				a.Ints = append(a.Ints, readInt64s(data)...)
			} else {
				a.Ints = append(a.Ints, int64(val))
			}
			a.Type = 7 // INTS
		case 9: // strings
			a.Strings = append(a.Strings, data)
			a.Type = 8 // STRINGS
		case 20: // type (authoritative discriminator)
			a.Type = int32(val)
		}
		return nil
	})
}

func walkTensor(b []byte, t *Tensor) error {
	return walk(b, func(field, wire int, data []byte, val uint64) error {
		switch field {
		case 1: // dims
			if wire == 2 {
				t.Dims = append(t.Dims, readInt64s(data)...)
			} else {
				t.Dims = append(t.Dims, int64(val))
			}
		case 2: // data_type
			t.DataType = int32(val)
		case 4: // float_data
			if wire == 2 {
				t.Floats = append(t.Floats, readFloats(data)...)
			} else {
				t.Floats = append(t.Floats, math.Float32frombits(uint32(val)))
			}
		case 5: // int32_data
			if wire == 2 {
				t.Int32s = append(t.Int32s, readInt32s(data)...)
			} else {
				t.Int32s = append(t.Int32s, int32(val))
			}
		case 6: // string_data
			t.Strings = append(t.Strings, data)
		case 7: // int64_data
			if wire == 2 {
				t.Int64s = append(t.Int64s, readInt64s(data)...)
			} else {
				t.Int64s = append(t.Int64s, int64(val))
			}
		case 8: // name
			t.Name = string(data)
		case 9: // raw_data
			t.Raw = data
		}
		return nil
	})
}

func walkValueInfo(b []byte, v *ValueInfo) error {
	return walk(b, func(field, wire int, data []byte, val uint64) error {
		switch field {
		case 1: // name
			v.Name = string(data)
		case 2: // type
			return walkTypeProto(data, v)
		}
		return nil
	})
}

func walkTypeProto(b []byte, v *ValueInfo) error {
	return walk(b, func(field, wire int, data []byte, val uint64) error {
		if field != 1 { // tensor_type
			return nil
		}
		return walk(data, func(f2, wire2 int, d2 []byte, v2 uint64) error {
			switch f2 {
			case 1: // elem_type
				v.ElemType = int32(v2)
			case 2: // shape
				return walk(d2, func(f3, wire3 int, d3 []byte, v3 uint64) error {
					if f3 != 1 { // dim
						return nil
					}
					return walk(d3, func(f4, wire4 int, d4 []byte, v4 uint64) error {
						switch f4 {
						case 1: // dim_value
							v.Shape = append(v.Shape, int64(v4))
						case 2: // dim_param
							v.Shape = append(v.Shape, -1)
						}
						return nil
					})
				})
			}
			return nil
		})
	})
}

// fieldFn receives one decoded wire-format field of a message.
type fieldFn func(field, wire int, data []byte, val uint64) error

// walk decodes one protobuf message, invoking fn per field. Sub-messages are
// walked by recursive walk calls over their own slices; no cursor state is
// shared between levels.
func walk(b []byte, fn fieldFn) error {
	pos := 0
	for pos < len(b) {
		tag, npos, err := varint(b, pos)
		if err != nil {
			return err
		}
		pos = npos
		num := int(tag >> 3)
		wire := int(tag & 7)
		var data []byte
		var val uint64
		switch wire {
		case 0: // varint
			val, pos, err = varint(b, pos)
			if err != nil {
				return err
			}
		case 1: // 64-bit
			if pos+8 > len(b) {
				return fmt.Errorf("onnx: truncated fixed64 at %d", pos)
			}
			val = binary.LittleEndian.Uint64(b[pos:])
			pos += 8
		case 2: // length-delimited
			length, npos2, err := varint(b, pos)
			if err != nil {
				return err
			}
			pos = npos2
			if length > uint64(len(b)-pos) {
				return fmt.Errorf("onnx: truncated length-delimited at %d", pos)
			}
			data = b[pos : pos+int(length)]
			pos += int(length)
		case 5: // 32-bit
			if pos+4 > len(b) {
				return fmt.Errorf("onnx: truncated fixed32 at %d", pos)
			}
			val = uint64(binary.LittleEndian.Uint32(b[pos:]))
			pos += 4
		default: // 3, 4: groups, unused by ONNX; 6, 7: invalid
			return fmt.Errorf("onnx: invalid wire type %d at %d", wire, pos)
		}
		if err := fn(num, wire, data, val); err != nil {
			return err
		}
	}
	return nil
}

// varint reads one base-128 varint starting at pos, returning its value and
// the position just past it.
func varint(b []byte, pos int) (uint64, int, error) {
	var v uint64
	var shift uint
	start := pos
	for pos < len(b) {
		c := b[pos]
		pos++
		v |= uint64(c&0x7f) << shift
		if c < 0x80 {
			return v, pos, nil
		}
		shift += 7
		if shift > 63 {
			return 0, start, fmt.Errorf("onnx: varint overflow")
		}
	}
	return 0, start, fmt.Errorf("onnx: truncated varint")
}

// readInt64s decodes a packed repeated int64 payload (varint stream).
func readInt64s(b []byte) []int64 {
	var out []int64
	pos := 0
	for pos < len(b) {
		v, npos, err := varint(b, pos)
		if err != nil {
			break
		}
		pos = npos
		out = append(out, int64(v))
	}
	return out
}

func readInt32s(b []byte) []int32 {
	vs := readInt64s(b)
	out := make([]int32, len(vs))
	for i, v := range vs {
		out[i] = int32(v)
	}
	return out
}

func readFloats(b []byte) []float32 {
	out := make([]float32, 0, len(b)/4)
	for len(b) >= 4 {
		out = append(out, math.Float32frombits(binary.LittleEndian.Uint32(b)))
		b = b[4:]
	}
	return out
}
