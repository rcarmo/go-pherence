// Package spirvabi extracts a stable ABI description from checked-in SPIR-V
// modules without loading a Vulkan driver or invoking an external tool. It is
// used by repository checks that guard the interface a custom compute backend
// would have to reproduce.
package spirvabi

import (
	"encoding/binary"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

const (
	// Schema is the current golden-fixture schema version.
	Schema = 1
	// Generator identifies the command that refreshes the golden fixture.
	Generator = "go test ./backends/vulkan -run '^TestVulkanShaderABISummary$'"
	// Target is the Vulkan environment the checked-in modules are checked for.
	Target = "vulkan1.3"
)

const (
	spvMagic                = 0x07230203
	spvOpName               = 5
	spvOpMemberName         = 6
	spvOpExtInstImport      = 11
	spvOpExtInst            = 12
	spvOpExecutionMode      = 16
	spvOpCapability         = 17
	spvOpTypeInt            = 21
	spvOpTypeFloat          = 22
	spvOpTypeVector         = 23
	spvOpTypeArray          = 28
	spvOpTypeRuntimeArray   = 29
	spvOpTypeStruct         = 30
	spvOpTypePointer        = 32
	spvOpConstant           = 43
	spvOpVariable           = 59
	spvOpDecorate           = 71
	spvOpMemberDecorate     = 72
	spvOpControlBarrier     = 224
	spvExecutionLocalSize   = 17
	spvStorageUniform       = 2
	spvStorageWorkgroup     = 4
	spvStoragePushConstant  = 9
	spvStorageStorageBuffer = 12
	spvDecNonWritable       = 24
	spvDecNonReadable       = 25
	spvDecBinding           = 33
	spvDecDescriptorSet     = 34
	spvDecOffset            = 35
	spvCapabilityShader     = 1
	maxPushBytes            = 40
	maxWorkgroupBytes       = 27200
	maxBindings             = 8
)

// Binding describes one descriptor binding used by a shader.
type Binding struct {
	Set     uint32 `json:"set"`
	Binding uint32 `json:"binding"`
	Storage string `json:"storage"`
	Access  string `json:"access"`
	Name    string `json:"name"`
}

// Shader is the stable ABI summary of one SPIR-V module.
type Shader struct {
	Name           string         `json:"name"`
	Local          [3]uint32      `json:"local"`
	Capabilities   []uint32       `json:"capabilities"`
	PushBytes      int            `json:"pushBytes"`
	Bindings       []Binding      `json:"bindings"`
	WorkgroupBytes int            `json:"workgroupBytes"`
	Barriers       int            `json:"barriers"`
	ExtInsts       map[string]int `json:"extInsts"`
	OpCount        int            `json:"opCount"`
}

// Summary is the golden-fixture shape for a directory of shaders.
type Summary struct {
	Schema    int      `json:"schema"`
	Generator string   `json:"generator"`
	Target    string   `json:"target"`
	Shaders   []Shader `json:"shaders"`
}

type spirvType struct {
	kind    string
	width   uint32
	count   uint32
	elem    uint32
	length  uint32
	members []uint32
}

type spirvVar struct {
	resultType uint32
	id         uint32
	storage    uint32
}

// Module holds the parsed declarations needed for ABI extraction.
type Module struct {
	types       map[uint32]spirvType
	pointers    map[uint32]struct{ storage, pointee uint32 }
	constants   map[uint32]uint32
	names       map[uint32]string
	memberNames map[[2]uint32]string
	decorations map[uint32]map[uint32][]uint32
	memberDecs  map[[2]uint32]map[uint32][]uint32
	capability  []uint32
	local       [3]uint32
	barriers    int
	extInsts    map[string]int
	opCount     int
	variables   []spirvVar
}

var glsl450Names = map[uint32]string{
	4:  "FAbs",
	27: "Exp",
	28: "Log",
	31: "Sqrt",
	32: "InverseSqrt",
	50: "Fma",
}

var allowedGLSL450 = map[string]bool{
	"FAbs": true, "Exp": true, "Log": true, "Sqrt": true, "InverseSqrt": true, "Fma": true,
}

func spvString(words []uint32, at int) (string, int) {
	var out []byte
	buf := make([]byte, 4)
	for ; at < len(words); at++ {
		binary.LittleEndian.PutUint32(buf, words[at])
		for _, c := range buf {
			if c == 0 {
				return string(out), at + 1
			}
			out = append(out, c)
		}
	}
	return "", at
}

func firstWord(values []uint32) uint32 {
	if len(values) == 0 {
		return 0
	}
	return values[0]
}

// Parse reads the SPIR-V binary framing and declarations needed for ABI
// extraction. It does not validate the module for execution.
func Parse(b []byte) (*Module, error) {
	if len(b) < 20 || len(b)%4 != 0 {
		return nil, fmt.Errorf("SPIR-V byte bound")
	}
	words := make([]uint32, len(b)/4)
	for i := range words {
		words[i] = binary.LittleEndian.Uint32(b[i*4:])
	}
	if words[0] != spvMagic {
		return nil, fmt.Errorf("SPIR-V magic")
	}
	m := &Module{
		types: map[uint32]spirvType{}, pointers: map[uint32]struct{ storage, pointee uint32 }{},
		constants: map[uint32]uint32{}, names: map[uint32]string{},
		memberNames: map[[2]uint32]string{}, decorations: map[uint32]map[uint32][]uint32{},
		memberDecs: map[[2]uint32]map[uint32][]uint32{}, extInsts: map[string]int{},
	}
	glsl450Set := uint32(0)
	for i := 5; i < len(words); {
		count := words[i] >> 16
		op := words[i] & 0xffff
		if count == 0 || int(i)+int(count) > len(words) {
			return nil, fmt.Errorf("SPIR-V instruction framing at word %d", i)
		}
		o := words[i+1 : i+int(count)]
		m.opCount++
		switch op {
		case spvOpCapability:
			if len(o) < 1 {
				return nil, fmt.Errorf("OpCapability")
			}
			m.capability = append(m.capability, o[0])
		case spvOpExtInstImport:
			if len(o) < 2 {
				return nil, fmt.Errorf("OpExtInstImport")
			}
			name, _ := spvString(o, 1)
			if name == "GLSL.std.450" {
				glsl450Set = o[0]
			}
		case spvOpExtInst:
			if len(o) < 4 || o[2] != glsl450Set {
				break
			}
			if name, ok := glsl450Names[o[3]]; ok {
				m.extInsts[name]++
			} else {
				m.extInsts[fmt.Sprintf("unknown_%d", o[3])]++
			}
		case spvOpName:
			if len(o) >= 2 {
				name, _ := spvString(o, 1)
				m.names[o[0]] = name
			}
		case spvOpMemberName:
			if len(o) >= 3 {
				name, _ := spvString(o, 2)
				m.memberNames[[2]uint32{o[0], o[1]}] = name
			}
		case spvOpDecorate:
			if len(o) >= 2 {
				if m.decorations[o[0]] == nil {
					m.decorations[o[0]] = map[uint32][]uint32{}
				}
				m.decorations[o[0]][o[1]] = o[2:]
			}
		case spvOpMemberDecorate:
			if len(o) >= 3 {
				key := [2]uint32{o[0], o[1]}
				if m.memberDecs[key] == nil {
					m.memberDecs[key] = map[uint32][]uint32{}
				}
				m.memberDecs[key][o[2]] = o[3:]
			}
		case spvOpExecutionMode:
			if len(o) >= 5 && o[1] == spvExecutionLocalSize {
				m.local = [3]uint32{o[2], o[3], o[4]}
			}
		case spvOpTypeInt:
			if len(o) >= 2 {
				m.types[o[0]] = spirvType{kind: "int", width: o[1]}
			}
		case spvOpTypeFloat:
			if len(o) >= 2 {
				m.types[o[0]] = spirvType{kind: "float", width: o[1]}
			}
		case spvOpTypeVector:
			if len(o) >= 3 {
				m.types[o[0]] = spirvType{kind: "vector", elem: o[1], count: o[2]}
			}
		case spvOpTypeArray:
			if len(o) >= 3 {
				m.types[o[0]] = spirvType{kind: "array", elem: o[1], length: o[2]}
			}
		case spvOpTypeRuntimeArray:
			if len(o) >= 2 {
				m.types[o[0]] = spirvType{kind: "runtimearray", elem: o[1]}
			}
		case spvOpTypeStruct:
			if len(o) >= 1 {
				m.types[o[0]] = spirvType{kind: "struct", members: append([]uint32(nil), o[1:]...)}
			}
		case spvOpTypePointer:
			if len(o) >= 3 {
				m.pointers[o[0]] = struct{ storage, pointee uint32 }{o[1], o[2]}
			}
		case spvOpConstant:
			if len(o) >= 3 {
				m.constants[o[1]] = o[2]
			}
		case spvOpVariable:
			if len(o) >= 3 {
				m.variables = append(m.variables, spirvVar{resultType: o[0], id: o[1], storage: o[2]})
			}
		case spvOpControlBarrier:
			m.barriers++
		}
		i += int(count)
	}
	return m, nil
}

func (m *Module) typeSize(id uint32, seen map[uint32]bool) int {
	if seen[id] {
		return 0
	}
	seen[id] = true
	defer delete(seen, id)
	t, ok := m.types[id]
	if !ok {
		return 0
	}
	switch t.kind {
	case "int", "float":
		return int(t.width / 8)
	case "vector":
		return m.typeSize(t.elem, seen) * int(t.count)
	case "array":
		return m.typeSize(t.elem, seen) * int(m.constants[t.length])
	case "runtimearray":
		return 0
	case "struct":
		max := 0
		for i, member := range t.members {
			offset := int(firstWord(m.memberDecs[[2]uint32{id, uint32(i)}][spvDecOffset]))
			if end := offset + m.typeSize(member, seen); end > max {
				max = end
			}
		}
		return max
	}
	return 0
}

func (m *Module) structLabel(id uint32) string {
	label := m.names[id]
	t := m.types[id]
	var members []string
	for i := range t.members {
		if name := m.memberNames[[2]uint32{id, uint32(i)}]; name != "" {
			members = append(members, name)
		}
	}
	if len(members) != 0 {
		return label + ":" + strings.Join(members, ",")
	}
	return label
}

func storageLabel(sc uint32) string {
	switch sc {
	case spvStorageUniform:
		return "Uniform"
	case spvStorageStorageBuffer:
		return "StorageBuffer"
	case spvStoragePushConstant:
		return "PushConstant"
	case spvStorageWorkgroup:
		return "Workgroup"
	}
	return fmt.Sprintf("storage_%d", sc)
}

// SummarizeFile extracts the ABI summary from one .spv file.
func SummarizeFile(path string) (Shader, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return Shader{}, err
	}
	m, err := Parse(b)
	if err != nil {
		return Shader{}, fmt.Errorf("%s: %w", filepath.Base(path), err)
	}
	s := Shader{
		Name:         filepath.Base(path),
		Local:        m.local,
		Capabilities: append([]uint32(nil), m.capability...),
		ExtInsts:     m.extInsts,
		OpCount:      m.opCount,
		Barriers:     m.barriers,
	}
	sort.Slice(s.Capabilities, func(i, j int) bool { return s.Capabilities[i] < s.Capabilities[j] })
	seen := map[uint32]bool{}
	for _, v := range m.variables {
		ptr, ok := m.pointers[v.resultType]
		if !ok {
			return Shader{}, fmt.Errorf("%s: variable without pointer type", s.Name)
		}
		switch v.storage {
		case spvStoragePushConstant:
			if size := m.typeSize(ptr.pointee, seen); size > s.PushBytes {
				s.PushBytes = size
			}
		case spvStorageUniform, spvStorageStorageBuffer:
			decs := m.decorations[v.id]
			access := "rw"
			if _, ok := decs[spvDecNonWritable]; ok {
				access = "ro"
			} else if _, ok := decs[spvDecNonReadable]; ok {
				access = "wo"
			}
			s.Bindings = append(s.Bindings, Binding{
				Set:     firstWord(decs[spvDecDescriptorSet]),
				Binding: firstWord(decs[spvDecBinding]),
				Storage: storageLabel(v.storage),
				Access:  access,
				Name:    m.structLabel(ptr.pointee),
			})
		case spvStorageWorkgroup:
			s.WorkgroupBytes += m.typeSize(ptr.pointee, seen)
		}
	}
	sort.Slice(s.Bindings, func(i, j int) bool {
		if s.Bindings[i].Set != s.Bindings[j].Set {
			return s.Bindings[i].Set < s.Bindings[j].Set
		}
		return s.Bindings[i].Binding < s.Bindings[j].Binding
	})
	return s, nil
}

// BuildSummary summarizes every .spv file in dir in a stable order.
func BuildSummary(dir string) (Summary, error) {
	files, err := filepath.Glob(filepath.Join(dir, "*.spv"))
	if err != nil || len(files) == 0 {
		return Summary{}, fmt.Errorf("no checked-in shaders in %s: %v", dir, err)
	}
	sort.Strings(files)
	s := Summary{Schema: Schema, Generator: Generator, Target: Target, Shaders: make([]Shader, 0, len(files))}
	for _, file := range files {
		shader, err := SummarizeFile(file)
		if err != nil {
			return Summary{}, err
		}
		s.Shaders = append(s.Shaders, shader)
	}
	return s, nil
}

// CheckShape enforces the current interface invariants. It is deliberately
// narrow: the golden fixture, not this function, is the full drift gate.
func CheckShape(s Shader) error {
	if s.Local != [3]uint32{256, 1, 1} && s.Local != [3]uint32{16, 16, 1} {
		return fmt.Errorf("unexpected local size %v", s.Local)
	}
	if s.PushBytes > maxPushBytes {
		return fmt.Errorf("push constants exceed %d bytes: %d", maxPushBytes, s.PushBytes)
	}
	if len(s.Bindings) < 1 || len(s.Bindings) > maxBindings {
		return fmt.Errorf("unexpected binding count %d", len(s.Bindings))
	}
	for _, b := range s.Bindings {
		if b.Set != 0 {
			return fmt.Errorf("binding %d uses set %d", b.Binding, b.Set)
		}
		if b.Name == "" {
			return fmt.Errorf("binding %d has no block name", b.Binding)
		}
	}
	if s.WorkgroupBytes > maxWorkgroupBytes {
		return fmt.Errorf("workgroup memory exceeds %d bytes: %d", maxWorkgroupBytes, s.WorkgroupBytes)
	}
	if (s.WorkgroupBytes > 0) != (s.Barriers > 0) {
		return fmt.Errorf("workgroup memory/barrier mismatch: %d bytes, %d barriers", s.WorkgroupBytes, s.Barriers)
	}
	if len(s.Capabilities) != 1 || s.Capabilities[0] != spvCapabilityShader {
		return fmt.Errorf("unexpected capabilities %v", s.Capabilities)
	}
	for name := range s.ExtInsts {
		if !allowedGLSL450[name] {
			return fmt.Errorf("unexpected GLSL.std.450 intrinsic %s", name)
		}
	}
	return nil
}
