package spirvabi

import (
	"encoding/binary"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func words(instructions ...[]uint32) []byte {
	out := []uint32{spvMagic, 0, 0, 0, 0}
	for _, ins := range instructions {
		out = append(out, uint32(len(ins))<<16|ins[0])
		out = append(out, ins[1:]...)
	}
	b := make([]byte, len(out)*4)
	for i, v := range out {
		binary.LittleEndian.PutUint32(b[i*4:], v)
	}
	return b
}

func rawWords(values ...uint32) []byte {
	b := make([]byte, len(values)*4)
	for i, v := range values {
		binary.LittleEndian.PutUint32(b[i*4:], v)
	}
	return b
}

func stringWords(s string) []uint32 {
	b := append([]byte(s), 0)
	for len(b)%4 != 0 {
		b = append(b, 0)
	}
	out := make([]uint32, len(b)/4)
	for i := range out {
		out[i] = binary.LittleEndian.Uint32(b[i*4:])
	}
	return out
}

func minimalModule() []byte {
	return words(
		[]uint32{spvOpCapability, spvCapabilityShader},
		[]uint32{spvOpExecutionMode, 0, spvExecutionLocalSize, 256, 1, 1},
	)
}

func TestParseRejectsMalformed(t *testing.T) {
	for _, tc := range []struct {
		name string
		blob []byte
		want string
	}{
		{"empty", nil, "byte bound"},
		{"unaligned", make([]byte, 21), "byte bound"},
		{"bad magic", rawWords(1, 0, 0, 0, 0), "magic"},
		{"zero word count", rawWords(spvMagic, 0, 0, 0, 0, spvOpCapability), "framing"},
		{"truncated", rawWords(spvMagic, 0, 0, 0, 0, 2<<16|spvOpCapability), "framing"},
		{"short capability", rawWords(spvMagic, 0, 0, 0, 0, 1<<16|spvOpCapability), "OpCapability"},
		{"short ext import", words([]uint32{spvOpExtInstImport, 1}), "OpExtInstImport"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, err := Parse(tc.blob)
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("got %v, want %s", err, tc.want)
			}
		})
	}
}

func TestParseCollectsABIDeclarations(t *testing.T) {
	blob := words(
		[]uint32{spvOpCapability, spvCapabilityShader},
		[]uint32{spvOpExecutionMode, 0, spvExecutionLocalSize, 16, 16, 1},
		append([]uint32{spvOpExtInstImport, 9}, stringWords("GLSL.std.450")...),
		[]uint32{spvOpExtInst, 20, 21, 9, 50},
		[]uint32{spvOpExtInst, 20, 22, 9, 99},
		append([]uint32{spvOpName, 1}, stringWords("P")...),
		append([]uint32{spvOpMemberName, 1, 0}, stringWords("n")...),
		[]uint32{spvOpMemberDecorate, 1, 0, spvDecOffset, 0},
		[]uint32{spvOpMemberDecorate, 1, 1, spvDecOffset, 4},
		append([]uint32{spvOpName, 2}, stringWords("X")...),
		append([]uint32{spvOpMemberName, 2, 0}, stringWords("x")...),
		[]uint32{spvOpDecorate, 7, spvDecDescriptorSet, 0},
		[]uint32{spvOpDecorate, 7, spvDecBinding, 3},
		[]uint32{spvOpDecorate, 7, spvDecNonWritable},
		[]uint32{spvOpDecorate, 8, spvDecDescriptorSet, 0},
		[]uint32{spvOpDecorate, 8, spvDecBinding, 4},
		[]uint32{spvOpDecorate, 8, spvDecNonReadable},
		[]uint32{spvOpTypeInt, 10, 32, 0},
		[]uint32{spvOpTypeFloat, 11, 32},
		[]uint32{spvOpTypeStruct, 1, 10, 11},
		[]uint32{spvOpTypePointer, 12, spvStoragePushConstant, 1},
		[]uint32{spvOpTypeStruct, 2, 11},
		[]uint32{spvOpTypePointer, 13, spvStorageUniform, 2},
		[]uint32{spvOpTypePointer, 14, spvStorageStorageBuffer, 2},
		[]uint32{spvOpConstant, 10, 15, 256},
		[]uint32{spvOpTypeArray, 16, 11, 15},
		[]uint32{spvOpTypePointer, 17, spvStorageWorkgroup, 16},
		[]uint32{spvOpTypeRuntimeArray, 18, 11},
		[]uint32{spvOpVariable, 12, 3, spvStoragePushConstant},
		[]uint32{spvOpVariable, 13, 7, spvStorageUniform},
		[]uint32{spvOpVariable, 14, 8, spvStorageStorageBuffer},
		[]uint32{spvOpVariable, 17, 19, spvStorageWorkgroup},
		[]uint32{spvOpControlBarrier, 2, 2, 264},
	)
	m, err := Parse(blob)
	if err != nil {
		t.Fatal(err)
	}
	if m.local != [3]uint32{16, 16, 1} || m.barriers != 1 || m.opCount != 33 {
		t.Fatalf("module header: local=%v barriers=%d ops=%d", m.local, m.barriers, m.opCount)
	}
	if m.extInsts["Fma"] != 1 || m.extInsts["unknown_99"] != 1 {
		t.Fatalf("extinsts: %v", m.extInsts)
	}
	if got := m.typeSize(1, map[uint32]bool{}); got != 8 {
		t.Fatalf("push struct size = %d", got)
	}
	if got := m.typeSize(18, map[uint32]bool{}); got != 0 {
		t.Fatalf("runtime array size = %d", got)
	}
	if got := m.structLabel(2); got != "X:x" {
		t.Fatalf("struct label = %q", got)
	}
	if got := storageLabel(99); got != "storage_99" {
		t.Fatalf("unknown storage = %q", got)
	}
}

func TestSummarizeFileAndBuildSummary(t *testing.T) {
	dir := t.TempDir()
	for _, name := range []string{"z.spv", "a.spv"} {
		if err := os.WriteFile(filepath.Join(dir, name), minimalModule(), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(filepath.Join(dir, "bad.spv"), []byte("bad"), 0o644); err != nil {
		t.Fatal(err)
	}
	s, err := SummarizeFile(filepath.Join(dir, "a.spv"))
	if err != nil {
		t.Fatal(err)
	}
	if s.Name != "a.spv" || s.Local != [3]uint32{256, 1, 1} || s.OpCount != 2 {
		t.Fatalf("summary: %+v", s)
	}
	if _, err := SummarizeFile(filepath.Join(dir, "bad.spv")); err == nil {
		t.Fatal("expected malformed module rejection")
	}
	if _, err := SummarizeFile(filepath.Join(dir, "missing.spv")); err == nil {
		t.Fatal("expected missing file rejection")
	}
	if _, err := SummarizeFile(filepath.Join(dir, "nopointer.spv")); err == nil {
		// Not created: this branch is exercised below with a real module.
		t.Fatal("expected missing file rejection")
	}
	blob := words(
		[]uint32{spvOpTypeFloat, 11, 32},
		[]uint32{spvOpVariable, 99, 7, spvStorageUniform},
	)
	missing := filepath.Join(dir, "nopointer.spv")
	if err := os.WriteFile(missing, blob, 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := SummarizeFile(missing); err == nil || !strings.Contains(err.Error(), "without pointer type") {
		t.Fatalf("got %v, want pointer type error", err)
	}
	if err := os.Remove(missing); err != nil {
		t.Fatal(err)
	}

	summary, err := BuildSummary(dir)
	if err == nil {
		t.Fatal("expected build to fail on bad.spv")
	}
	if err := os.Remove(filepath.Join(dir, "bad.spv")); err != nil {
		t.Fatal(err)
	}
	summary, err = BuildSummary(dir)
	if err != nil {
		t.Fatal(err)
	}
	if summary.Schema != Schema || summary.Generator != Generator || summary.Target != Target {
		t.Fatalf("metadata: %+v", summary)
	}
	if len(summary.Shaders) != 2 || summary.Shaders[0].Name != "a.spv" || summary.Shaders[1].Name != "z.spv" {
		t.Fatalf("ordering: %+v", summary.Shaders)
	}
	empty := t.TempDir()
	if _, err := BuildSummary(empty); err == nil {
		t.Fatal("expected empty directory rejection")
	}
}

func TestSummarizeFileABI(t *testing.T) {
	dir := t.TempDir()
	blob := words(
		[]uint32{spvOpCapability, spvCapabilityShader},
		[]uint32{spvOpExecutionMode, 0, spvExecutionLocalSize, 256, 1, 1},
		append([]uint32{spvOpName, 1}, stringWords("P")...),
		append([]uint32{spvOpMemberName, 1, 0}, stringWords("n")...),
		[]uint32{spvOpMemberDecorate, 1, 0, spvDecOffset, 0},
		[]uint32{spvOpMemberDecorate, 1, 1, spvDecOffset, 4},
		append([]uint32{spvOpName, 2}, stringWords("X")...),
		append([]uint32{spvOpMemberName, 2, 0}, stringWords("x")...),
		[]uint32{spvOpDecorate, 7, spvDecDescriptorSet, 0},
		[]uint32{spvOpDecorate, 7, spvDecBinding, 0},
		[]uint32{spvOpTypeInt, 10, 32, 0},
		[]uint32{spvOpTypeFloat, 11, 32},
		[]uint32{spvOpTypeStruct, 1, 10, 11},
		[]uint32{spvOpTypeStruct, 2, 11},
		[]uint32{spvOpTypePointer, 12, spvStoragePushConstant, 1},
		[]uint32{spvOpTypePointer, 13, spvStorageUniform, 2},
		[]uint32{spvOpConstant, 10, 15, 256},
		[]uint32{spvOpTypeArray, 16, 11, 15},
		[]uint32{spvOpTypePointer, 17, spvStorageWorkgroup, 16},
		[]uint32{spvOpVariable, 12, 3, spvStoragePushConstant},
		[]uint32{spvOpVariable, 13, 7, spvStorageUniform},
		[]uint32{spvOpVariable, 17, 19, spvStorageWorkgroup},
	)
	path := filepath.Join(dir, "mini.spv")
	if err := os.WriteFile(path, blob, 0o644); err != nil {
		t.Fatal(err)
	}
	s, err := SummarizeFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if s.PushBytes != 8 || s.WorkgroupBytes != 1024 || len(s.Bindings) != 1 {
		t.Fatalf("summary: %+v", s)
	}
	b := s.Bindings[0]
	if b.Set != 0 || b.Binding != 0 || b.Storage != "Uniform" || b.Access != "rw" || b.Name != "X:x" {
		t.Fatalf("binding: %+v", b)
	}
}

func TestSummaryEdgeCases(t *testing.T) {
	if got, _ := spvString([]uint32{0x41414141}, 0); got != "" {
		t.Fatalf("unterminated string = %q", got)
	}
	if got := firstWord(nil); got != 0 {
		t.Fatalf("empty decoration operand = %d", got)
	}
	for sc, want := range map[uint32]string{
		spvStoragePushConstant: "PushConstant", spvStorageWorkgroup: "Workgroup",
		spvStorageStorageBuffer: "StorageBuffer", spvStorageUniform: "Uniform",
	} {
		if got := storageLabel(sc); got != want {
			t.Fatalf("storage %d = %q, want %q", sc, got, want)
		}
	}

	dir := t.TempDir()
	blob := words(
		[]uint32{spvOpCapability, 2},
		[]uint32{spvOpCapability, 1},
		[]uint32{spvOpExecutionMode, 0, spvExecutionLocalSize, 256, 1, 1},
		append([]uint32{spvOpExtInstImport, 9}, stringWords("GLSL.std.450")...),
		[]uint32{spvOpExtInst, 20, 21, 10, 50},
		append([]uint32{spvOpName, 2}, stringWords("X")...),
		[]uint32{spvOpDecorate, 7, spvDecDescriptorSet, 0},
		[]uint32{spvOpDecorate, 7, spvDecBinding, 1},
		[]uint32{spvOpDecorate, 7, spvDecNonWritable},
		[]uint32{spvOpDecorate, 8, spvDecDescriptorSet, 1},
		[]uint32{spvOpDecorate, 8, spvDecBinding, 0},
		[]uint32{spvOpDecorate, 8, spvDecNonReadable},
		[]uint32{spvOpDecorate, 9, spvDecDescriptorSet, 0},
		[]uint32{spvOpDecorate, 9, spvDecBinding, 2},
		[]uint32{spvOpTypeInt, 10, 32, 0},
		[]uint32{spvOpTypeFloat, 11, 32},
		[]uint32{spvOpTypeVector, 12, 11, 4},
		[]uint32{spvOpTypeStruct, 2, 11},
		[]uint32{spvOpTypePointer, 13, spvStorageUniform, 2},
		[]uint32{spvOpTypePointer, 14, spvStorageStorageBuffer, 2},
		[]uint32{spvOpTypeStruct, 15, 11},
		[]uint32{spvOpMemberDecorate, 15, 0, spvDecOffset, 0},
		[]uint32{spvOpTypePointer, 16, spvStoragePushConstant, 15},
		[]uint32{spvOpTypeStruct, 17, 17},
		[]uint32{spvOpVariable, 13, 7, spvStorageUniform},
		[]uint32{spvOpVariable, 13, 8, spvStorageUniform},
		[]uint32{spvOpVariable, 14, 9, spvStorageStorageBuffer},
		[]uint32{spvOpVariable, 16, 18, spvStoragePushConstant},
	)
	m, err := Parse(blob)
	if err != nil {
		t.Fatal(err)
	}
	if m.extInsts["Fma"] != 0 {
		t.Fatalf("wrong-set extinst recorded: %v", m.extInsts)
	}
	if got := m.typeSize(12, map[uint32]bool{}); got != 16 {
		t.Fatalf("vector size = %d", got)
	}
	if got := m.typeSize(999, map[uint32]bool{}); got != 0 {
		t.Fatalf("missing type size = %d", got)
	}
	if got := m.typeSize(17, map[uint32]bool{}); got != 0 {
		t.Fatalf("cyclic type size = %d", got)
	}
	if got := m.structLabel(2); got != "X" {
		t.Fatalf("memberless label = %q", got)
	}

	path := filepath.Join(dir, "edges.spv")
	if err := os.WriteFile(path, blob, 0o644); err != nil {
		t.Fatal(err)
	}
	s, err := SummarizeFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if len(s.Capabilities) != 2 || s.Capabilities[0] != 1 || s.Capabilities[1] != 2 {
		t.Fatalf("capability order: %v", s.Capabilities)
	}
	if len(s.Bindings) != 3 {
		t.Fatalf("bindings: %+v", s.Bindings)
	}
	if s.Bindings[0].Set != 0 || s.Bindings[0].Binding != 1 || s.Bindings[0].Access != "ro" {
		t.Fatalf("binding 0: %+v", s.Bindings[0])
	}
	if s.Bindings[1].Set != 0 || s.Bindings[1].Binding != 2 || s.Bindings[1].Access != "rw" || s.Bindings[1].Storage != "StorageBuffer" {
		t.Fatalf("binding 1: %+v", s.Bindings[1])
	}
	if s.Bindings[2].Set != 1 || s.Bindings[2].Binding != 0 || s.Bindings[2].Access != "wo" {
		t.Fatalf("binding 2: %+v", s.Bindings[2])
	}
}

func TestCheckShape(t *testing.T) {
	base := func() Shader {
		return Shader{
			Local:        [3]uint32{256, 1, 1},
			Capabilities: []uint32{spvCapabilityShader},
			Bindings:     []Binding{{Set: 0, Binding: 0, Name: "X:x"}},
			ExtInsts:     map[string]int{"Fma": 1},
		}
	}
	if err := CheckShape(base()); err != nil {
		t.Fatalf("baseline: %v", err)
	}
	for _, tc := range []struct {
		name   string
		mutate func(*Shader)
	}{
		{"local size", func(s *Shader) { s.Local = [3]uint32{64, 1, 1} }},
		{"push size", func(s *Shader) { s.PushBytes = maxPushBytes + 1 }},
		{"no bindings", func(s *Shader) { s.Bindings = nil }},
		{"too many bindings", func(s *Shader) { s.Bindings = make([]Binding, maxBindings+1) }},
		{"nonzero set", func(s *Shader) { s.Bindings[0].Set = 1 }},
		{"unnamed binding", func(s *Shader) { s.Bindings[0].Name = "" }},
		{"workgroup size", func(s *Shader) { s.WorkgroupBytes = maxWorkgroupBytes + 1 }},
		{"workgroup without barrier", func(s *Shader) { s.WorkgroupBytes = 1024 }},
		{"barrier without workgroup", func(s *Shader) { s.Barriers = 1 }},
		{"capability", func(s *Shader) { s.Capabilities = []uint32{spvCapabilityShader, 2} }},
		{"intrinsic", func(s *Shader) { s.ExtInsts["Unknown"] = 1 }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s := base()
			tc.mutate(&s)
			if err := CheckShape(s); err == nil {
				t.Fatal("expected rejection")
			}
		})
	}
}
