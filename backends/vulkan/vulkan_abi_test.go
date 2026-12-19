package vulkan

import (
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"testing"

	"github.com/rcarmo/go-pherence/internal/spirvabi"
)

// Offline, deterministic inventory of the checked-in Vulkan shader ABI. The
// parser lives in internal/spirvabi; this test owns the repository golden file
// and the normal go test gate. No Vulkan device, driver or external SPIR-V
// tool is involved.

func TestVulkanShaderABISummary(t *testing.T) {
	got, err := spirvabi.BuildSummary("shaders")
	if err != nil {
		t.Fatal(err)
	}
	for _, s := range got.Shaders {
		if err := spirvabi.CheckShape(s); err != nil {
			t.Errorf("%s: %v", s.Name, err)
		}
	}

	goldenPath := filepath.Join("testdata", "vulkan-abi-summary.json")
	if os.Getenv("GO_PHERENCE_UPDATE_VULKAN_ABI_GOLDEN") == "1" {
		b, err := json.MarshalIndent(got, "", "  ")
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(goldenPath, append(b, '\n'), 0o644); err != nil {
			t.Fatal(err)
		}
		t.Logf("updated %s with %d shaders", goldenPath, len(got.Shaders))
		return
	}

	b, err := os.ReadFile(goldenPath)
	if err != nil {
		t.Fatalf("read golden: %v (set GO_PHERENCE_UPDATE_VULKAN_ABI_GOLDEN=1 to create)", err)
	}
	var want spirvabi.Summary
	if err := json.Unmarshal(b, &want); err != nil {
		t.Fatalf("parse golden: %v", err)
	}
	if got.Schema != want.Schema || got.Generator != want.Generator || got.Target != want.Target {
		t.Errorf("golden metadata drift: got %d/%q/%q want %d/%q/%q", got.Schema, got.Generator, got.Target, want.Schema, want.Generator, want.Target)
	}
	if len(got.Shaders) != len(want.Shaders) {
		t.Fatalf("shader count drift: got %d want %d", len(got.Shaders), len(want.Shaders))
	}
	for i := range got.Shaders {
		if !reflect.DeepEqual(got.Shaders[i], want.Shaders[i]) {
			gb, _ := json.Marshal(got.Shaders[i])
			wb, _ := json.Marshal(want.Shaders[i])
			t.Errorf("%s ABI drift:\n got %s\nwant %s", got.Shaders[i].Name, gb, wb)
		}
	}
}
