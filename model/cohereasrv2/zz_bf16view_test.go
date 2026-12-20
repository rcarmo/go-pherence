package cohereasrv2

import (
	"testing"

	simd "github.com/rcarmo/go-pherence/backends/simd/runtime"
	"github.com/rcarmo/go-pherence/loader/weights"
)

// TestZZBF16ViewBitIdentity verifies that the zero-copy BF16 view
// (getBF16View), widened to F32, is bit-identical to the copying GetFloat32
// path. This validates the unsafe byte->uint16 reinterpretation used to keep
// checkpoint weights as reclaimable mmap page cache instead of anonymous heap.
// Opt-in (COHERE_MEM_TEST=1).
func TestZZBF16ViewBitIdentity(t *testing.T) {
	dir := zzMemDir(t)
	source, err := weights.OpenSafetensors(dir)
	if err != nil {
		t.Skipf("open weights: %v", err)
	}
	defer source.Close()

	const name = "encoder.layers.0.feed_forward1.gate_proj.weight"
	view, err := getBF16View(source, name)
	if err != nil {
		t.Fatalf("getBF16View(%s): %v", name, err)
	}
	want, _, err := source.GetFloat32(name)
	if err != nil {
		t.Fatalf("GetFloat32(%s): %v", name, err)
	}
	if len(view) != len(want) {
		t.Fatalf("length mismatch: view %d uint16, f32 %d", len(view), len(want))
	}
	got := make([]float32, len(view))
	simd.BF16ToF32SliceInto(view, got)
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("element %d: view-widened %v != GetFloat32 %v", i, got[i], want[i])
		}
	}
	// The encoder GEMM path (gemmRowsPBf16) widens via BF16WidenToF32, the
	// SIMD (NEON) + worker-parallel kernel; confirm it is bit-identical too.
	gotSimd := make([]float32, len(view))
	simd.BF16WidenToF32(gotSimd, view)
	for i := range want {
		if gotSimd[i] != want[i] {
			t.Fatalf("element %d: BF16WidenToF32 %v != GetFloat32 %v", i, gotSimd[i], want[i])
		}
	}
	t.Logf("OK: %s (%d elements) bit-identical: zero-copy view, BF16ToF32SliceInto, and BF16WidenToF32 all match GetFloat32", name, len(view))
}
