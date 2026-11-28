package pockettts

import (
	"runtime"
	"testing"
)

// Report aggregate mallocs without AllocsPerRun's temporary GOMAXPROCS=1 or
// integer averaging. This does not attribute allocations to model/runtime;
// any unrelated process-wide allocation is included and must be investigated.
func TestReleasedWarmGenerateTotalAllocDiagnostic(t *testing.T) {
	session, noise, pcm := releasedWarmSession(t, 5)
	tokens := []uint32{2994, 578, 682}
	const runs = 10
	if _, err := session.GenerateInto(pcm, tokens, 5, 3, 1, -4, noise); err != nil {
		t.Fatal(err)
	}
	procs := runtime.GOMAXPROCS(0)
	var before, after runtime.MemStats
	runtime.ReadMemStats(&before)
	for i := 0; i < runs; i++ {
		n, err := session.GenerateInto(pcm, tokens, 5, 3, 1, -4, noise)
		if err != nil || n != 5*SamplesPerFrame {
			t.Fatalf("run=%d count=%d err=%v", i, n, err)
		}
	}
	runtime.ReadMemStats(&after)
	t.Logf("runs=%d GOMAXPROCS=%d total_mallocs=%d total_alloc_bytes=%d (aggregate diagnostic, no integer average)", runs, procs, after.Mallocs-before.Mallocs, after.TotalAlloc-before.TotalAlloc)
}
