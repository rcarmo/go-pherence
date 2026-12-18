package simd

import (
	"fmt"
	"os"
	"runtime"
	"testing"
	"time"
)

// TestZZMech runs the real decode GEMV path (GemmRowsParallel batch=1 ->
// gemmRowsParallelDots -> gemvRowsDense) at the process's GOMAXPROCS —
// controlled externally via env + taskset — so `perf stat` can attribute
// hardware counters (cache misses, context switches, IPC) to a single thread
// count. This isolates the Item-4 mechanism question: why does decode bandwidth
// halve at >=6 OS threads? Weights use a cheap deterministic fill (memory
// behavior is value-independent) and the GEMV loop dominates the window, so
// perf counters reflect the GEMV, not allocation. Gated behind ZZ_MECH=1.
func TestZZMech(t *testing.T) {
	if os.Getenv("ZZ_MECH") == "" {
		t.Skip("set ZZ_MECH=1")
	}
	// The Cohere decode shapes, in the order the decoder hits them per token.
	shapes := [][2]int{{512, 1024}, {1024, 1024}, {3072, 1024}, {1024, 3072}, {16384, 1024}}
	const copies = 4 // rotate to keep the big shapes DRAM-resident (defeat L3)
	gp := runtime.GOMAXPROCS(0)
	var totBytes int64
	t0all := time.Now()
	for _, s := range shapes {
		rows, cols := s[0], s[1]
		x := make([]float32, cols)
		for i := range x {
			x[i] = float32(i%997)/997.0 - 0.5
		}
		ws := make([][]float32, copies)
		for c := range ws {
			ws[c] = make([]float32, rows*cols)
			for i := range ws[c] {
				ws[c][i] = float32((i+c)%997)/997.0 - 0.5
			}
		}
		out := make([]float32, rows)
		perCall := int64(rows*cols*4 + cols*4 + rows*4)
		for i := 0; i < 8; i++ {
			GemmRowsParallel(out, x, ws[i%copies], 1, rows, cols)
		}
		n := 1500
		if rows*cols >= 4_000_000 {
			n = 150
		}
		t0 := time.Now()
		for i := 0; i < n; i++ {
			GemmRowsParallel(out, x, ws[i%copies], 1, rows, cols)
		}
		el := time.Since(t0)
		totBytes += perCall * int64(n)
		fmt.Printf("gp=%2d rows=%5d cols=%5d: %6.2f GB/s\n", gp, rows, cols,
			float64(perCall*int64(n))/el.Seconds()/1e9)
	}
	fmt.Printf("gp=%d TOTAL streamed %.2f GB in %v\n", gp, float64(totBytes)/1e9, time.Since(t0all).Round(time.Millisecond))
}
