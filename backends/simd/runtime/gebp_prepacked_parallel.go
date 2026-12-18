package simd

import (
	"runtime"
	"sync"

	"github.com/rcarmo/go-pherence/internal/checked"
)

// SgemmNTPrepackedParallelTo partitions complete 16-column panels across up
// to GOMAXPROCS workers, throttled so each worker gets a meaningful share of
// the GEMM work. Each worker calls the checked prepacked kernel on disjoint
// output columns, so each output accumulates in the same order as
// SgemmNTPrepackedTo — results are bit-identical at any worker count. For
// small jobs and unavailable SIMD it uses that kernel directly. The caller
// owns all slices; no goroutine survives this call.
func SgemmNTPrepackedParallelTo(c, a, weights, packed []float32, m, n, k int, alpha float32, lda, ldb, ldc int) bool {
	if !validSgemmSliceArgs(c, a, weights, m, n, k, lda, ldb, ldc, true) {
		return false
	}
	panels, packedLen, ok := checkedSgemmNTFullPanelLayout(n, k)
	if !ok || len(packed) < packedLen || packedLen > 0 && (!float32SlicesDisjoint(packed[:packedLen], c) || !float32SlicesDisjoint(packed[:packedLen], a) || !float32SlicesDisjoint(packed[:packedLen], weights)) {
		return false
	}
	workers := min(runtime.GOMAXPROCS(0), panels)
	// Cap at 8 workers: an idle-machine GOMAXPROCS sweep on the en_us fixture
	// shows encoder GEMMs scaling 4->8 workers (5.2s -> 3.7s encode) but
	// collapsing at 9+ (8.1s at 9, 12.6s at 12). Each call ends in a
	// wg.Wait barrier, so with more workers than the box can quietly hold,
	// one preempted worker becomes tail latency for every call. Eight is the
	// empirical optimum; the work throttle below still trims smaller jobs.
	workers = min(workers, 8)
	// Column partitioning is bit-exact at any worker count (each output panel
	// accumulates over k in the same order in exactly one worker), so the only
	// cost of more workers is goroutine spawn/join. Require ~8M MACs of GEMM
	// work per worker so that overhead stays negligible; smaller jobs fall
	// through to the serial kernel below. The previous hard cap of four left
	// the encoder's batch GEMMs at ~2.4 cores on a 12-core machine.
	if mn, okMN := checked.MulInt(m, n); okMN {
		if work, okK := checked.MulInt(mn, k); okK {
			if w := work >> 23; w < workers {
				workers = max(w, 1)
			}
		}
	}
	// Preserve the serial API's behaviour for overlapping raw operands;
	// partitioning such input would introduce concurrent reads and writes.
	// The m floor is an efficiency heuristic, not correctness: column
	// partitioning is bit-exact at any m (one worker owns each panel's k
	// accumulation) and the work throttle above already serialises jobs too
	// small to amortise the spawn. m >= 16 lets small-batch GEMMs (a short
	// trailing audio segment, t=28) use the parallel kernel instead of falling
	// off to the ~3x slower blocked-FMA path.
	if !HasSgemmAsm || m < 16 || n < 256 || k < 256 || workers < 2 || !float32SlicesDisjoint(c, a) || !float32SlicesDisjoint(c, weights) {
		return SgemmNTPrepackedTo(c, a, weights, packed, m, n, k, alpha, lda, ldb, ldc)
	}
	// Check partition arithmetic before writing to C. The packed panel
	// footprint was checked above; n, ldb and ldc came through slice checks.
	panelStride, ok := checked.MulInt(k, gebpNR)
	if !ok {
		return false
	}
	var wg sync.WaitGroup
	results := make([]bool, workers)
	for worker := 0; worker < workers; worker++ {
		start := worker * panels / workers
		end := (worker + 1) * panels / workers
		col := start * gebpNR
		cols := (end - start) * gebpNR
		wg.Add(1)
		go func(index, col, cols, start int) {
			defer wg.Done()
			results[index] = SgemmNTPrepackedTo(c[col:], a, weights[col*ldb:], packed[start*panelStride:], m, cols, k, alpha, lda, ldb, ldc)
		}(worker, col, cols, start)
	}
	wg.Wait()
	for _, result := range results {
		if !result {
			return false
		}
	}
	if tail := panels * gebpNR; tail < n {
		return SgemmNTTo(c[tail:], a, weights[tail*ldb:], m, n-tail, k, alpha, lda, ldb, ldc)
	}
	return true
}
