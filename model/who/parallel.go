package who

import (
	"runtime"
	"sync"
)

// maxWhoWorkers caps the worker count for graph-internal parallelism, matching
// the GEMM pool's ceiling so a parallel pass never oversubscribes the pinned
// performance-core set.
const maxWhoWorkers = 8

// whoConvMinChan is the smallest number of output channels a Conv-parallelism
// worker receives. Conv output channels write disjoint output slices, so the
// channel loop parallelizes bit-identically; this bounds the chunk size so
// goroutine spawn overhead stays below the compute it saves on small convs.
const whoConvMinChan = 16

// whoConv2DMinChan is the 2-D conv's per-worker channel floor. The 2-D convs
// (the voice ResNet, whose stages run 32-256 channels over a large spatial
// grid) carry far more work per output channel than the encoder's 1-D convs,
// and its first stage has only 32 of them; a finer floor keeps all workers
// busy there instead of leaving the biggest stage on two.
const whoConv2DMinChan = 4

// MatMul (NN) routing thresholds. The graph's attention matmuls are batched
// (nb = heads) and mostly activation x activation, so they run the naive 1x16
// SgemmNN kernel unless a shape justifies a better path. These gates pick that
// path; all of them preserve bit-identical results (the blocked kernel and the
// column-parallel kernel both keep the same per-element accumulation order).
const (
	// whoBlockMinMK: M*K product below which packing B into [k,16] GEBP panels
	// is not amortized by the M/4 row blocks that reuse them. Measured on the
	// who shapes: blocked wins >=2x at M*K>=8192 and loses slightly below it.
	whoBlockMinMK = 8192
	// whoColParMinCols / whoColParMinWork: a single-batch matmul with a very
	// wide N (mask/queries heads) scales best by splitting columns across
	// workers; below this it is too small to pay for goroutines.
	whoColParMinCols = 1024
	whoColParMinWork = 8 << 20
	// whoBatchParMinWork: total batched work (nb*M*N*K) below which spawning one
	// goroutine per batch element costs more than it saves.
	whoBatchParMinWork = 4 << 20
)

// parallelChunks splits [0,n) into up to maxWhoWorkers contiguous ranges and
// runs fn(lo,hi) on each through a goroutine, waiting for all to finish. It is
// for passes whose output elements are independent: each fn(lo,hi) computes its
// range with the same per-element kernel sequence a serial pass would, and
// exactly one goroutine writes each output element, so results are bit-identical
// at any worker count (the same argument that makes the cohereasrv2 load-time
// and attention parallelizations parity-safe).
//
// minChunk bounds the smallest range a worker receives, keeping goroutine spawn
// overhead below the compute it saves. When parallelism is unavailable
// (GOMAXPROCS < 2) or the work is below the threshold (n < 2*minChunk), it runs
// a single inline fn(0,n) call instead.
func parallelChunks(n, minChunk int, fn func(lo, hi int)) {
	if n < 2*minChunk || runtime.GOMAXPROCS(0) < 2 {
		fn(0, n)
		return
	}
	w := runtime.GOMAXPROCS(0)
	if w > maxWhoWorkers {
		w = maxWhoWorkers
	}
	if c := n / minChunk; c < w {
		w = c
	}
	if w < 2 {
		fn(0, n)
		return
	}
	var wg sync.WaitGroup
	per := (n + w - 1) / w
	for i := 0; i < w; i++ {
		lo := i * per
		hi := min((i+1)*per, n)
		if lo >= hi {
			break
		}
		wg.Add(1)
		go func(lo, hi int) {
			defer wg.Done()
			fn(lo, hi)
		}(lo, hi)
	}
	wg.Wait()
}
