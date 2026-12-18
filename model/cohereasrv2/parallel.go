package cohereasrv2

import (
	"runtime"
	"sync"
)

// parallelRows splits [0,rows) into up to 8 contiguous ranges and runs
// fn(lo,hi) on each through a goroutine, waiting for all to finish. It is for
// elementwise / convolution passes whose output elements are independent: each
// fn(lo,hi) computes its range with the same per-element kernel sequence a
// serial pass would, and exactly one goroutine writes each output element, so
// results are bit-identical at any worker count (the same argument that makes
// the load-time and attention parallelizations parity-safe).
//
// minChunk bounds the smallest range a worker receives, keeping goroutine
// spawn overhead below the compute it saves. When parallelism is unavailable
// (GOMAXPROCS < 2) or the work is below the threshold (rows < 2*minChunk), it
// runs a single inline fn(0,rows) call instead. The worker count is capped at
// 8 to match the GEMM pool's maxParallelWorkers ceiling.
func parallelRows(rows, minChunk int, fn func(lo, hi int)) {
	if rows < 2*minChunk || runtime.GOMAXPROCS(0) < 2 {
		fn(0, rows)
		return
	}
	w := runtime.GOMAXPROCS(0)
	if w > 8 {
		w = 8
	}
	if c := rows / minChunk; c < w {
		w = c
	}
	if w < 2 {
		fn(0, rows)
		return
	}
	var wg sync.WaitGroup
	per := (rows + w - 1) / w
	for i := 0; i < w; i++ {
		lo := i * per
		hi := min((i+1)*per, rows)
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
