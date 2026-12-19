package simd

import (
	"runtime"
	"sync"

	"github.com/rcarmo/go-pherence/internal/checked"
)

// GemvRows computes out[rows] = W[rows,cols] · x[cols], where W is row-major.
// It is the backend-owned dense F32 GEMV reference used by CPU fallbacks and
// future optimized dispatch paths.
func GemvRows(out, x, w []float32, rows, cols int) bool {
	weightLen, ok := checked.MulInt(rows, cols)
	if rows <= 0 || cols <= 0 || !ok || len(out) < rows || len(x) < cols || len(w) < weightLen {
		return false
	}
	gemvRowsDense(out[:rows], x[:cols], w[:weightLen], rows, cols)
	return true
}

func gemvRowsDense(out, x, w []float32, rows, cols int) {
	// x4 wins reliably for cache-resident rows and large output matrices, but
	// can regress small-row K=4096 bandwidth cases.
	if cols <= 2048 || rows >= 256 {
		row := 0
		for ; row+8 <= rows; row += 8 {
			dotRowsx8(out[row:row+8], w[row*cols:(row+8)*cols], x, cols)
		}
		for ; row+4 <= rows; row += 4 {
			d0, d1, d2, d3 := dotRowsx4(w[row*cols:(row+4)*cols], x, cols)
			out[row+0] = d0
			out[row+1] = d1
			out[row+2] = d2
			out[row+3] = d3
		}
		for ; row < rows; row++ {
			out[row] = Sdot(x, w[row*cols:(row+1)*cols])
		}
		return
	}
	for row := 0; row < rows; row++ {
		out[row] = Sdot(x, w[row*cols:(row+1)*cols])
	}
}

// GemvRowsBF16 computes out[rows] = W_bf16[rows,cols] · x[cols], where W is
// row-major BF16 ([]uint16) and x/out are F32. Uses BF16DotF32 with F32 input.
// On amd64 with AVX2, this avoids full BF16→F32 weight decode.
func GemvRowsBF16(out []float32, x []float32, w []uint16, rows, cols int) bool {
	weightLen, ok := checked.MulInt(rows, cols)
	if rows <= 0 || cols <= 0 || !ok || len(out) < rows || len(x) < cols || len(w) < weightLen {
		return false
	}
	x = x[:cols]
	row := 0
	for ; row+8 <= rows; row += 8 {
		if !gemvRowsBF16x8(out[row:row+8], w[row*cols:(row+8)*cols], x, cols) {
			break
		}
	}
	for ; row+4 <= rows; row += 4 {
		d0, d1, d2, d3 := bf16DotF32x4(w[row*cols:(row+4)*cols], x, cols)
		out[row+0] = d0
		out[row+1] = d1
		out[row+2] = d2
		out[row+3] = d3
	}
	for ; row < rows; row++ {
		out[row] = BF16DotF32(w[row*cols:(row+1)*cols], x)
	}
	return true
}

// GemvRowsBF16BF16 computes out[rows] = W_bf16[rows,cols] · x_bf16[cols],
// where both W and x are BF16. Uses BF16DotAsm when available (AVX2).
// Output is F32. Fastest path for non-resident weight layers.
func GemvRowsBF16BF16(out []float32, x []uint16, w []uint16, rows, cols int) bool {
	weightLen, ok := checked.MulInt(rows, cols)
	if rows <= 0 || cols <= 0 || !ok || len(out) < rows || len(x) < cols || len(w) < weightLen {
		return false
	}
	x = x[:cols]
	row := 0
	for ; row+4 <= rows; row += 4 {
		d0, d1, d2, d3 := bf16DotBF16x4(w[row*cols:(row+4)*cols], x, cols)
		out[row+0] = d0
		out[row+1] = d1
		out[row+2] = d2
		out[row+3] = d3
	}
	for ; row < rows; row++ {
		out[row] = BF16DotAsm(w[row*cols:(row+1)*cols], x)
	}
	return true
}

// GemvCols computes out[cols] = x[rows] · W[rows,cols], where W is row-major.
func GemvCols(out, x, w []float32, rows, cols int) bool {
	weightLen, ok := checked.MulInt(rows, cols)
	if rows <= 0 || cols <= 0 || !ok || len(out) < cols || len(x) < rows || len(w) < weightLen {
		return false
	}
	for col := 0; col < cols; col++ {
		sum := float32(0)
		for row := 0; row < rows; row++ {
			sum += x[row] * w[row*cols+col]
		}
		out[col] = sum
	}
	return true
}

// GemmRows computes out[batch,rows] = x[batch,cols] @ W[rows,cols]^T.
//
// For batch > 1 this is deliberately not a loop of independent GEMV calls: it
// streams each W row once and accumulates all batch rows before moving to the
// next output row. DiffusionGemma uses this for selected MoE experts, e.g.
// [16,2816] × [704,2816]^T -> [16,704], where reusing the expert row across
// the 16 canvas positions avoids repeated weight walks.
func GemmRows(out, x, w []float32, batch, rows, cols int) bool {
	xLen, okX := checked.MulInt(batch, cols)
	outLen, okOut := checked.MulInt(batch, rows)
	weightLen, okW := checked.MulInt(rows, cols)
	if batch <= 0 || rows <= 0 || cols <= 0 || !okX || !okOut || !okW || len(out) < outLen || len(x) < xLen || len(w) < weightLen {
		return false
	}
	if batch == 1 {
		return GemvRows(out[:rows], x[:cols], w[:weightLen], rows, cols)
	}
	out = out[:outLen]
	x = x[:xLen]
	w = w[:weightLen]
	for i := range out {
		out[i] = 0
	}
	for row := 0; row < rows; row++ {
		wrow := w[row*cols : (row+1)*cols]
		for col, wc := range wrow {
			for b := 0; b < batch; b++ {
				out[b*rows+row] += x[b*cols+col] * wc
			}
		}
	}
	return true
}

// GemmCols computes out[batch,cols] = x[batch,rows] @ W[rows,cols].
func GemmCols(out, x, w []float32, batch, rows, cols int) bool {
	xLen, okX := checked.MulInt(batch, rows)
	outLen, okOut := checked.MulInt(batch, cols)
	weightLen, okW := checked.MulInt(rows, cols)
	if batch <= 0 || rows <= 0 || cols <= 0 || !okX || !okOut || !okW || len(out) < outLen || len(x) < xLen || len(w) < weightLen {
		return false
	}
	for b := 0; b < batch; b++ {
		if !GemvCols(out[b*cols:(b+1)*cols], x[b*rows:(b+1)*rows], w[:weightLen], rows, cols) {
			return false
		}
	}
	return true
}

// GemvRowsParallel computes out[rows] = W[rows,cols] · x[cols] using
// goroutines to parallelize across rows. Falls back to GemvRows for small M.
func GemvRowsParallel(out, x, w []float32, rows, cols int) bool {
	weightLen, ok := checked.MulInt(rows, cols)
	if rows <= 0 || cols <= 0 || !ok || len(out) < rows || len(x) < cols || len(w) < weightLen {
		return false
	}
	nWorkers := runtime.GOMAXPROCS(0)
	if rows < 256 || nWorkers <= 1 {
		return GemvRows(out, x, w, rows, cols)
	}
	x = x[:cols]
	if nWorkers > rows/64 {
		nWorkers = rows / 64
	}
	if nWorkers > maxParallelWorkers() {
		nWorkers = maxParallelWorkers()
	}
	if nWorkers < 1 {
		nWorkers = 1
	}
	chunk := (rows + nWorkers - 1) / nWorkers
	var wg sync.WaitGroup
	for i := 0; i < nWorkers; i++ {
		start := i * chunk
		end := start + chunk
		if end > rows {
			end = rows
		}
		if start >= end {
			break
		}
		wg.Add(1)
		go func(s, e int) {
			defer wg.Done()
			gemvRowsDense(out[s:e], x, w[s*cols:e*cols], e-s, cols)
		}(start, end)
	}
	wg.Wait()
	return true
}

// GemvRowsBF16BF16Parallel computes out[rows] = W[rows,cols] · x[cols] using
// BF16 dot products across multiple goroutines.
func GemvRowsBF16BF16Parallel(out []float32, x []uint16, w []uint16, rows, cols int) bool {
	weightLen, ok := checked.MulInt(rows, cols)
	if rows <= 0 || cols <= 0 || !ok || len(out) < rows || len(x) < cols || len(w) < weightLen {
		return false
	}
	x = x[:cols]
	nWorkers := runtime.GOMAXPROCS(0)
	if nWorkers <= 1 {
		return GemvRowsBF16BF16(out, x, w, rows, cols)
	}
	if nWorkers > 6 {
		nWorkers = 6
	}
	if rows < nWorkers*64 {
		return GemvRowsBF16BF16(out, x, w, rows, cols)
	}
	chunk := (rows + nWorkers - 1) / nWorkers
	var wg sync.WaitGroup
	for wi := 0; wi < nWorkers; wi++ {
		start := wi * chunk
		end := start + chunk
		if end > rows {
			end = rows
		}
		if start >= end {
			break
		}
		wg.Add(1)
		go func(s, e int) {
			defer wg.Done()
			localOut := out[s:e]
			localW := w[s*cols : e*cols]
			row := 0
			for ; row+4 <= e-s; row += 4 {
				d0, d1, d2, d3 := bf16DotBF16x4(localW[row*cols:(row+4)*cols], x, cols)
				localOut[row+0] = d0
				localOut[row+1] = d1
				localOut[row+2] = d2
				localOut[row+3] = d3
			}
			for ; row < e-s; row++ {
				localOut[row] = BF16DotAsm(localW[row*cols:(row+1)*cols], x)
			}
		}(start, end)
	}
	wg.Wait()
	return true
}

// GemvRowsBF16Parallel computes out[rows] = W_bf16[rows,cols] · x[cols] with
// F32 activations and native-BF16 weights, parallelized across CPU cores by
// row. It halves the weight-streaming bandwidth of GemvRowsParallel for
// bandwidth-bound decode; numerics follow GemvRowsBF16 (BF16 weights widened
// inline, F32 accumulation, same 4-row kernel blocking).
func GemvRowsBF16Parallel(out []float32, x []float32, w []uint16, rows, cols int) bool {
	weightLen, ok := checked.MulInt(rows, cols)
	if rows <= 0 || cols <= 0 || !ok || len(out) < rows || len(x) < cols || len(w) < weightLen {
		return false
	}
	x = x[:cols]
	nWorkers := runtime.GOMAXPROCS(0)
	if rows < 256 || nWorkers <= 1 {
		return GemvRowsBF16(out, x, w[:weightLen], rows, cols)
	}
	if nWorkers > rows/64 {
		nWorkers = rows / 64
	}
	if nWorkers > maxParallelWorkers() {
		nWorkers = maxParallelWorkers()
	}
	if nWorkers < 1 {
		nWorkers = 1
	}
	// bf16Gemv8Fast is the build-time arm64 availability; HasVecAsm is the
	// runtime ASIMD gate and must also hold before entering assembly.
	if bf16Gemv8Fast && HasVecAsm && cols%8 == 0 {
		// Fast path: 8-row NEON kernel on even/odd-deinterleaved F32
		// activations. Weights stream as native BF16 (half the bytes of the
		// F32 path); accumulation order differs from GemvRowsBF16, so results
		// agree only within F32 rounding.
		//
		half := cols / 2
		xe := make([]float32, half)
		xo := make([]float32, half)
		for i := 0; i < half; i++ {
			xe[i] = x[2*i]
			xo[i] = x[2*i+1]
		}
		chunk := (rows + nWorkers - 1) / nWorkers
		var wg sync.WaitGroup
		for i := 0; i < nWorkers; i++ {
			start := i * chunk
			end := start + chunk
			if end > rows {
				end = rows
			}
			if start >= end {
				break
			}
			wg.Add(1)
			go func(s, e int) {
				defer wg.Done()
				o := out[s:e]
				ww := w[s*cols : e*cols]
				n := e - s
				row := 0
				for ; row+8 <= n; row += 8 {
					bf16GemvRows8xAsm(o[row:row+8], ww[row*cols:(row+8)*cols], xe, xo, half)
				}
				for ; row+4 <= n; row += 4 {
					d0, d1, d2, d3 := bf16DotF32x4(ww[row*cols:(row+4)*cols], x, cols)
					o[row], o[row+1], o[row+2], o[row+3] = d0, d1, d2, d3
				}
				for ; row < n; row++ {
					o[row] = BF16DotF32(ww[row*cols:(row+1)*cols], x)
				}
			}(start, end)
		}
		wg.Wait()
		return true
	}
	chunk := (rows + nWorkers - 1) / nWorkers
	var wg sync.WaitGroup
	for i := 0; i < nWorkers; i++ {
		start := i * chunk
		end := start + chunk
		if end > rows {
			end = rows
		}
		if start >= end {
			break
		}
		wg.Add(1)
		go func(s, e int) {
			defer wg.Done()
			// Inputs were validated above; the sub-slices cannot fail the
			// per-worker bounds checks, so the bool is intentionally ignored.
			GemvRowsBF16(out[s:e], x, w[s*cols:e*cols], e-s, cols)
		}(start, end)
	}
	wg.Wait()
	return true
}
