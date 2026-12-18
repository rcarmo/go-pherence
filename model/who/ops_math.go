package who

import (
	"fmt"
	"math"
	"sync"

	simd "github.com/rcarmo/go-pherence/backends/simd/runtime"
)

// simdBroadcastTiled computes out = op(full, payload), or op(payload, full) when
// fullIsFirst is false, where payload (length p) tiles the output reps times and
// the full operand has length p*reps. kind: 0=Add, 1=Sub, 2=Mul. Add and Mul are
// commutative so operand order is irrelevant; Sub honours fullIsFirst. Returns
// false for kinds without a SIMD kernel so the caller can fall back. Bit-identical
// to the scalar broadcast loop: these are elementwise ops with no cross-element
// reduction, so SIMD width never changes the result.
func simdBroadcastTiled(out, full, payload []float32, p, reps, kind int, fullIsFirst bool) bool {
	if p <= 0 || reps <= 0 || len(out) != p*reps || len(full) != p*reps || len(payload) < p {
		return false
	}
	pay := payload[:p]
	for m := 0; m < reps; m++ {
		o := out[m*p : (m+1)*p]
		f := full[m*p : (m+1)*p]
		switch kind {
		case 0: // Add
			if !simd.VecAddTo(o, f, pay) {
				return false
			}
		case 2: // Mul
			if !simd.VecMulTo(o, f, pay) {
				return false
			}
		case 1: // Sub (order matters)
			if fullIsFirst {
				if !simd.VecScaleAddTo(o, f, pay, -1) {
					return false
				}
			} else if !simd.VecScaleAddTo(o, pay, f, -1) {
				return false
			}
		default:
			return false
		}
	}
	return true
}

// opBinary implements Add/Sub/Mul/Div (kind 0..3) with a SIMD fast path when
// both operands are float32 of identical shape, and a broadcasting scalar path
// otherwise.
func (ex *executor) opBinary(n *nodeSpec, kind int) error {
	a, err := ex.inAt(n, 0)
	if err != nil {
		return err
	}
	b, err := ex.inAt(n, 1)
	if err != nil {
		return err
	}
	// SIMD fast path: float32, identical shapes.
	if a.kind == 0 && b.kind == 0 && equalDims(a.shape, b.shape) && len(a.f32) > 0 {
		out := make([]float32, len(a.f32))
		switch kind {
		case 0:
			if !simd.VecAddTo(out, a.f32, b.f32) {
				return fmt.Errorf("who: %s VecAddTo failed", n.Name)
			}
		case 1:
			// a - b == a + (-1)*b
			if !simd.VecScaleAddTo(out, a.f32, b.f32, -1) {
				return fmt.Errorf("who: %s VecScaleAddTo failed", n.Name)
			}
		case 2:
			if !simd.VecMulTo(out, a.f32, b.f32) {
				return fmt.Errorf("who: %s VecMulTo failed", n.Name)
			}
		case 3:
			for i := range out {
				out[i] = a.f32[i] / b.f32[i]
			}
		}
		ex.set(n, f32Value(a.shape, out))
		return nil
	}
	// Broadcast-tiling SIMD path: one operand's contiguous payload tiles the
	// broadcast result (e.g. a bias [256] over [1,600,256]). Apply the SIMD kernel
	// per payload chunk instead of materializing the broadcast and running a scalar
	// loop over the full tensor. Bit-identical to the scalar path (elementwise, no
	// reduction), and it skips the broadcast materialization's extra memory traffic.
	if a.kind == 0 && b.kind == 0 && len(a.f32) > 0 && len(b.f32) > 0 && kind <= 2 {
		if shape, err := broadcastPair(a.shape, b.shape); err == nil {
			cnt := prodDims(shape)
			switch {
			case equalDims(a.shape, shape) && len(a.f32) == cnt:
				if reps, ok := tileRepeats(b.shape, shape, cnt, len(b.f32)); ok {
					out := make([]float32, cnt)
					if simdBroadcastTiled(out, a.f32, b.f32, len(b.f32), reps, kind, true) {
						ex.set(n, f32Value(shape, out))
						return nil
					}
				}
			case equalDims(b.shape, shape) && len(b.f32) == cnt:
				if reps, ok := tileRepeats(a.shape, shape, cnt, len(a.f32)); ok {
					out := make([]float32, cnt)
					if simdBroadcastTiled(out, b.f32, a.f32, len(a.f32), reps, kind, false) {
						ex.set(n, f32Value(shape, out))
						return nil
					}
				}
			}
		}
	}
	// Broadcasting scalar path.
	var opF func(x, y float32) float32
	var opI func(x, y int64) int64
	var opB func(x, y bool) bool
	switch kind {
	case 0:
		opF = func(x, y float32) float32 { return x + y }
		opI = func(x, y int64) int64 { return x + y }
		opB = func(x, y bool) bool { return x || y }
	case 1:
		opF = func(x, y float32) float32 { return x - y }
		opI = func(x, y int64) int64 { return x - y }
		opB = func(x, y bool) bool { return x && !y }
	case 2:
		opF = func(x, y float32) float32 { return x * y }
		opI = func(x, y int64) int64 { return x * y }
		opB = func(x, y bool) bool { return x && y }
	case 3:
		opF = func(x, y float32) float32 { return x / y }
		opI = func(x, y int64) int64 { return x / y }
		opB = func(x, y bool) bool { return x && !y }
	}
	res, err := elementwiseBinary(a, b, opF, opI, opB)
	if err != nil {
		return fmt.Errorf("who: %s (%s): %w", n.Name, n.Op, err)
	}
	ex.set(n, res)
	return nil
}

// mmntPlan resolves (and caches) the dispatch plan for a MatMulNT node,
// prepacking the weight when it is large enough to benefit.
func (ex *executor) mmntPlan(n *nodeSpec, wName string, w *value, N, K int) *mmntPlan {
	if p, ok := ex.plans[n.Name]; ok {
		return p
	}
	plan := &mmntPlan{weightName: wName, n: N, k: K}
	if simd.HasSgemmAsm && w.kind == 0 && N >= 256 && K >= 256 && len(w.f32) == N*K {
		if packed, ok := ex.packed[wName]; ok {
			plan.packed = packed
		} else if packed, err := simd.PackSgemmNTWeights(w.f32, N, K, K); err == nil {
			ex.packed[wName] = packed
			plan.packed = packed
		}
	}
	ex.plans[n.Name] = plan
	return plan
}

// opMatMulNT computes out[..., n] = x[..., k] @ W[n, k]^T (the dequantized
// linear layers). It routes through the prepacked parallel NT GEMM when the
// weight is packed and SGEMM assembly is available.
func (ex *executor) opMatMulNT(n *nodeSpec) error {
	x, err := ex.inAt(n, 0)
	if err != nil {
		return err
	}
	w, err := ex.inAt(n, 1)
	if err != nil {
		return err
	}
	K := attrInt(n.Attrs, "K", 0)
	N := attrInt(n.Attrs, "N", 0)
	if K <= 0 || N <= 0 {
		return fmt.Errorf("who: MatMulNT %q missing K/N attrs", n.Name)
	}
	if w.kind != 0 {
		return fmt.Errorf("who: MatMulNT %q weight is not float32", n.Name)
	}
	if len(w.f32) != N*K {
		return fmt.Errorf("who: MatMulNT %q weight len %d != N*K %d", n.Name, len(w.f32), N*K)
	}
	xf, err := x.toF32()
	if err != nil {
		return err
	}
	if len(xf)%K != 0 {
		return fmt.Errorf("who: MatMulNT %q input len %d not divisible by K %d", n.Name, len(xf), K)
	}
	rows := len(xf) / K
	out := make([]float32, rows*N)
	clear(out) // NT GEMM kernels accumulate, so start from zero.
	plan := ex.mmntPlan(n, n.Inputs[1], w, N, K)
	var ok bool
	if plan.packed != nil {
		ok = simd.SgemmNTPrepackedParallelTo(out, xf, w.f32, plan.packed, rows, N, K, 1, K, K, N)
	} else {
		ok = simd.SgemmNTTo(out, xf, w.f32, rows, N, K, 1, K, K, N)
	}
	if !ok {
		return fmt.Errorf("who: MatMulNT %q gemm failed (rows=%d N=%d K=%d)", n.Name, rows, N, K)
	}
	outShape := make([]int, len(x.shape))
	copy(outShape, x.shape)
	outShape[len(outShape)-1] = N
	ex.set(n, f32Value(outShape, out))
	return nil
}

// opMatMul computes the standard ONNX MatMul: A[..., M, K] @ B[..., K, N].
// Operands are stored untransposed (the graph transposes explicitly), so this
// is a batched NN matmul. Each batch element's GEMM is routed to the fastest
// kernel for its shape (blocked GEBP / column-parallel / naive), and the batch
// loop itself parallelizes across heads when the work justifies it. All paths
// are bit-identical to the naive kernel.
func (ex *executor) opMatMul(n *nodeSpec) error {
	a, err := ex.inAt(n, 0)
	if err != nil {
		return err
	}
	b, err := ex.inAt(n, 1)
	if err != nil {
		return err
	}
	if a.kind != 0 || b.kind != 0 {
		return fmt.Errorf("who: MatMul %q requires float32 operands", n.Name)
	}
	ra, rb := len(a.shape), len(b.shape)
	if ra < 2 || rb < 2 {
		return fmt.Errorf("who: MatMul %q operands must be rank>=2", n.Name)
	}
	M := a.shape[ra-2]
	K := a.shape[ra-1]
	K2 := b.shape[rb-2]
	N := b.shape[rb-1]
	if K != K2 {
		return fmt.Errorf("who: MatMul %q inner dims %d != %d", n.Name, K, K2)
	}
	aBatch := a.shape[:ra-2]
	bBatch := b.shape[:rb-2]
	batchShape, err := broadcastPair(aBatch, bBatch)
	if err != nil {
		return fmt.Errorf("who: MatMul %q: %w", n.Name, err)
	}
	nb := prodDims(batchShape)
	outShape := make([]int, 0, len(batchShape)+2)
	outShape = append(outShape, batchShape...)
	outShape = append(outShape, M, N)
	out := make([]float32, nb*M*N)
	aStrides := stridesOf(a.shape)
	bStrides := stridesOf(b.shape)
	rankCoord := len(batchShape)
	aBatchStrides := aStrides[:len(aBatch)]
	bBatchStrides := bStrides[:len(bBatch)]
	coord := make([]int, rankCoord)
	strides := stridesOf(batchShape)
	aOffs := make([]int, nb)
	bOffs := make([]int, nb)
	for flat := 0; flat < nb; flat++ {
		decompose(flat, batchShape, strides, coord)
		aOffs[flat] = batchOffset(coord, rankCoord, aBatch, aBatchStrides)
		bOffs[flat] = batchOffset(coord, rankCoord, bBatch, bBatchStrides)
	}

	// Pick the fastest kernel for each batch element's GEMM. Every path keeps the
	// same per-element ascending-k accumulation order, so the result is
	// bit-identical to the naive simd.MatMul no matter which one runs:
	//   - blocked: 4x16 register-tiled GEBP (arm64), for shapes whose M*K is
	//     large enough that packing B into [k,16] panels amortizes (~2-3.4x);
	//   - column-parallel: a single batch element with a very wide N split across
	//     workers (mask/queries heads, up to ~5.5x);
	//   - naive simd.MatMul otherwise (small shapes stay serial, cheapest).
	useBlocked := N >= 16 && M*K >= whoBlockMinMK
	colPar := nb == 1 && N >= whoColParMinCols && M*N*K >= whoColParMinWork
	var scratch []float32
	if useBlocked && !colPar {
		scratch = make([]float32, nb*K*16)
	}
	gemmElem := func(flat int) error {
		dst := out[flat*M*N : (flat+1)*M*N]
		aa := a.f32[aOffs[flat] : aOffs[flat]+M*K]
		bb := b.f32[bOffs[flat] : bOffs[flat]+K*N]
		if colPar {
			if simd.SgemmNNParallelTo(dst, aa, bb, M, N, K, 1, K, N, N) {
				return nil
			}
		} else if useBlocked {
			if simd.SgemmNNBlockedTo(dst, aa, bb, scratch[flat*K*16:(flat+1)*K*16], M, N, K, K, N, N) {
				return nil
			}
		}
		if !simd.MatMul(dst, aa, bb, M, N, K, false, false) {
			return fmt.Errorf("who: MatMul %q element gemm failed (M=%d N=%d K=%d)", n.Name, M, N, K)
		}
		return nil
	}

	// Batch elements write disjoint output slices and share no operands, so the
	// batch loop parallelizes bit-identically; gate on total work so small heads
	// (50x50 decoder self-attn) stay serial and avoid goroutine overhead.
	if nb >= 2 && nb*M*N*K >= whoBatchParMinWork {
		var mu sync.Mutex
		var firstErr error
		parallelChunks(nb, 1, func(lo, hi int) {
			for flat := lo; flat < hi; flat++ {
				if err := gemmElem(flat); err != nil {
					mu.Lock()
					if firstErr == nil {
						firstErr = err
					}
					mu.Unlock()
				}
			}
		})
		if firstErr != nil {
			return firstErr
		}
	} else {
		for flat := 0; flat < nb; flat++ {
			if err := gemmElem(flat); err != nil {
				return err
			}
		}
	}
	ex.set(n, f32Value(outShape, out))
	return nil
}

// batchOffset maps a broadcasted batch coordinate to a flat offset in the
// source tensor. Batch dims of size 1 broadcast (coordinate forced to 0).
// batchStrides are the full tensor's strides for the batch dims.
func batchOffset(coord []int, rankCoord int, batchShape []int, batchStrides []int) int {
	br := len(batchShape)
	off := 0
	for i := 0; i < br; i++ {
		c := coord[rankCoord-br+i]
		if batchShape[i] == 1 {
			c = 0
		}
		off += c * batchStrides[i]
	}
	return off
}

// opLayerNorm normalizes over the last axis (axis attribute must be -1).
func (ex *executor) opLayerNorm(n *nodeSpec) error {
	x, err := ex.inAt(n, 0)
	if err != nil {
		return err
	}
	gammaV, err := ex.in(n, 1)
	if err != nil {
		return err
	}
	betaV, err := ex.in(n, 2)
	if err != nil {
		return err
	}
	axis := attrInt(n.Attrs, "axis", -1)
	if axis != -1 && axis != len(x.shape)-1 {
		return fmt.Errorf("who: LayerNormalization %q axis %d unsupported (only last axis)", n.Name, axis)
	}
	eps := float32(attrFloat(n.Attrs, "epsilon", 1e-5))
	if x.kind != 0 {
		return fmt.Errorf("who: LayerNormalization %q requires float32 input", n.Name)
	}
	cols := x.shape[len(x.shape)-1]
	rows := x.numel() / cols
	out := make([]float32, len(x.f32))
	var gamma, beta []float32
	if gammaV != nil {
		gamma, err = gammaV.toF32()
		if err != nil {
			return err
		}
	}
	if betaV != nil {
		beta, err = betaV.toF32()
		if err != nil {
			return err
		}
	}
	if !simd.LayerNormLastAxisTo(out, x.f32, rows, cols, gamma, beta, eps) {
		return fmt.Errorf("who: LayerNormalization %q kernel failed (rows=%d cols=%d)", n.Name, rows, cols)
	}
	ex.set(n, f32Value(x.shape, out))
	return nil
}

// opSoftmax normalizes over the last axis (axis attribute must be -1).
func (ex *executor) opSoftmax(n *nodeSpec) error {
	x, err := ex.inAt(n, 0)
	if err != nil {
		return err
	}
	axis := attrInt(n.Attrs, "axis", -1)
	if axis != -1 && axis != len(x.shape)-1 {
		return fmt.Errorf("who: Softmax %q axis %d unsupported (only last axis)", n.Name, axis)
	}
	if x.kind != 0 {
		return fmt.Errorf("who: Softmax %q requires float32 input", n.Name)
	}
	cols := x.shape[len(x.shape)-1]
	rows := x.numel() / cols
	out := make([]float32, len(x.f32))
	copy(out, x.f32)
	// SIMD exp kernel per row: the scalar SoftmaxLastAxisTo path spends most of
	// its time in math.Exp. Not bitwise identical, but Who's oracle is the Node
	// SDK (turn timings, ~0.1 s tolerance), not bit-parity; parity is re-checked
	// against the SDK after this change.
	if !simd.SoftmaxRowsSIMDInPlace(out, rows, cols) {
		return fmt.Errorf("who: Softmax %q kernel failed (rows=%d cols=%d)", n.Name, rows, cols)
	}
	ex.set(n, f32Value(x.shape, out))
	return nil
}

// opRelu computes max(0, x).
func (ex *executor) opRelu(n *nodeSpec) error {
	return ex.opUnaryF32(n, "Relu", func(x float32) float32 {
		if x > 0 {
			return x
		}
		return 0
	})
}

// opSigmoid computes 1/(1+exp(-x)) using the NEON exp kernel.
func (ex *executor) opSigmoid(n *nodeSpec) error {
	x, err := ex.inAt(n, 0)
	if err != nil {
		return err
	}
	if x.kind != 0 {
		return fmt.Errorf("who: Sigmoid %q requires float32 input", n.Name)
	}
	neg := make([]float32, len(x.f32))
	for i, v := range x.f32 {
		neg[i] = -v
	}
	e := make([]float32, len(neg))
	if !simd.ExpF32To(e, neg) {
		// scalar fallback
		for i, v := range neg {
			e[i] = float32(math.Exp(float64(v)))
		}
	}
	out := make([]float32, len(e))
	for i := range out {
		out[i] = float32(1.0) / (float32(1.0) + e[i])
	}
	ex.set(n, f32Value(x.shape, out))
	return nil
}

// opErf computes the error function.
func (ex *executor) opErf(n *nodeSpec) error {
	return ex.opUnaryF32(n, "Erf", func(x float32) float32 {
		return float32(math.Erf(float64(x)))
	})
}

// opSqrt computes the square root.
func (ex *executor) opSqrt(n *nodeSpec) error {
	return ex.opUnaryF32(n, "Sqrt", func(x float32) float32 {
		return float32(math.Sqrt(float64(x)))
	})
}

// opSign computes the sign of x (-1, 0, or 1).
func (ex *executor) opSign(n *nodeSpec) error {
	return ex.opUnaryF32(n, "Sign", func(x float32) float32 {
		switch {
		case x > 0:
			return 1
		case x < 0:
			return -1
		default:
			return 0
		}
	})
}

// opUnaryF32 applies a scalar float32 function elementwise.
func (ex *executor) opUnaryF32(n *nodeSpec, op string, fn func(float32) float32) error {
	x, err := ex.inAt(n, 0)
	if err != nil {
		return err
	}
	if x.kind != 0 {
		return fmt.Errorf("who: %s %q requires float32 input", op, n.Name)
	}
	out := make([]float32, len(x.f32))
	for i, v := range x.f32 {
		out[i] = fn(v)
	}
	ex.set(n, f32Value(x.shape, out))
	return nil
}

// opMod computes the elementwise remainder (sign of the dividend, matching
// ONNX and Go's %). Supports int64 and float32.
func (ex *executor) opMod(n *nodeSpec) error {
	a, err := ex.inAt(n, 0)
	if err != nil {
		return err
	}
	b, err := ex.inAt(n, 1)
	if err != nil {
		return err
	}
	switch a.kind {
	case 1:
		res, err := elementwiseBinary(a, b,
			nil,
			func(x, y int64) int64 {
				if y == 0 {
					return 0
				}
				return x % y
			},
			nil)
		if err != nil {
			return err
		}
		ex.set(n, res)
	case 0:
		res, err := elementwiseBinary(a, b,
			func(x, y float32) float32 {
				return float32(math.Mod(float64(x), float64(y)))
			},
			nil, nil)
		if err != nil {
			return err
		}
		ex.set(n, res)
	default:
		return fmt.Errorf("who: Mod %q unsupported kind %d", n.Name, a.kind)
	}
	return nil
}

// opClip clamps x to [min, max]. Inputs: [data, min, max]; min/max optional.
func (ex *executor) opClip(n *nodeSpec) error {
	x, err := ex.inAt(n, 0)
	if err != nil {
		return err
	}
	minV, err := ex.in(n, 1)
	if err != nil {
		return err
	}
	maxV, err := ex.in(n, 2)
	if err != nil {
		return err
	}
	if x.kind != 0 {
		return fmt.Errorf("who: Clip %q requires float32 input", n.Name)
	}
	lo := float32(math.Inf(-1))
	hi := float32(math.Inf(1))
	if minV != nil {
		mf, err := minV.toF32()
		if err != nil {
			return err
		}
		lo = broadcastScalar(mf)
	}
	if maxV != nil {
		mf, err := maxV.toF32()
		if err != nil {
			return err
		}
		hi = broadcastScalar(mf)
	}
	out := make([]float32, len(x.f32))
	for i, v := range x.f32 {
		if v < lo {
			v = lo
		}
		if v > hi {
			v = hi
		}
		out[i] = v
	}
	ex.set(n, f32Value(x.shape, out))
	return nil
}

func broadcastScalar(f []float32) float32 {
	if len(f) == 0 {
		return float32(math.Inf(-1))
	}
	return f[0]
}

// opEqual computes elementwise equality, producing a bool tensor.
func (ex *executor) opEqual(n *nodeSpec) error {
	a, err := ex.inAt(n, 0)
	if err != nil {
		return err
	}
	b, err := ex.inAt(n, 1)
	if err != nil {
		return err
	}
	shape, err := broadcastPair(a.shape, b.shape)
	if err != nil {
		return err
	}
	total := prodDims(shape)
	switch a.kind {
	case 0:
		af, err := broadcastF32(a, shape)
		if err != nil {
			return err
		}
		bf, err := broadcastF32(b, shape)
		if err != nil {
			return err
		}
		out := make([]bool, total)
		for i := range out {
			out[i] = af[i] == bf[i]
		}
		ex.set(n, boolValue(shape, out))
	case 1:
		ai, err := broadcastI64(a, shape)
		if err != nil {
			return err
		}
		bi, err := broadcastI64(b, shape)
		if err != nil {
			return err
		}
		out := make([]bool, total)
		for i := range out {
			out[i] = ai[i] == bi[i]
		}
		ex.set(n, boolValue(shape, out))
	default:
		return fmt.Errorf("who: Equal %q unsupported kind %d", n.Name, a.kind)
	}
	return nil
}

// opWhere selects from X or Y by a boolean condition: out = cond ? X : Y.
func (ex *executor) opWhere(n *nodeSpec) error {
	cond, err := ex.inAt(n, 0)
	if err != nil {
		return err
	}
	x, err := ex.inAt(n, 1)
	if err != nil {
		return err
	}
	y, err := ex.inAt(n, 2)
	if err != nil {
		return err
	}
	// Broadcast cond, X, Y to a common shape.
	shape, err := broadcastPair(cond.shape, x.shape)
	if err != nil {
		return err
	}
	shape, err = broadcastPair(shape, y.shape)
	if err != nil {
		return err
	}
	condB, err := broadcastBool(cond, shape)
	if err != nil {
		return err
	}
	total := prodDims(shape)
	// Result dtype follows X (broadcast with Y).
	kind := x.kind
	if kind == 2 {
		kind = y.kind
	}
	switch kind {
	case 0:
		xf, err := broadcastF32(x, shape)
		if err != nil {
			return err
		}
		yf, err := broadcastF32(y, shape)
		if err != nil {
			return err
		}
		out := make([]float32, total)
		for i := range out {
			if condB[i] {
				out[i] = xf[i]
			} else {
				out[i] = yf[i]
			}
		}
		ex.set(n, f32Value(shape, out))
	case 1:
		xi, err := broadcastI64(x, shape)
		if err != nil {
			return err
		}
		yi, err := broadcastI64(y, shape)
		if err != nil {
			return err
		}
		out := make([]int64, total)
		for i := range out {
			if condB[i] {
				out[i] = xi[i]
			} else {
				out[i] = yi[i]
			}
		}
		ex.set(n, i64Value(shape, out))
	default:
		return fmt.Errorf("who: Where %q unsupported kind %d", n.Name, kind)
	}
	return nil
}

// broadcastBool expands a bool value to the target shape.
func broadcastBool(b *value, shape []int) ([]bool, error) {
	bb, err := b.toBool()
	if err != nil {
		return nil, err
	}
	total := prodDims(shape)
	if equalDims(b.shape, shape) {
		return bb, nil
	}
	out := make([]bool, total)
	for i := 0; i < total; i++ {
		off, _, err := broadcastOffset(shape, b.shape, i)
		if err != nil {
			return nil, err
		}
		out[i] = bb[off]
	}
	return out, nil
}

// opReduceMax reduces the max over the axes given by input[1], honoring the
// keepdims attribute.
func (ex *executor) opReduceMax(n *nodeSpec) error {
	x, err := ex.inAt(n, 0)
	if err != nil {
		return err
	}
	axesV, err := ex.in(n, 1)
	if err != nil {
		return err
	}
	keepDims := attrInt(n.Attrs, "keepdims", 1) == 1
	rank := len(x.shape)
	reduceAxes := map[int]bool{}
	if axesV != nil {
		ax, err := int64Input(axesV, "axes")
		if err != nil {
			return err
		}
		for _, a := range ax {
			ai := int(a)
			if ai < 0 {
				ai += rank
			}
			reduceAxes[ai] = true
		}
	} else {
		for i := 0; i < rank; i++ {
			reduceAxes[i] = true
		}
	}
	// Output shape and a per-input-dim output-stride map. With keepdims the
	// output keeps the input rank (reduced dims become 1); otherwise reduced
	// dims are dropped and the kept dims are renumbered.
	outShape := make([]int, 0, rank)
	for i := 0; i < rank; i++ {
		if reduceAxes[i] {
			if keepDims {
				outShape = append(outShape, 1)
			}
		} else {
			outShape = append(outShape, x.shape[i])
		}
	}
	total := prodDims(outShape)
	outStrides := stridesOf(outShape)
	inStrides := stridesOf(x.shape)
	// outStrideForDim[i] is the output-flat contribution of input dim i (0 when
	// that dim is reduced).
	outStrideForDim := make([]int, rank)
	if keepDims {
		for i := 0; i < rank; i++ {
			if !reduceAxes[i] {
				outStrideForDim[i] = outStrides[i]
			}
		}
	} else {
		k := 0
		for i := 0; i < rank; i++ {
			if !reduceAxes[i] {
				outStrideForDim[i] = outStrides[k]
				k++
			}
		}
	}
	inTotal := x.numel()
	coord := make([]int, rank)
	switch x.kind {
	case 0:
		out := make([]float32, total)
		for i := range out {
			out[i] = float32(math.Inf(-1))
		}
		for flat := 0; flat < inTotal; flat++ {
			decompose(flat, x.shape, inStrides, coord)
			outFlat := 0
			for i := 0; i < rank; i++ {
				outFlat += coord[i] * outStrideForDim[i]
			}
			if v := x.f32[flat]; v > out[outFlat] {
				out[outFlat] = v
			}
		}
		ex.set(n, f32Value(outShape, out))
	case 1:
		out := make([]int64, total)
		for i := range out {
			out[i] = math.MinInt64
		}
		for flat := 0; flat < inTotal; flat++ {
			decompose(flat, x.shape, inStrides, coord)
			outFlat := 0
			for i := 0; i < rank; i++ {
				outFlat += coord[i] * outStrideForDim[i]
			}
			if v := x.i64[flat]; v > out[outFlat] {
				out[outFlat] = v
			}
		}
		ex.set(n, i64Value(outShape, out))
	default:
		return fmt.Errorf("who: ReduceMax %q unsupported kind %d", n.Name, x.kind)
	}
	return nil
}
