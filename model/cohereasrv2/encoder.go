package cohereasrv2

import (
	"fmt"
	"math"
	"runtime"
	"sync"

	simd "github.com/rcarmo/go-pherence/backends/simd/runtime"
)

// rmsEps is the pinned RMSNorm epsilon (config rms_norm_eps = 2^-32).
const rmsEps = 2.44140625e-10

// encoderScratch holds the reusable buffers for one encode call.
type encoderScratch struct {
	sub1   []float32 // [t1][64][256] at most
	sub2   []float32 // [t2][32][256] at most
	x      []float32 // [t][EncHidden]
	z      []float32
	u      []float32 // [t][EncInter]
	v      []float32
	q      []float32 // [rows][8*dim]
	k      []float32
	val    []float32
	att    []float32 // [rows][8*dim]
	scores []float32 // [8][rows*keys] per-head windows
	// packedK holds the per-head packed B panels for the attention QK^T
	// GEMM: [8][floor(keys/16)*dim*16]. Q and K are activations, so the
	// panels are repacked per call rather than at load time.
	packedK []float32
	// siluScratch backs the exp(-x) temporary in SiLUMulExpTo.
	siluScratch []float32
	// wF/wP are the per-call materialization scratch for BF16 encoder weights:
	// wF holds the BF16->F32 widening of the current matrix, wP its prepacked
	// panels. Sized for the largest encoder matrix (encI*encH) and reused across
	// every layer GEMM in an encode (GEMMs run sequentially, so no locking).
	wF, wP []float32
	// ropeT points at the model's encoder rotary table (nil disables RoPE).
	ropeT []float32
}

func (sc *encoderScratch) ensure(m *Model, frames, t int) {
	need := func(p *[]float32, n int) {
		if cap(*p) < n {
			*p = make([]float32, n)
		} else {
			*p = (*p)[:n]
		}
	}
	t1 := (frames + 1) / 2
	t2 := (t1 + 1) / 2
	need(&sc.sub1, t1*64*256)
	need(&sc.sub2, t2*32*256)
	need(&sc.x, t*m.encH)
	need(&sc.z, t*m.encH)
	need(&sc.u, t*m.encI)
	need(&sc.v, t*m.encI)
	need(&sc.q, t*m.encH)
	need(&sc.k, t*m.encH)
	need(&sc.val, t*m.encH)
	need(&sc.att, t*m.encH)
	if cap(sc.scores) < 8*t*t {
		sc.scores = make([]float32, 8*t*t)
	} else {
		sc.scores = sc.scores[:8*t*t]
	}
	need(&sc.packedK, 8*((t/16)*m.encD*16))
	need(&sc.siluScratch, t*m.encI)
	need(&sc.wF, m.encI*m.encH)
	need(&sc.wP, m.encI*m.encH)
}

// encodeTaps carries the auxiliary-head inputs captured during the encoder
// pass for timed (timestamp) inference.
type encodeTaps struct {
	ctcScores   []float32 // [steps][BlankID+1], captured after the alignment config's word-timestamp layer
	boundary    []float32 // [frames][2], captured after the alignment config's word-boundary layer
	steps       int
	boundarySet bool

	// captureHidden, when set, records encoder checkpoints for parity tests.
	captureHidden bool
	sub           []float32 // [steps][encH], subsampler output
	hs9           []float32 // [steps][encH], after the word-timestamp layer
	hs25          []float32 // [steps][encH], after the word-boundary layer
	lastPreNorm   []float32 // [steps][encH], after all layers, before final norm
	lastPostNorm  []float32 // [steps][encH], after final norm
}

// session is one completed encode: the projected encoder output plus the
// per-decoder-layer cross-attention keys and values.
type session struct {
	m         *Model
	t         int
	projected []float32   // [t][DecHidden]
	audioKey  [][]float32 // [ndec][8][t][128] head-major, head-normed
	audioVal  [][]float32 // [ndec][8][t][128] head-major
}

// encodeAudio runs the pre-encode conv stack, all encoder layers, and the
// bridge projection. When taps != nil the CTC scores (after the alignment
// config's word-timestamp layer) and the word-boundary logits (after its
// word-boundary layer) are captured for alignment.
func (m *Model) encodeAudio(mel []float32, frames int, taps *encodeTaps) (*session, error) {
	if frames <= 0 {
		return nil, fmt.Errorf("cohereasrv2: empty mel input")
	}
	t := (frames + 1) / 2
	t = (t + 1) / 2
	t = (t + 1) / 2
	if t <= 0 {
		return nil, fmt.Errorf("cohereasrv2: input too short for subsampling")
	}
	sc := &encoderScratch{}
	sc.ensure(m, frames, t)
	sc.ropeT = m.ropeEnc
	ctcLayer := m.Config.Alignment.WordTimestampLayer
	boundaryLayer := m.Config.Alignment.WordBoundaryLayer
	steps := m.subsample(mel, frames, sc)
	if taps != nil {
		taps.steps = steps
		if taps.captureHidden {
			taps.sub = make([]float32, steps*m.encH)
			copy(taps.sub, sc.x[:steps*m.encH])
		}
	}
	for i := range m.enc {
		m.enc[i].run(m, sc, steps)
		if taps != nil && taps.captureHidden && i == ctcLayer {
			taps.hs9 = make([]float32, steps*m.encH)
			copy(taps.hs9, sc.x[:steps*m.encH])
		}
		if taps != nil && i == ctcLayer {
			if err := m.captureCTC(sc.x, steps, taps); err != nil {
				return nil, err
			}
		}
		if taps != nil && taps.captureHidden && i == boundaryLayer {
			taps.hs25 = make([]float32, steps*m.encH)
			copy(taps.hs25, sc.x[:steps*m.encH])
		}
		if taps != nil && i == boundaryLayer {
			m.captureBoundary(mel, frames, sc.x, steps, taps)
		}
	}
	if taps != nil && taps.captureHidden {
		taps.lastPreNorm = make([]float32, steps*m.encH)
		copy(taps.lastPreNorm, sc.x[:steps*m.encH])
	}
	s := &session{m: m, t: steps}
	s.projected = make([]float32, steps*DecHidden)
	rmsNormRows(sc.z[:steps*m.encH], sc.x[:steps*m.encH], m.encNorm, steps, m.encH, rmsEps)
	if taps != nil && taps.captureHidden {
		taps.lastPostNorm = make([]float32, steps*m.encH)
		copy(taps.lastPostNorm, sc.z[:steps*m.encH])
	}
	gemmRowsP(s.projected, sc.z[:steps*m.encH], m.bridge, m.bridgeP, steps, DecHidden, m.encH)
	// Cross-attention keys and values do not change during generation. They
	// are stored head-major [8][steps][128] so each decoder cross-attn head
	// streams one contiguous block per token; the row-major layout reads 512B
	// out of every 4KB and collapses to ~1.5 GB/s once the session leaves L2
	// (see attend and TestZZAttLayoutBench).
	s.audioKey = make([][]float32, len(m.dec))
	s.audioVal = make([][]float32, len(m.dec))
	for i := range m.dec {
		l := &m.dec[i]
		ak := make([]float32, steps*DecHidden)
		av := make([]float32, steps*DecHidden)
		gemmRowsP(ak, s.projected, l.crossKW, l.crossKP, steps, DecHidden, DecHidden)
		gemmRowsP(av, s.projected, l.crossVW, l.crossVP, steps, DecHidden, DecHidden)
		headNormRows(ak, l.crossKN, steps, 128, 8, 0, nil)
		akHM := make([]float32, steps*DecHidden)
		avHM := make([]float32, steps*DecHidden)
		transposeHeadMajor(akHM, ak, steps)
		transposeHeadMajor(avHM, av, steps)
		s.audioKey[i], s.audioVal[i] = akHM, avHM
	}
	return s, nil
}

// transposeHeadMajor rearranges a row-major [rows][8*128] tensor into
// head-major [8][rows][128]: dst[g*rows*128+r*128+d] = src[r*1024+g*128+d].
// Values are only moved, never transformed.
func transposeHeadMajor(dst, src []float32, rows int) {
	const dim = 128
	for g := 0; g < 8; g++ {
		dblock := dst[g*rows*dim : (g+1)*rows*dim]
		for r := 0; r < rows; r++ {
			copy(dblock[r*dim:(r+1)*dim], src[r*8*dim+g*dim:r*8*dim+(g+1)*dim])
		}
	}
}

// captureCTC computes the auxiliary CTC scores from the word-timestamp
// layer's encoder output.
func (m *Model) captureCTC(x []float32, t int, taps *encodeTaps) error {
	if m.timing == nil {
		return fmt.Errorf("cohereasrv2: timing heads requested but not loaded")
	}
	out := make([]float32, t*(BlankID+1))
	gemmRowsP(out, x[:t*m.encH], m.timing.ctcW, m.timing.ctcP, t, BlankID+1, m.encH)
	for i := 0; i < t; i++ {
		row := out[i*(BlankID+1) : (i+1)*(BlankID+1)]
		for j := range row {
			row[j] += m.timing.ctcBias[j]
		}
	}
	taps.ctcScores = out
	return nil
}

// captureBoundary computes the word-boundary logits from the word-boundary
// layer's encoder output and the raw log-mel matrix.
func (m *Model) captureBoundary(mel []float32, frames int, x []float32, t int, taps *encodeTaps) {
	tw := m.timing
	if tw == nil {
		return
	}
	z := make([]float32, t*WordWidth)
	gemmRowsP(z, x[:t*m.encH], tw.encW, tw.encWP, t, WordWidth, m.encH)

	sub := windowRows(mel, frames, MelBands, 1)
	hidden := make([]float32, frames*WordWidth)
	gemmRowsP(hidden, sub, tw.melW, tw.melP, frames, WordWidth, MelBands*5)
	for i := range hidden {
		hidden[i] += z[(i/2048)*WordWidth+i%WordWidth] + tw.sub[i%2048]
	}
	u := make([]float32, frames*WordWidth)
	v := make([]float32, frames*WordWidth)
	for bi := 0; bi < 4; bi++ {
		groupNormRows(u, hidden, tw.blocks[bi].normW, tw.blocks[bi].normB, frames*WordWidth, WordWidth)
		sub := windowRows(u, frames, WordWidth, 1<<uint(bi))
		gemmRowsP(v, sub, tw.blocks[bi].convW, tw.blocks[bi].convP, frames, WordWidth, WordWidth*5)
		for i := range v {
			v[i] += tw.blocks[bi].convB[i%WordWidth]
			v[i] = geluF32(v[i])
		}
		gemmRowsP(u, v, tw.blocks[bi].pwW, tw.blocks[bi].pwP, frames, WordWidth, WordWidth)
		for i := range hidden {
			hidden[i] += u[i] + tw.blocks[bi].pwB[i%WordWidth]
		}
	}
	out := make([]float32, frames*2)
	gemmRows(out, hidden, tw.classW, frames, 2, WordWidth)
	for i := 0; i < frames; i++ {
		out[i*2] += tw.classB[0]
		out[i*2+1] += tw.classB[1]
	}
	taps.boundary = out
	taps.boundarySet = true
}

// subsample runs the three stride-2 conv stages (the last two separable),
// restores the checkpoint's channel-major frame order and projects 4096→encH.
// Returns the encoder step count.
func (m *Model) subsample(mel []float32, frames int, sc *encoderScratch) int {
	freq := MelBands
	t := frames
	for step := 0; step < 3; step++ {
		var kern, bias []float32
		r := 1
		var dst, src []float32
		switch step {
		case 0:
			kern, bias = m.pre.conv0W, m.pre.conv0B
			dst, src = sc.sub1, mel
		case 1:
			kern, bias, r = m.pre.conv2W, m.pre.conv2B, 256
			dst, src = sc.sub2, sc.sub1[:t*freq*256]
		default:
			kern, bias, r = m.pre.conv5W, m.pre.conv5B, 256
			dst, src = sc.sub2, sc.sub1[:t*freq*256]
		}
		conv2d(dst, src, t, freq, r, kern, bias)
		if step > 0 {
			var pwW, pwB, pwP []float32
			if step == 1 {
				pwW, pwB, pwP = m.pre.conv3W, m.pre.conv3B, m.pre.conv3P
			} else {
				pwW, pwB, pwP = m.pre.conv6W, m.pre.conv6B, m.pre.conv6P
			}
			rows := ((t + 1) / 2) * (freq / 2)
			pointwise(sc.sub1[:rows*256], dst[:rows*256], rows, 256, pwW, pwB, pwP, true)
		}
		t = (t + 1) / 2
		freq /= 2
	}
	// TRANSPOSE [t][16][256] → [t][256][16] channel-major, then project.
	x := sc.x[:t*m.encH]
	tr := sc.sub2[:t*4096]
	for i := 0; i < t*4096; i++ {
		tr[i] = sc.sub1[(i/4096)*4096+(i%16)*256+(i/16)%256]
	}
	gemmRowsP(x, tr, m.pre.outW, m.pre.outP, t, m.encH, 4096)
	for i := 0; i < t*m.encH; i++ {
		x[i] += m.pre.outB[i%m.encH]
	}
	return t
}

// conv2d applies the SUBSAMPLE op: a stride-2 kernel-3 2D convolution over a
// [tIn][freqIn][r] input producing a [tOut][freqIn/2][256] channel-last
// output (tOut = ceil(tIn/2)). Out-of-range taps are skipped. When r == 1
// (the single-channel mel input) the output is SiLU-activated; the separable
// stages (r == 256) leave activation to the following pointwise+bias+SiLU.
// Kernel layout is [256][1][3][3] flattened as ch*9+u*3+v.
func conv2d(dst, src []float32, tIn, freqIn, r int, kern, bias []float32) {
	freqOut := freqIn / 2
	tOut := (tIn + 1) / 2
	// Nested t/f/ch loops with incremental indexing: the flat-i form needed
	// two variable-divisor div/mods per output element (~16M elements per
	// 10 s audio); the loop-carried base removes them. Per-element arithmetic
	// and accumulation order are unchanged, so results are bit-identical.
	// The t dimension is independent (each output row reads src, writes dst
	// once), so it is split across workers — bit-identical at any worker count.
	parallelRows(tOut, 4, func(t0, t1 int) {
		for t := t0; t < t1; t++ {
			t2 := t * 2
			for f := 0; f < freqOut; f++ {
				base := (t*freqOut + f) * 256
				f2 := f * 2
				for ch := 0; ch < 256; ch++ {
					s := bias[ch]
					for u := 0; u < 3; u++ {
						h := t2 + u - 1
						if h < 0 || h >= tIn {
							continue
						}
						rowBase := h * freqIn
						for v := 0; v < 3; v++ {
							w := f2 + v - 1
							if w < 0 || w >= freqIn {
								continue
							}
							sc := 0
							if r != 1 {
								sc = ch
							}
							s += src[(rowBase+w)*r+sc] * kern[ch*9+u*3+v]
						}
					}
					dst[base+ch] = s
				}
			}
		}
	})
	if r == 1 {
		// conv0 SiLU epilogue: was a per-element scalar f64 exp inside the
		// conv loop; now a chunked SIMD pass over the finished rows.
		siluInPlace(dst[:tOut*freqOut*256])
	}
}

// pointwise applies a 1×1 conv (matrix [outC][inC]) with bias and optional
// SiLU on time-major [t][channels] rows. packed carries the prepacked panels
// for kern (may be nil).
func pointwise(dst, src []float32, t, channels int, kern, bias, packed []float32, act bool) {
	gemmRowsP(dst[:t*channels], src[:t*channels], kern, packed, t, channels, channels)
	if act {
		// Bias via whole-row tiling (VecAdd, bit-identical FADD), then the
		// chunked SIMD SiLU pass — replaces the per-element f64 exp loop.
		addBiasInPlace(dst[:t*channels], bias)
		siluInPlace(dst[:t*channels])
	} else {
		for i := 0; i < t*channels; i++ {
			dst[i] += bias[i%channels]
		}
	}
}

func (l encLayer) run(m *Model, sc *encoderScratch, t int) {
	w := m.encH
	// FF1
	rmsNormRows(sc.z[:t*w], sc.x[:t*w], l.ff1.norm, t, w, rmsEps)
	gemmRowsPBf16(sc.u[:t*m.encI], sc.z[:t*w], l.ff1.gateW, sc, t, m.encI, w)
	gemmRowsPBf16(sc.v[:t*m.encI], sc.z[:t*w], l.ff1.upW, sc, t, m.encI, w)
	addBiasInPlace(sc.u[:t*m.encI], l.ff1.gateB)
	addBiasInPlace(sc.v[:t*m.encI], l.ff1.upB)
	siluGateInPlace(sc.u[:t*m.encI], sc.v[:t*m.encI], sc.siluScratch[:t*m.encI], t, m.encI)
	gemmRowsPBf16(sc.z[:t*w], sc.u[:t*m.encI], l.ff1.downW, sc, t, w, m.encI)
	scaleResidualAdd(sc.x[:t*w], sc.z[:t*w], l.ff1.downB, t, w, 0.5)
	// Self-attention (encoder: 8 heads, no cache, no mask).
	rmsNormRows(sc.z[:t*w], sc.x[:t*w], l.self.norm, t, w, rmsEps)
	gemmRowsPBf16(sc.q[:t*w], sc.z[:t*w], l.self.qW, sc, t, w, w)
	gemmRowsPBf16(sc.k[:t*w], sc.z[:t*w], l.self.kW, sc, t, w, w)
	gemmRowsPBf16(sc.val[:t*w], sc.z[:t*w], l.self.vW, sc, t, w, w)
	headNormRows(sc.q[:t*w], l.self.qN, t, m.encD, EncHeads, 0, sc.ropeT)
	headNormRows(sc.k[:t*w], l.self.kN, t, m.encD, EncHeads, 0, sc.ropeT)
	attend(sc.att[:t*w], sc.q[:t*w], sc.k[:t*w], sc.val[:t*w], t, t, m.encD, 8, false, sc.scores, sc.packedK)
	gemmRowsPBf16(sc.z[:t*w], sc.att[:t*w], l.self.outW, sc, t, w, w)
	biasResidualAdd(sc.x[:t*w], sc.z[:t*w], l.self.outB, t, w)
	// Conv module.
	rmsNormRows(sc.z[:t*w], sc.x[:t*w], l.normConv, t, w, rmsEps)
	gemmRowsPBf16(sc.u[:t*2*w], sc.z[:t*w], l.pw1W, sc, t, 2*w, w)
	gluInto(sc.v[:t*w], sc.u[:t*2*w], l.pw1B, sc.siluScratch[:t*w], t, w)
	depthwiseSilu(sc.u[:t*w], sc.v[:t*w], l.dwW, l.dwB, sc.siluScratch[:t*w], t, w)
	gemmRowsPBf16(sc.z[:t*w], sc.u[:t*w], l.pw2W, sc, t, w, w)
	biasResidualAdd(sc.x[:t*w], sc.z[:t*w], l.pw2B, t, w)
	// FF2
	rmsNormRows(sc.z[:t*w], sc.x[:t*w], l.ff2.norm, t, w, rmsEps)
	gemmRowsPBf16(sc.u[:t*m.encI], sc.z[:t*w], l.ff2.gateW, sc, t, m.encI, w)
	gemmRowsPBf16(sc.v[:t*m.encI], sc.z[:t*w], l.ff2.upW, sc, t, m.encI, w)
	addBiasInPlace(sc.u[:t*m.encI], l.ff2.gateB)
	addBiasInPlace(sc.v[:t*m.encI], l.ff2.upB)
	siluGateInPlace(sc.u[:t*m.encI], sc.v[:t*m.encI], sc.siluScratch[:t*m.encI], t, m.encI)
	gemmRowsPBf16(sc.z[:t*w], sc.u[:t*m.encI], l.ff2.downW, sc, t, w, m.encI)
	scaleResidualAdd(sc.x[:t*w], sc.z[:t*w], l.ff2.downB, t, w, 0.5)
}

// rmsNormRows normalises each row: y = x / rms(x) * w (NORM op).
func rmsNormRows(dst, x, w []float32, rows, width int, eps float64) {
	// Rows are independent (each normalizes its own x→dst slice); splitting
	// them is bit-identical. Decode calls this with rows=1, which falls below
	// the parallel threshold and stays serial.
	parallelRows(rows, 16, func(r0, r1 int) {
		for r := r0; r < r1; r++ {
			rmsNormInto(dst[r*width:(r+1)*width], x[r*width:(r+1)*width], w, eps)
		}
	})
}

// rmsNormInto normalizes one row into dst. The runtime kernel is in-place
// and accumulates the sum of squares in float32 — the same accumulation
// class as the C reference's CPU NORM (float s; s += z*z; 1/sqrtf) — and
// applies (x*invRMS)*w, the same op order. When dst is a different buffer
// we stage through it first; the scalar float64 loop below remains the
// fallback for rejected shapes.
func rmsNormInto(dst, x, w []float32, eps float64) {
	n := len(x)
	if n == 0 {
		return
	}
	src := x
	if len(dst) != n || &dst[0] != &x[0] {
		copy(dst, x)
		src = dst
	}
	if simd.RMSNormTo(src, w, float32(eps)) {
		return
	}
	var sum float64
	for _, v := range src {
		sum += float64(v) * float64(v)
	}
	scale := float32(1 / math.Sqrt(sum/float64(n)+eps))
	for i, v := range src {
		dst[i] = v * scale * w[i]
	}
}

// gemmRows computes out[b,rows] = x[b,cols] @ W[rows,cols]^T.
func gemmRows(out, x, w []float32, batch, rows, cols int) {
	if !simd.GemmRowsParallel(out, x, w, batch, rows, cols) {
		scalarGemmRows(out, x, w, batch, rows, cols)
	}
}

// gemmRowsP is gemmRows with an optional prepacked panel layout (see
// pack.go). When p is present and the shape fits the packed parallel kernel,
// that kernel runs; it accumulates into out (beta=1), so out is cleared first
// to preserve gemmRows' overwrite semantics. Any rejection falls back to
// gemmRows, which overwrites every element.
func gemmRowsP(out, x, w, p []float32, batch, rows, cols int) {
	// batch >= 16 (not 64): a short trailing audio segment can have t < 64
	// steps; at batch >= 16 those GEMMs still reach the parallel packed kernel
	// (which partitions N and is bit-exact at any m) instead of falling off to
	// the ~3x slower blocked-FMA path. Smaller batches stay on gemmRows.
	if len(p) > 0 && batch >= 16 && rows >= 256 && cols >= 256 && simd.HasSgemmAsm {
		out = out[:batch*rows]
		clear(out)
		if simd.SgemmNTPrepackedParallelTo(out, x[:batch*cols], w, p, batch, rows, cols, 1, cols, cols, rows) {
			return
		}
	}
	gemmRows(out, x, w, batch, rows, cols)
}

// gemmRowsPBf16 runs a GEMM whose weight matrix is a zero-copy BF16 view into
// the mmap'd checkpoint. It widens the BF16 weights into sc.wF, prepacks them
// into sc.wP, and dispatches to the same packed parallel kernel gemmRowsP uses,
// so results are bit-identical to the F32 path (BF16->F32 widening is lossless
// and the accumulation order is unchanged). The scratch is reused across calls;
// encoder GEMMs run sequentially within an encode, so no locking is needed.
func gemmRowsPBf16(out, x []float32, w []uint16, sc *encoderScratch, batch, rows, cols int) {
	n := rows * cols
	wF := sc.wF[:n]
	// BF16WidenToF32 is the SIMD (NEON bf16WidenToF32Asm) + worker-parallel
	// path; BF16->F32 widening is lossless so this is bit-identical to the
	// scalar BF16ToF32SliceInto, just much faster on large weight matrices.
	simd.BF16WidenToF32(wF, w[:n])
	var wP []float32
	if batch >= 16 && rows >= 256 && cols >= 256 && simd.HasSgemmAsm {
		wP = sc.wP[:n]
		if _, err := simd.PackSgemmNTWeightsInto(wF, rows, cols, cols, wP); err != nil {
			wP = nil
		}
	}
	gemmRowsP(out, x, wF, wP, batch, rows, cols)
}

func scalarGemmRows(out, x, w []float32, batch, rows, cols int) {
	for b := 0; b < batch; b++ {
		xr := x[b*cols : (b+1)*cols]
		or := out[b*rows : (b+1)*rows]
		for r := 0; r < rows; r++ {
			var sum float32
			wr := w[r*cols : (r+1)*cols]
			for c, wc := range wr {
				sum += xr[c] * wc
			}
			or[r] = sum
		}
	}
}

func addBiasInPlace(dst []float32, bias []float32) {
	n := len(bias)
	if n == 0 {
		return
	}
	// Whole-row tiling (the FFN bias case): one vector add per row. VecAdd is
	// a plain FADD, so this is bit-identical to the scalar loop below. Rows
	// are independent, so the tile loop is split across workers.
	if len(dst)%n == 0 {
		rows := len(dst) / n
		parallelRows(rows, 16, func(r0, r1 int) {
			for r := r0; r < r1; r++ {
				off := r * n
				simd.VecAdd(dst[off:off+n], dst[off:off+n], bias)
			}
		})
		return
	}
	for i := range dst {
		dst[i] += bias[i%n]
	}
}

// siluGateInPlace computes u = silu(u) * v (SILU_GATE op). The elementwise
// form maps onto simd.SiLUMulExpTo, which runs the exp stage through the
// bounded SIMD kernel; the scalar loop is the fallback.
func siluGateInPlace(u, v, scratch []float32, rows, width int) {
	n := rows * width
	if n == 0 {
		return
	}
	// Row-chunked parallel SiLU-gate. SiLUMulExpTo is a per-element map over
	// disjoint slices, so chunking is bit-identical and exactly one goroutine
	// writes each chunk. The kernel only rejects an input *before* writing dst,
	// so a rejected chunk leaves its dst untouched and the scalar form
	// recomputes that chunk safely (matching the original whole-buffer
	// fallback's op order).
	parallelRows(rows, 16, func(r0, r1 int) {
		o0, o1 := r0*width, r1*width
		if !simd.SiLUMulExpTo(u[o0:o1], u[o0:o1], v[o0:o1], scratch[o0:o1]) {
			for i := o0; i < o1; i++ {
				u[i] = siluF32(u[i]) * v[i]
			}
		}
	})
}

// scaleResidualAdd computes x += (u + bias) * scale (RESIDUAL op). bias may
// be nil when the layer has no bias.
func scaleResidualAdd(x, u, bias []float32, rows, width int, scale float32) {
	// Rows are independent (x += f(u,bias) per row); splitting is bit-identical.
	// Decode calls this with rows=1 → serial.
	parallelRows(rows, 16, func(r0, r1 int) {
		for r := r0; r < r1; r++ {
			xr := x[r*width : (r+1)*width]
			ur := u[r*width : (r+1)*width]
			if bias == nil {
				for i := range xr {
					xr[i] += ur[i] * scale
				}
				continue
			}
			for i := range xr {
				xr[i] += (ur[i] + bias[i]) * scale
			}
		}
	})
}

// biasResidualAdd computes x += u + bias (RESIDUAL with scale 1).
func biasResidualAdd(x, u, bias []float32, rows, width int) {
	scaleResidualAdd(x, u, bias, rows, width, 1)
}

// gluInto computes dst[r,c] = (u[r,2c] + b[c]) * sigmoid(u[r,2c+C] + b[C+c]).
// The sigmoid stage routes exp through the bounded SIMD kernel (scratch holds
// exp(-(gate+bias))); the division finish and the scalar fallback below match
// the rounding shape of simd.SiLUMulExpTo. dst is only written once the exp
// stage fully succeeds, so the fallback can rerun safely.
func gluInto(dst, u, bias, scratch []float32, rows, width int) {
	n := rows * width
	if n == 0 {
		return
	}
	if len(scratch) >= n {
		// Row-chunked parallel GLU. Each chunk negates its gate into a disjoint
		// scratch range, runs the per-element exp kernel, and finishes; the
		// kernel only rejects *before* writing, so a rejected chunk leaves dst
		// untouched and recomputes that chunk with the scalar form (matching the
		// original whole-buffer fallback). Chunking is bit-identical: exp and the
		// finish are per-element, and one goroutine owns each row.
		parallelRows(rows, 16, func(r0, r1 int) {
			o0 := r0 * width
			sr := scratch[o0 : o0+(r1-r0)*width]
			ok := true
			for r := r0; r < r1 && ok; r++ {
				ur := u[r*2*width : (r+1)*2*width]
				g := sr[(r-r0)*width : (r-r0+1)*width]
				ok = simd.VecAddTo(g, ur[width:2*width], bias[width:]) && simd.VecScaleTo(g, g, -1)
			}
			ok = ok && simd.ExpF32To(sr, sr)
			if ok {
				for r := r0; r < r1; r++ {
					ur := u[r*2*width : (r+1)*2*width]
					dr := dst[r*width : (r+1)*width]
					g := sr[(r-r0)*width : (r-r0+1)*width]
					for c := range dr {
						dr[c] = (ur[c] + bias[c]) / (1 + g[c])
					}
				}
				return
			}
			for r := r0; r < r1; r++ {
				ur := u[r*2*width : (r+1)*2*width]
				dr := dst[r*width : (r+1)*width]
				for c := 0; c < width; c++ {
					dr[c] = (ur[c] + bias[c]) * sigmoidF32(ur[width+c]+bias[width+c])
				}
			}
		})
		return
	}
	for r := 0; r < rows; r++ {
		ur := u[r*2*width : (r+1)*2*width]
		dr := dst[r*width : (r+1)*width]
		for c := 0; c < width; c++ {
			dr[c] = (ur[c] + bias[c]) * sigmoidF32(ur[width+c]+bias[width+c])
		}
	}
}

// depthwiseSilu applies the folded depthwise k9 SAME conv with SiLU on
// time-major [t][width] rows (DEPTH op). The kernel reaches four rows in each
// direction, so dst and src must not alias. The conv+bias stage stays scalar;
// the SiLU stage routes exp through the bounded SIMD kernel when scratch is
// available, falling back to siluF32 otherwise.
func depthwiseSilu(dst, src, kern, bias, scratch []float32, t, width int) {
	n := t * width
	// The SIMD kernel wants the [width][9] checkpoint kernel transposed to
	// tap-major [9][width]. The scratch buffer is idle during the conv stage
	// (the SiLU stage reuses it afterwards), so the transpose lands there.
	convDone := false
	if t >= 9 && len(scratch) >= 9*width {
		kernT := scratch[:9*width]
		for c := 0; c < width; c++ {
			kb := kern[c*9:]
			for j := 0; j < 9; j++ {
				kernT[j*width+c] = kb[j]
			}
		}
		convDone = simd.ConvDW9To(dst[:n], src[:n], kernT, bias, t, width)
	}
	if !convDone {
		for r := 0; r < t; r++ {
			for c := 0; c < width; c++ {
				var s float32
				for j := 0; j < 9; j++ {
					tt := r + j - 4
					if tt < 0 || tt >= t {
						continue
					}
					s += src[tt*width+c] * kern[c*9+j]
				}
				dst[r*width+c] = s + bias[c]
			}
		}
	}
	if n > 0 && len(scratch) >= n {
		sr := scratch[:n]
		d := dst[:n]
		if simd.VecScaleTo(sr, d, -1) && simd.ExpF32To(sr, sr) {
			if simd.SiLUFinishTo(d, sr) {
				return
			}
			for i := range d {
				d[i] = d[i] / (1 + sr[i])
			}
			return
		}
	}
	for i := 0; i < n; i++ {
		dst[i] = siluF32(dst[i])
	}
}

// headNormRows applies per-head RMSNorm (weight shared across heads) with
// optional RoPE at positions pos..pos+rows-1 (HEAD_NORM op). Layout is
// [rows][heads*dim]; rotation pairs are (j, j+dim/2) within each head. When
// ropeT is non-nil the precomputed rotary table is used; nil skips rotation.
func headNormRows(x, w []float32, rows, dim, heads, pos int, ropeT []float32) {
	// Rows are independent (in-place per-row norm+rope on disjoint slices);
	// splitting is bit-identical. Decode calls this with rows=1 → serial.
	parallelRows(rows, 16, func(r0, r1 int) {
		for r := r0; r < r1; r++ {
			base := r * heads * dim
			for h := 0; h < heads; h++ {
				off := base + h*dim
				rmsNormInto(x[off:off+dim], x[off:off+dim], w, rmsEps)
				if ropeT != nil {
					applyRoPEInPlaceTDispatch(x[off:off+dim], ropeT, pos+r, dim)
				}
			}
		}
	})
}

// buildRoPETable precomputes cos/sin pairs for positions 0..maxPos-1 and
// rotation indices 0..headDim/2-1 as [pos][j][2] float32. The arithmetic
// mirrors applyRoPEInPlace exactly (float64 pow/cos/sin narrowed once), so
// tabled rotation is bit-identical to the per-element computation.
func buildRoPETable(maxPos, headDim int) []float32 {
	half := headDim / 2
	t := make([]float32, maxPos*half*2)
	for pos := 0; pos < maxPos; pos++ {
		fpos := float64(pos)
		for j := 0; j < half; j++ {
			freq := math.Pow(10000, -2*float64(j)/float64(headDim))
			t[(pos*half+j)*2] = float32(math.Cos(fpos * freq))
			t[(pos*half+j)*2+1] = float32(math.Sin(fpos * freq))
		}
	}
	return t
}

// applyRoPEInPlaceT rotates x in place using the precomputed table. Positions
// beyond the table fall back to the per-element computation.
func applyRoPEInPlaceT(x, table []float32, pos, dim int) {
	half := dim / 2
	if (pos+1)*half*2 > len(table) {
		applyRoPEInPlace(x, pos, dim)
		return
	}
	base := pos * half * 2
	for j := 0; j < half; j++ {
		c := table[base+j*2]
		s := table[base+j*2+1]
		a := x[j]
		b := x[j+half]
		x[j] = a*c - b*s
		x[j+half] = a*s + b*c
	}
}

func applyRoPEInPlace(x []float32, pos, dim int) {
	half := dim / 2
	fpos := float64(pos)
	for j := 0; j < half; j++ {
		freq := math.Pow(10000, -2*float64(j)/float64(dim))
		c := float32(math.Cos(fpos * freq))
		s := float32(math.Sin(fpos * freq))
		a := x[j]
		b := x[j+half]
		x[j] = a*c - b*s
		x[j+half] = a*s + b*c
	}
}

// attend computes 8-head attention: dst[rows][8*dim] = softmax(q k^T / sqrt(dim)) v.
// q has stride 8*dim; k and v have stride kvheads*dim. The causal mask applies
// only when kvheads == 4 and rows > 1 (decoder self-attention), mirroring the
// reference ATTENTION op exactly.
// attend computes multi-head attention over rows query rows with 8 query
// heads. k and val are either row-major [keys][kvheads*dim] (KV group g's
// block at column g*dim) or, when headMajor, head-major [kvheads][keys][dim]
// (group g's block contiguous at g*keys*dim). Cross-attention passes
// headMajor=true: every decoder token re-streams all layers' K/V, and the
// row-major 512B-per-4KB stride pattern measures ~1.5 GB/s once the session
// leaves L2 while head-major streams ~22 GB/s. Both layouts hold the same
// logical values and the kernels walk keys ascending either way, so results
// are bit-identical.
func attend(dst, q, k, val []float32, rows, keys, dim, kvheads int, headMajor bool, scores []float32, packed []float32) {
	alpha := float32(1 / math.Sqrt(float64(dim)))
	width := dim * 8
	stride := kvheads * dim
	phs := (keys / 16) * dim * 16 // packed B floats per head window
	// Each head is independent: head-local q/k/v slices, head-local dst
	// columns, and its own scores window. Heads run in parallel when the
	// per-head work dwarfs spawn cost and the buffer holds 8 windows;
	// results are bit-identical at any worker count because each head's
	// output is written by exactly one worker with the same kernel sequence.
	attendHead := func(h int) {
		sc := scores[:rows*keys]
		if len(scores) >= 8*rows*keys {
			sc = scores[h*rows*keys : (h+1)*rows*keys]
		}
		g := h * kvheads / 8 // KV head group for this query head
		// Per-layout addressing of element (key j, group g, dim d):
		//   row-major:  j*stride + g*dim + d
		//   head-major: g*keys*dim + j*dim + d
		kBase, vBase := k, val
		rowStride := stride
		off := g * dim
		if headMajor {
			kBase = k[g*keys*dim:]
			vBase = val[g*keys*dim:]
			rowStride = dim
			off = 0
		}
		// scores = q_h @ k_h^T — through the packed GEBP kernel when the
		// caller supplied room for this head's packed B panels.
		var pk []float32
		if phs > 0 && len(packed) >= 8*phs {
			pk = packed[h*phs : (h+1)*phs]
		}
		sgemmNT(sc, q, kBase, rows, keys, dim, alpha, width, rowStride, keys, h*dim, off, pk)
		// causal mask + softmax per row
		for r := 0; r < rows; r++ {
			sr := sc[r*keys : (r+1)*keys]
			if kvheads == 4 && rows > 1 {
				for j := keys - rows + r + 1; j < keys; j++ {
					sr[j] = float32(math.Inf(-1))
				}
			}
			softmaxSliceInPlace(sr)
		}
		// out += scores @ v_h as one NN GEMM per head. The arm64 kernel walks
		// keys ascending with a single VFMLA accumulator per output element —
		// the same fused op order as the scalar loop below (alpha=1.0 scales
		// exactly) — so results are bit-identical. The scalar path remains as
		// the fallback when the kernel rejects the shapes.
		for r := 0; r < rows; r++ {
			or := dst[r*width+h*dim : r*width+h*dim+dim]
			for d := range or {
				or[d] = 0
			}
		}
		if rows > 0 && keys > 0 {
			cEnd := (rows-1)*width + h*dim + dim
			bEnd := off + (keys-1)*rowStride + dim
			if !simd.SgemmNNTo(dst[h*dim:cEnd], sc[:rows*keys], vBase[off:bEnd], rows, dim, keys, 1, keys, rowStride, width) {
				for r := 0; r < rows; r++ {
					sr := sc[r*keys : (r+1)*keys]
					or := dst[r*width+h*dim : r*width+h*dim+dim]
					for j := 0; j < keys; j++ {
						s := sr[j]
						vr := vBase[off+j*rowStride : off+j*rowStride+dim]
						for d := 0; d < dim; d++ {
							or[d] += s * vr[d]
						}
					}
				}
			}
		}
	}
	nWorkers := 1
	// The 1<<13 floor lets single-row (decode) attention — whose per-head
	// work is small enough that the old 1<<20 encoder threshold kept it
	// serial — spread its 8 independent heads across workers. Each head is
	// written by exactly one worker with the same kernel sequence, so the
	// result is bit-identical at any worker count.
	if rows*keys*dim >= 1<<13 && len(scores) >= 8*rows*keys && runtime.GOMAXPROCS(0) > 1 {
		nWorkers = min(8, runtime.GOMAXPROCS(0))
	}
	if nWorkers <= 1 {
		for h := 0; h < 8; h++ {
			attendHead(h)
		}
		return
	}
	var wg sync.WaitGroup
	per := (8 + nWorkers - 1) / nWorkers
	for w := 0; w < nWorkers; w++ {
		lo, hi := w*per, min((w+1)*per, 8)
		if lo >= hi {
			break
		}
		wg.Add(1)
		go func(lo, hi int) {
			defer wg.Done()
			for h := lo; h < hi; h++ {
				attendHead(h)
			}
		}(lo, hi)
	}
	wg.Wait()
}

// sgemmNT computes c[m,n] = alpha * a[m,k] @ b[n,k]^T with row strides.
func sgemmNT(c, a, b []float32, m, n, k int, alpha float32, lda, ldb, ldc int, aOff, bOff int, packed []float32) {
	// The reference GEMM overwrites its output (beta=0), but simd.SgemmNTTo
	// accumulates into c (the arm64 kernel VFMLAs onto the loaded C tile). Our
	// callers reuse their destination buffers (attention scores across heads,
	// logits across decode steps), so zero it first or results pile up.
	clear(c[:m*ldc])
	aEnd := aOff + (m-1)*lda + k
	bEnd := bOff + (n-1)*ldb + k
	as := a[aOff:aEnd]
	bs := b[bOff:bEnd]
	// Large NT GEMMs go through the packed GEBP kernel when the caller
	// supplied room for per-call packed B panels: packing the activation
	// operand costs one O(n*k) pass and buys the 4x16 register-blocked
	// kernel over the blocked-FMA path. SgemmNTPrepackedTo accumulates
	// (beta=1) exactly like SgemmNTTo, so the clear above covers it, and
	// it falls back internally for the M/N tails and unsupported shapes.
	if packed != nil && simd.HasSgemmAsm && m >= 6 && n >= 16 {
		if _, err := simd.PackSgemmNTWeightsInto(bs, n, k, ldb, packed); err == nil &&
			simd.SgemmNTPrepackedTo(c[:m*ldc], as, bs, packed, m, n, k, alpha, lda, ldb, ldc) {
			return
		}
	}
	if simd.SgemmNTTo(c[:m*ldc], as, bs, m, n, k, alpha, lda, ldb, ldc) {
		return
	}
	for i := 0; i < m; i++ {
		ar := a[aOff+i*lda : aOff+i*lda+k]
		for j := 0; j < n; j++ {
			var sum float32
			br := b[bOff+j*ldb : bOff+j*ldb+k]
			for d := 0; d < k; d++ {
				sum += ar[d] * br[d]
			}
			c[i*ldc+j] = alpha * sum
		}
	}
}

// softmaxRow computes an in-place softmax over the slice, matching the
// reference (max-subtract, exp, normalise). SoftmaxSIMDInPlace runs the exp
// stage through the bounded SIMD kernel; the scalar float64-exp loop is the
// fallback for exceptional input.
func softmaxSliceInPlace(x []float32) {
	if simd.SoftmaxSIMDInPlace(x) {
		return
	}
	mx := float32(math.Inf(-1))
	for _, v := range x {
		if v > mx {
			mx = v
		}
	}
	var sum float32
	for i := range x {
		e := float32(math.Exp(float64(x[i] - mx)))
		x[i] = e
		sum += e
	}
	inv := 1 / sum
	for i := range x {
		x[i] *= inv
	}
}

func siluF32(x float32) float32 {
	return x * sigmoidF32(x)
}

func sigmoidF32(x float32) float32 {
	return float32(1 / (1 + math.Exp(-float64(x))))
}

func geluF32(x float32) float32 {
	return float32(0.5 * float64(x) * (1 + math.Erf(float64(x)*0.7071067811865475)))
}

// groupNormRows normalises count elements (single group) with per-channel
// affine (GROUP_NORM op): y = (x-mean)/sqrt(var+1e-5) * w[i%C] + b[i%C].
func groupNormRows(dst, x []float32, w, b []float32, count, width int) {
	var sum float64
	for _, v := range x[:count] {
		sum += float64(v)
	}
	mean := float32(sum / float64(count))
	var v float32
	for _, x0 := range x[:count] {
		d := x0 - mean
		v += d * d
	}
	scale := float32(1 / math.Sqrt(float64(v)/float64(count)+1e-5))
	for i := 0; i < count; i++ {
		dst[i] = (x[i]-mean)*scale*w[i%width] + b[i%width]
	}
}

// windowRows builds the [frames][channels*5] dilated window over time-major
// rows (WINDOW op: kernel 5, SAME, dilation r, zero padded).
func windowRows(x []float32, frames, channels, r int) []float32 {
	out := make([]float32, frames*channels*5)
	for f := 0; f < frames; f++ {
		for c := 0; c < channels; c++ {
			for tap := 0; tap < 5; tap++ {
				t := f + (tap-2)*r
				if t >= 0 && t < frames {
					out[(f*channels+c)*5+tap] = x[t*channels+c]
				}
			}
		}
	}
	return out
}
