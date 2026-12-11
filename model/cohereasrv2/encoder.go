package cohereasrv2

import (
	"fmt"
	"math"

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
	scores []float32 // [rows*keys] per head
}

func (sc *encoderScratch) ensure(frames, t int) {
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
	need(&sc.x, t*EncHidden)
	need(&sc.z, t*EncHidden)
	need(&sc.u, t*EncInter)
	need(&sc.v, t*EncInter)
	need(&sc.q, t*EncHidden)
	need(&sc.k, t*EncHidden)
	need(&sc.val, t*EncHidden)
	need(&sc.att, t*EncHidden)
	if cap(sc.scores) < t*t {
		sc.scores = make([]float32, t*t)
	} else {
		sc.scores = sc.scores[:t*t]
	}
}

// encodeTaps carries the auxiliary-head inputs captured during the encoder
// pass for timed (timestamp) inference.
type encodeTaps struct {
	ctcScores   []float32 // [steps][BlankID+1], captured after layer 8
	boundary    []float32 // [frames][2], captured after layer 24
	steps       int
	boundarySet bool

	// captureHidden, when set, records encoder checkpoints for parity tests.
	captureHidden bool
	sub           []float32 // [steps][EncHidden], subsampler output
	hs9           []float32 // [steps][EncHidden], after layer 8
	hs25          []float32 // [steps][EncHidden], after layer 24
	lastPreNorm   []float32 // [steps][EncHidden], after all layers, before final norm
	lastPostNorm  []float32 // [steps][EncHidden], after final norm
}

// session is one completed encode: the projected encoder output plus the
// per-decoder-layer cross-attention keys and values.
type session struct {
	m         *Model
	t         int
	projected []float32   // [t][DecHidden]
	audioKey  [][]float32 // [ndec][t][DecHidden] head-normed
	audioVal  [][]float32 // [ndec][t][DecHidden]
}

// encodeAudio runs the pre-encode conv stack, all encoder layers, and the
// bridge projection. When taps != nil the CTC scores (after layer 8) and the
// word-boundary logits (after layer 24) are captured for alignment.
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
	sc.ensure(frames, t)
	steps := m.subsample(mel, frames, sc)
	if taps != nil {
		taps.steps = steps
		if taps.captureHidden {
			taps.sub = make([]float32, steps*EncHidden)
			copy(taps.sub, sc.x[:steps*EncHidden])
		}
	}
	for i := range m.enc {
		m.enc[i].run(sc, steps)
		if taps != nil && taps.captureHidden && i == 8 {
			taps.hs9 = make([]float32, steps*EncHidden)
			copy(taps.hs9, sc.x[:steps*EncHidden])
		}
		if taps != nil && i == 8 {
			if err := m.captureCTC(sc.x, steps, taps); err != nil {
				return nil, err
			}
		}
		if taps != nil && taps.captureHidden && i == 24 {
			taps.hs25 = make([]float32, steps*EncHidden)
			copy(taps.hs25, sc.x[:steps*EncHidden])
		}
		if taps != nil && i == 24 {
			m.captureBoundary(mel, frames, sc.x, steps, taps)
		}
	}
	if taps != nil && taps.captureHidden {
		taps.lastPreNorm = make([]float32, steps*EncHidden)
		copy(taps.lastPreNorm, sc.x[:steps*EncHidden])
	}
	s := &session{m: m, t: steps}
	s.projected = make([]float32, steps*DecHidden)
	rmsNormRows(sc.z[:steps*EncHidden], sc.x[:steps*EncHidden], m.encNorm, steps, EncHidden, rmsEps)
	if taps != nil && taps.captureHidden {
		taps.lastPostNorm = make([]float32, steps*EncHidden)
		copy(taps.lastPostNorm, sc.z[:steps*EncHidden])
	}
	gemmRows(s.projected, sc.z[:steps*EncHidden], m.bridge, steps, DecHidden, EncHidden)
	// Cross-attention keys and values do not change during generation.
	s.audioKey = make([][]float32, len(m.dec))
	s.audioVal = make([][]float32, len(m.dec))
	for i := range m.dec {
		l := &m.dec[i]
		ak := make([]float32, steps*DecHidden)
		av := make([]float32, steps*DecHidden)
		gemmRows(ak, s.projected, l.crossKW, steps, DecHidden, DecHidden)
		gemmRows(av, s.projected, l.crossVW, steps, DecHidden, DecHidden)
		headNormRows(ak, l.crossKN, steps, 128, 8, 0, false)
		s.audioKey[i], s.audioVal[i] = ak, av
	}
	return s, nil
}

// captureCTC computes the auxiliary CTC scores from layer-8 encoder output.
func (m *Model) captureCTC(x []float32, t int, taps *encodeTaps) error {
	if m.timing == nil {
		return fmt.Errorf("cohereasrv2: timing heads requested but not loaded")
	}
	out := make([]float32, t*(BlankID+1))
	gemmRows(out, x[:t*EncHidden], m.timing.ctcW, t, BlankID+1, EncHidden)
	for i := 0; i < t; i++ {
		row := out[i*(BlankID+1) : (i+1)*(BlankID+1)]
		for j := range row {
			row[j] += m.timing.ctcBias[j]
		}
	}
	taps.ctcScores = out
	return nil
}

// captureBoundary computes the word-boundary logits from layer-24 encoder
// output and the raw log-mel matrix.
func (m *Model) captureBoundary(mel []float32, frames int, x []float32, t int, taps *encodeTaps) {
	tw := m.timing
	if tw == nil {
		return
	}
	z := make([]float32, t*WordWidth)
	gemmRows(z, x[:t*EncHidden], tw.encW, t, WordWidth, EncHidden)

	sub := windowRows(mel, frames, MelBands, 1)
	hidden := make([]float32, frames*WordWidth)
	gemmRows(hidden, sub, tw.melW, frames, WordWidth, MelBands*5)
	for i := range hidden {
		hidden[i] += z[(i/2048)*WordWidth+i%WordWidth] + tw.sub[i%2048]
	}
	u := make([]float32, frames*WordWidth)
	v := make([]float32, frames*WordWidth)
	for bi := 0; bi < 4; bi++ {
		groupNormRows(u, hidden, tw.blocks[bi].normW, tw.blocks[bi].normB, frames*WordWidth, WordWidth)
		sub := windowRows(u, frames, WordWidth, 1<<uint(bi))
		gemmRows(v, sub, tw.blocks[bi].convW, frames, WordWidth, WordWidth*5)
		for i := range v {
			v[i] += tw.blocks[bi].convB[i%WordWidth]
			v[i] = geluF32(v[i])
		}
		gemmRows(u, v, tw.blocks[bi].pwW, frames, WordWidth, WordWidth)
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
// restores the checkpoint's channel-major frame order and projects 4096→1280.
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
			var pwW, pwB []float32
			if step == 1 {
				pwW, pwB = m.pre.conv3W, m.pre.conv3B
			} else {
				pwW, pwB = m.pre.conv6W, m.pre.conv6B
			}
			rows := ((t + 1) / 2) * (freq / 2)
			pointwise(sc.sub1[:rows*256], dst[:rows*256], rows, 256, pwW, pwB, true)
		}
		t = (t + 1) / 2
		freq /= 2
	}
	// TRANSPOSE [t][16][256] → [t][256][16] channel-major, then project.
	x := sc.x[:t*EncHidden]
	tr := sc.sub2[:t*4096]
	for i := 0; i < t*4096; i++ {
		tr[i] = sc.sub1[(i/4096)*4096+(i%16)*256+(i/16)%256]
	}
	gemmRows(x, tr, m.pre.outW, t, EncHidden, 4096)
	for i := 0; i < t*EncHidden; i++ {
		x[i] += m.pre.outB[i%EncHidden]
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
	for i := 0; i < tOut*freqOut*256; i++ {
		ch := i % 256
		f := i / 256 % freqOut
		t := i / 256 / freqOut
		s := bias[ch]
		for u := 0; u < 3; u++ {
			h := t*2 + u - 1
			if h < 0 || h >= tIn {
				continue
			}
			for v := 0; v < 3; v++ {
				w := f*2 + v - 1
				if w < 0 || w >= freqIn {
					continue
				}
				sc := 0
				if r != 1 {
					sc = ch
				}
				s += src[(h*freqIn+w)*r+sc] * kern[ch*9+u*3+v]
			}
		}
		if r == 1 {
			s = s * sigmoidF32(s)
		}
		dst[i] = s
	}
}

// pointwise applies a 1×1 conv (matrix [outC][inC]) with bias and optional
// SiLU on time-major [t][channels] rows.
func pointwise(dst, src []float32, t, channels int, kern, bias []float32, act bool) {
	gemmRows(dst[:t*channels], src[:t*channels], kern, t, channels, channels)
	if act {
		for i := 0; i < t*channels; i++ {
			dst[i] = siluF32(dst[i] + bias[i%channels])
		}
	} else {
		for i := 0; i < t*channels; i++ {
			dst[i] += bias[i%channels]
		}
	}
}

func (l encLayer) run(sc *encoderScratch, t int) {
	w := EncHidden
	// FF1
	rmsNormRows(sc.z[:t*w], sc.x[:t*w], l.ff1.norm, t, w, rmsEps)
	gemmRows(sc.u[:t*EncInter], sc.z[:t*w], l.ff1.gateW, t, EncInter, w)
	gemmRows(sc.v[:t*EncInter], sc.z[:t*w], l.ff1.upW, t, EncInter, w)
	addBiasInPlace(sc.u[:t*EncInter], l.ff1.gateB)
	addBiasInPlace(sc.v[:t*EncInter], l.ff1.upB)
	siluGateInPlace(sc.u[:t*EncInter], sc.v[:t*EncInter], t, EncInter)
	gemmRows(sc.z[:t*w], sc.u[:t*EncInter], l.ff1.downW, t, w, EncInter)
	scaleResidualAdd(sc.x[:t*w], sc.z[:t*w], l.ff1.downB, t, w, 0.5)
	// Self-attention (encoder: 8 heads, no cache, no mask).
	rmsNormRows(sc.z[:t*w], sc.x[:t*w], l.self.norm, t, w, rmsEps)
	gemmRows(sc.q[:t*w], sc.z[:t*w], l.self.qW, t, w, w)
	gemmRows(sc.k[:t*w], sc.z[:t*w], l.self.kW, t, w, w)
	gemmRows(sc.val[:t*w], sc.z[:t*w], l.self.vW, t, w, w)
	headNormRows(sc.q[:t*w], l.self.qN, t, EncHeadDim, EncHeads, 0, true)
	headNormRows(sc.k[:t*w], l.self.kN, t, EncHeadDim, EncHeads, 0, true)
	attend(sc.att[:t*w], sc.q[:t*w], sc.k[:t*w], sc.val[:t*w], t, t, EncHeadDim, 8, sc.scores)
	gemmRows(sc.z[:t*w], sc.att[:t*w], l.self.outW, t, w, w)
	biasResidualAdd(sc.x[:t*w], sc.z[:t*w], l.self.outB, t, w)
	// Conv module.
	rmsNormRows(sc.z[:t*w], sc.x[:t*w], l.normConv, t, w, rmsEps)
	gemmRows(sc.u[:t*2*w], sc.z[:t*w], l.pw1W, t, 2*w, w)
	gluInto(sc.v[:t*w], sc.u[:t*2*w], l.pw1B, t, w)
	depthwiseSilu(sc.u[:t*w], sc.v[:t*w], l.dwW, l.dwB, t, w)
	gemmRows(sc.z[:t*w], sc.u[:t*w], l.pw2W, t, w, w)
	biasResidualAdd(sc.x[:t*w], sc.z[:t*w], l.pw2B, t, w)
	// FF2
	rmsNormRows(sc.z[:t*w], sc.x[:t*w], l.ff2.norm, t, w, rmsEps)
	gemmRows(sc.u[:t*EncInter], sc.z[:t*w], l.ff2.gateW, t, EncInter, w)
	gemmRows(sc.v[:t*EncInter], sc.z[:t*w], l.ff2.upW, t, EncInter, w)
	addBiasInPlace(sc.u[:t*EncInter], l.ff2.gateB)
	addBiasInPlace(sc.v[:t*EncInter], l.ff2.upB)
	siluGateInPlace(sc.u[:t*EncInter], sc.v[:t*EncInter], t, EncInter)
	gemmRows(sc.z[:t*w], sc.u[:t*EncInter], l.ff2.downW, t, w, EncInter)
	scaleResidualAdd(sc.x[:t*w], sc.z[:t*w], l.ff2.downB, t, w, 0.5)
}

// rmsNormRows normalises each row: y = x / rms(x) * w (NORM op).
func rmsNormRows(dst, x, w []float32, rows, width int, eps float64) {
	for r := 0; r < rows; r++ {
		rmsNormInto(dst[r*width:(r+1)*width], x[r*width:(r+1)*width], w, eps)
	}
}

func rmsNormInto(dst, x, w []float32, eps float64) {
	var sum float64
	for _, v := range x {
		sum += float64(v) * float64(v)
	}
	scale := float32(1 / math.Sqrt(sum/float64(len(x))+eps))
	for i, v := range x {
		dst[i] = v * scale * w[i]
	}
}

// gemmRows computes out[b,rows] = x[b,cols] @ W[rows,cols]^T.
func gemmRows(out, x, w []float32, batch, rows, cols int) {
	if !simd.GemmRowsParallel(out, x, w, batch, rows, cols) {
		scalarGemmRows(out, x, w, batch, rows, cols)
	}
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
	for i := range dst {
		dst[i] += bias[i%n]
	}
}

// siluGateInPlace computes u = silu(u) * v (SILU_GATE op).
func siluGateInPlace(u, v []float32, rows, width int) {
	for r := 0; r < rows; r++ {
		ur := u[r*width : (r+1)*width]
		vr := v[r*width : (r+1)*width]
		for i := range ur {
			ur[i] = siluF32(ur[i]) * vr[i]
		}
	}
}

// scaleResidualAdd computes x += (u + bias) * scale (RESIDUAL op). bias may
// be nil when the layer has no bias.
func scaleResidualAdd(x, u, bias []float32, rows, width int, scale float32) {
	for r := 0; r < rows; r++ {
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
}

// biasResidualAdd computes x += u + bias (RESIDUAL with scale 1).
func biasResidualAdd(x, u, bias []float32, rows, width int) {
	scaleResidualAdd(x, u, bias, rows, width, 1)
}

// gluInto computes dst[r,c] = (u[r,2c] + b[c]) * sigmoid(u[r,2c+C] + b[C+c]).
func gluInto(dst, u, bias []float32, rows, width int) {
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
// direction, so dst and src must not alias.
func depthwiseSilu(dst, src, kern, bias []float32, t, width int) {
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
			s += bias[c]
			dst[r*width+c] = siluF32(s)
		}
	}
}

// headNormRows applies per-head RMSNorm (weight shared across heads) with
// optional RoPE at positions pos..pos+rows-1 (HEAD_NORM op). Layout is
// [rows][heads*dim]; rotation pairs are (j, j+dim/2) within each head.
func headNormRows(x, w []float32, rows, dim, heads, pos int, rope bool) {
	for r := 0; r < rows; r++ {
		base := r * heads * dim
		for h := 0; h < heads; h++ {
			off := base + h*dim
			rmsNormInto(x[off:off+dim], x[off:off+dim], w, rmsEps)
			if rope {
				applyRoPEInPlace(x[off:off+dim], pos+r, dim)
			}
		}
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
func attend(dst, q, k, val []float32, rows, keys, dim, kvheads int, scores []float32) {
	alpha := float32(1 / math.Sqrt(float64(dim)))
	width := dim * 8
	stride := kvheads * dim
	for h := 0; h < 8; h++ {
		kv := h * kvheads / 8 * dim
		// scores = q_h @ k_h^T
		sgemmNT(scores, q, k, rows, keys, dim, alpha, width, stride, keys, h*dim, kv)
		// causal mask + softmax per row
		for r := 0; r < rows; r++ {
			sr := scores[r*keys : (r+1)*keys]
			if kvheads == 4 && rows > 1 {
				for j := keys - rows + r + 1; j < keys; j++ {
					sr[j] = float32(math.Inf(-1))
				}
			}
			softmaxSliceInPlace(sr)
		}
		// out += scores @ v_h
		for r := 0; r < rows; r++ {
			sr := scores[r*keys : (r+1)*keys]
			or := dst[r*width+h*dim : r*width+h*dim+dim]
			for d := 0; d < dim; d++ {
				var sum float32
				for j := 0; j < keys; j++ {
					sum += sr[j] * val[j*stride+kv+d]
				}
				or[d] = sum
			}
		}
	}
}

// sgemmNT computes c[m,n] = alpha * a[m,k] @ b[n,k]^T with row strides.
func sgemmNT(c, a, b []float32, m, n, k int, alpha float32, lda, ldb, ldc int, aOff, bOff int) {
	// The reference GEMM overwrites its output (beta=0), but simd.SgemmNTTo
	// accumulates into c (the arm64 kernel VFMLAs onto the loaded C tile). Our
	// callers reuse their destination buffers (attention scores across heads,
	// logits across decode steps), so zero it first or results pile up.
	clear(c[:m*ldc])
	aEnd := aOff + (m-1)*lda + k
	bEnd := bOff + (n-1)*ldb + k
	if simd.SgemmNTTo(c[:m*ldc], a[aOff:aEnd], b[bOff:bEnd], m, n, k, alpha, lda, ldb, ldc) {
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
// reference (max-subtract, exp, normalise).
func softmaxSliceInPlace(x []float32) {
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
