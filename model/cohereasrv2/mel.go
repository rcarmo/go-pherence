package cohereasrv2

import (
	"math"
	"sync"
)

// Audio frontend contract (config.json + reference implementation):
//   - 16 kHz mono float32 input, pre-emphasis 0.97
//   - 400-sample periodic Hann window (cos form), hop 160, centered frames
//   - 512-point FFT, 257 power bins
//   - 128 triangular mel filters on the 0..8000 Hz band (slaney-style
//     200/3 Hz spacing below 15 bands, exponential above)
//   - natural log of the filter-summed power (floor 2^-24)
//   - per-band mean/variance normalisation, variance unbiased (N-1)
//
// The frontend is deterministic: the reference dither uses a fixed-seed
// MT19937 stream seeded from the sample count, reproduced bit-exactly here so
// output matches the oracle rather than approximating it.

const (
	melFFTSize   = 512
	melWinLen    = 400
	melHop       = 160
	melWinCenter = 200
	melBins      = 257
	melPreemp    = 0.97
	melLogGuard  = float32(1.0 / 16777216.0) // 2^-24
)

var melBankOnce sync.Once
var melBank melFilterBank

type melFilterBank struct {
	lo  [MelBands]int
	hi  [MelBands]int
	w   [MelBands][melBins]float32
	win [melWinLen]float32
}

func melHz(m float64) float64 {
	if m < 15 {
		return m * 200.0 / 3.0
	}
	return 1000 * math.Exp((m-15)*math.Log(6.4)/27)
}

func buildMelBank() {
	step := (15 + 27*math.Log(8)/math.Log(6.4)) / (MelBands + 1)
	for b := 0; b < MelBands; b++ {
		left := melHz(float64(b) * step)
		mid := melHz(float64(b+1) * step)
		right := melHz(float64(b+2) * step)
		lo := int(math.Ceil(left * melFFTSize / 16000))
		hi := int(math.Floor(right * melFFTSize / 16000))
		if hi > melBins-1 {
			hi = melBins - 1
		}
		melBank.lo[b], melBank.hi[b] = lo, hi
		for j := lo; j <= hi; j++ {
			hz := float64(j) * (16000.0 / melFFTSize)
			f := math.Max(0, math.Min((hz-left)/(mid-left), (right-hz)/(right-mid)))
			melBank.w[b][j] = float32(f * 2 / (right - left))
		}
	}
	for i := 0; i < melWinLen; i++ {
		melBank.win[i] = float32(0.5 - 0.5*math.Cos(2*math.Pi*float64(i)/399))
	}
}

// mt19937 is the reference dither generator (Matsumoto 1998), seeded per call
// from the sample count exactly like the reference implementation.
type mt19937 struct {
	s   [624]uint32
	idx int
}

func newMT19937(seed uint32) *mt19937 {
	g := &mt19937{}
	g.s[0] = seed
	for i := 1; i < 624; i++ {
		a := g.s[i-1]
		g.s[i] = 1812433253*(a^(a>>30)) + uint32(i)
	}
	return g
}

func (g *mt19937) uniform() float32 {
	i := g.idx
	y := (g.s[i] & 0x80000000) | (g.s[(i+1)%624] & 0x7fffffff)
	g.s[i] = g.s[(i+397)%624] ^ (y >> 1)
	if y&1 != 0 {
		g.s[i] ^= 0x9908b0df
	}
	g.idx = (i + 1) % 624
	// Temper the twisted state value, not the pre-twist mix (the reference
	// rebinds y to g->s[i] before tempering).
	y = g.s[i]
	y ^= y >> 11
	y ^= (y << 7) & 0x9d2c5680
	y ^= (y << 15) & 0xefc60000
	y ^= y >> 18
	return float32(y&0xffffff) * (1.0 / 16777216.0)
}

// logMel converts 16 kHz mono PCM into the [frames][128] normalised log-mel
// matrix the encoder consumes. frames = len(samples)/160.
func logMel(samples []float32) []float32 {
	n := len(samples)
	frames := n / melHop
	if frames <= 0 {
		return nil
	}
	melBankOnce.Do(buildMelBank)
	x := make([]float32, n)
	g := newMT19937(uint32(n))
	for i := 0; i < n; i++ {
		x[i] = g.uniform()
	}
	// Box-Muller dither in blocks of 16, exactly like the reference: the tail
	// block is regenerated from a window ending at the last sample.
	for i := 0; i < n; i += 16 {
		start := i
		if i+16 > n {
			start = n - 16
			for j := start; j < n; j++ {
				x[j] = g.uniform()
			}
		}
		for j := start; j < start+8; j++ {
			mag := float32(math.Sqrt(float64(-2*math.Log(float64(1-x[j]))))) * 1e-5
			theta := float32(2 * math.Pi * float64(x[j+8]))
			x[j] = samples[j] + mag*float32(math.Cos(float64(theta)))
			x[j+8] = samples[j+8] + mag*float32(math.Sin(float64(theta)))
		}
	}
	for i := n - 1; i > 0; i-- {
		x[i] -= melPreemp * x[i-1]
	}

	feats := make([]float32, frames*MelBands)
	re := make([]float64, melFFTSize)
	im := make([]float64, melFFTSize)
	power := make([]float64, melBins)
	for t := 0; t < frames; t++ {
		for j := range re {
			re[j] = 0
			im[j] = 0
		}
		base := t*melHop - melWinCenter
		for j := 0; j < melWinLen; j++ {
			k := base + j
			if k >= 0 && k < n {
				re[j] = float64(x[k]) * float64(melBank.win[j])
			}
		}
		fftReal(re, im)
		for j := 0; j < melBins; j++ {
			power[j] = re[j]*re[j] + im[j]*im[j]
		}
		out := feats[t*MelBands : (t+1)*MelBands]
		for b := 0; b < MelBands; b++ {
			var sum float64
			for j := melBank.lo[b]; j <= melBank.hi[b]; j++ {
				sum += float64(melBank.w[b][j]) * power[j]
			}
			out[b] = float32(math.Log(sum + float64(melLogGuard)))
		}
	}
	if frames >= 2 {
		for b := 0; b < MelBands; b++ {
			var sum float64
			for t := 0; t < frames; t++ {
				sum += float64(feats[t*MelBands+b])
			}
			mean := float32(sum / float64(frames))
			var v float32
			for t := 0; t < frames; t++ {
				d := feats[t*MelBands+b] - mean
				v += d * d
			}
			scale := 1 / (float32(math.Sqrt(float64(v/float32(frames-1)))) + 1e-5)
			for t := 0; t < frames; t++ {
				feats[t*MelBands+b] = (feats[t*MelBands+b] - mean) * scale
			}
		}
	}
	return feats
}

// fftReal is a forward real FFT on bit-reversal-agnostic scratch: it performs
// the bit-reverse permutation itself and then a radix-2 DIT pass.
// Precomputed per-stage twiddle factors for the fixed 512-point mel FFT.
// Values are bit-identical to the per-butterfly math.Cos/Sin evaluation this
// replaces (same float64 expression, hoisted out of the frame loop), which
// cuts ~4.6M transcendental calls per 10 s of audio to 511, once.
var (
	melFFTOnce   sync.Once
	melTwiddleRe [9][]float64 // stage index = log2(size)-1, size 2..512
	melTwiddleIm [9][]float64
)

func initMelTwiddles() {
	stage := 0
	for size := 2; size <= melFFTSize; size <<= 1 {
		half := size >> 1
		re := make([]float64, half)
		im := make([]float64, half)
		step := -2 * math.Pi / float64(size)
		for j := 0; j < half; j++ {
			ang := step * float64(j)
			re[j] = math.Cos(ang)
			im[j] = math.Sin(ang)
		}
		melTwiddleRe[stage] = re
		melTwiddleIm[stage] = im
		stage++
	}
}

func fftReal(re, im []float64) {
	n := len(re)
	melFFTOnce.Do(initMelTwiddles)
	j := 0
	for i := 1; i < n; i++ {
		bit := n >> 1
		for j&bit != 0 {
			j ^= bit
			bit >>= 1
		}
		j |= bit
		if i < j {
			re[i], re[j] = re[j], re[i]
			im[i], im[j] = im[j], im[i]
		}
	}
	stage := 0
	for size := 2; size <= n; size <<= 1 {
		half := size >> 1
		var wRe, wIm []float64
		if size <= melFFTSize {
			wRe, wIm = melTwiddleRe[stage], melTwiddleIm[stage]
		} else {
			// Beyond the precomputed table (never hit by the mel frontend):
			// compute twiddles inline, bit-identically.
			wRe = make([]float64, half)
			wIm = make([]float64, half)
			step := -2 * math.Pi / float64(size)
			for j := 0; j < half; j++ {
				ang := step * float64(j)
				wRe[j] = math.Cos(ang)
				wIm[j] = math.Sin(ang)
			}
		}
		for i := 0; i < n; i += size {
			for j := 0; j < half; j++ {
				wr := wRe[j]
				wi := wIm[j]
				a := re[i+j]
				b := im[i+j]
				c := re[i+j+half]*wr - im[i+j+half]*wi
				d := re[i+j+half]*wi + im[i+j+half]*wr
				re[i+j] = a + c
				im[i+j] = b + d
				re[i+j+half] = a - c
				im[i+j+half] = b - d
			}
		}
		stage++
	}
}
