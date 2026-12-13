package who

import (
	"math"

	"github.com/rcarmo/go-pherence/backends/simd/fft"
)

// Mel frontend parameters, from who_meta.json ("frontend"):
//
//	frame_samples 400, shift_samples 160, n_fft 512, n_mels 23,
//	preemphasis 0.97, scale 32768, window hamming_symmetric 0.54/0.46,
//	log_floor 2^-23, mean removed over the recording.
//
// This is the Kaldi log-mel the trunk was trained on. Frames are start-aligned
// with snip_edges (only frames that fit completely count), each frame has its
// own mean removed and is pre-emphasised against its own previous sample, and
// the log is floored rather than offset. The mel filter banks are precomputed
// sidecars (who_mel_banks.f32 [23,257] for the encoder, who_voice_banks.f32
// [80,257] for the voice net), each behind an 8-byte (mels, bins) header, so
// the mel scale itself is not recomputed here.
const (
	whoWinLen   = 400
	whoHop      = 160
	whoNFFT     = 512
	whoBins     = whoNFFT/2 + 1 // 257
	whoPreemp   = 0.97
	whoScale    = 32768.0
	whoLogFloor = 1.1920928955078125e-07 // 2^-23
)

// melFrontend turns 16 kHz mono samples into a mean-removed log-mel matrix.
type melFrontend struct {
	bank  []float32 // [nMels][whoBins], row-major
	nMels int
	win   []float32 // symmetric hamming, length whoWinLen
}

func newMelFrontend(bank []float32, nMels int) *melFrontend {
	win := make([]float32, whoWinLen)
	for i := range win {
		win[i] = float32(0.54 - 0.46*math.Cos(2*math.Pi*float64(i)/float64(whoWinLen-1)))
	}
	return &melFrontend{bank: bank, nMels: nMels, win: win}
}

// melFrameCount is the number of mel frames a recording of n samples yields.
// Kaldi's snip_edges: only frames that fit completely count, so it is
// 1 + (n - winLen) / hop, and zero when the recording is shorter than a frame.
func melFrameCount(n int) int {
	if n < whoWinLen {
		return 0
	}
	return 1 + (n-whoWinLen)/whoHop
}

// compute returns the [frames][nMels] log-mel matrix (row-major), each mel bin
// mean-removed across the whole recording. It allocates; callers own the result.
func (f *melFrontend) compute(samples []float32) []float32 {
	frames := melFrameCount(len(samples))
	if frames == 0 {
		return nil
	}
	out := make([]float32, frames*f.nMels)
	frame := make([]float32, whoNFFT) // zero-padded to n_fft each time
	s := make([]float32, whoWinLen)
	for t := 0; t < frames; t++ {
		start := t * whoHop
		// Scale to the 16-bit range, then remove this frame's mean, in Kaldi's
		// order. The mean is summed in double and stored as float, as the
		// reference's vector mean does.
		for i := 0; i < whoWinLen; i++ {
			s[i] = samples[start+i] * float32(whoScale)
		}
		var sum float64
		for i := 0; i < whoWinLen; i++ {
			sum += float64(s[i])
		}
		mean := float32(sum / float64(whoWinLen))
		for i := 0; i < whoWinLen; i++ {
			s[i] -= mean
		}
		// Pre-emphasis against the frame's own previous sample, applied
		// back-to-front so each sample still sees its unmodified predecessor;
		// the first sample keeps only its own (1 - preemp) share.
		for i := whoWinLen - 1; i > 0; i-- {
			s[i] -= float32(whoPreemp) * s[i-1]
		}
		s[0] -= float32(whoPreemp) * s[0]
		// Window, zero-pad to n_fft, power spectrum.
		for i := range frame {
			frame[i] = 0
		}
		for i := 0; i < whoWinLen; i++ {
			frame[i] = s[i] * f.win[i]
		}
		power := fft.PowerSpectrum(frame) // [257]
		base := t * f.nMels
		for b := 0; b < f.nMels; b++ {
			row := f.bank[b*whoBins : (b+1)*whoBins]
			var acc float32
			for j := 0; j < whoBins; j++ {
				acc += row[j] * power[j]
			}
			if acc < whoLogFloor {
				acc = whoLogFloor
			}
			out[base+b] = float32(math.Log(float64(acc)))
		}
	}
	// Mean removal over the recording: each mel bin's mean across all frames.
	for b := 0; b < f.nMels; b++ {
		var s float64
		for t := 0; t < frames; t++ {
			s += float64(out[t*f.nMels+b])
		}
		mean := float32(s / float64(frames))
		for t := 0; t < frames; t++ {
			out[t*f.nMels+b] -= mean
		}
	}
	return out
}
