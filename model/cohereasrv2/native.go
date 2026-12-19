package cohereasrv2

import (
	"fmt"
	"math"
	"runtime"
	"time"
)

// Options controls one transcription run.
type Options struct {
	// Language is a pinned language code ("en", "ja", ...) or English name;
	// empty or "auto" enables automatic language detection.
	Language string
	// Clean selects the clean transcript mode instead of verbatim.
	Clean bool
	// SegmentSec caps each decoder segment (1..35, default 35).
	SegmentSec float64
	// SearchSec is the quiet-region search window for cut points
	// (0..35, default 5; capped at SegmentSec/2).
	SearchSec float64
	// Word, when set, receives per-word timestamps in seconds and requires
	// the model to have been loaded with timed=true.
	Word func(word string, start, end float64)
}

// Stats reports timing and token counts for one run.
type Stats struct {
	AudioSec float64
	Segments int
	EncodeMS float64
	DecodeMS float64
	Tokens   int
	WallMS   float64
}

// segmentWriter keeps the piece writer plus per-token alignment offsets.
type segmentWriter struct {
	pw     pieceWriter
	pieces []int
}

func (sw *segmentWriter) begin(space bool) {
	sw.pw.first = true
	sw.pw.space = space
	sw.pieces = sw.pieces[:0]
}

func (sw *segmentWriter) len() int { return sw.pw.Len() }

func (sw *segmentWriter) text() string { return sw.pw.String() }

// decodeGOMAXPROCS is the OS-thread count the autoregressive decode loop runs
// at. Decode streams ~600 MB of F32 weights per token and is DRAM-bandwidth
// bound; measured on the 8-big-core target, decode is ~1.6x faster at 4
// threads (3.24 s) than at 8 (5.2 s) on atp-35s — a sharp threshold (gp5 3.75
// / gp6 5.02 s), a thread-count effect that is neither the GEMV worker count
// nor GC (plan.md Item 4). Encode wants all cores, so this drop applies only
// to the decode loop and is restored afterward.
const decodeGOMAXPROCS = 4

// Transcribe runs the full pipeline over 16 kHz mono PCM: chunking with
// quiet-boundary cuts, encoder pass, greedy decoding and optional word
// alignment. It returns the assembled transcript.
func (m *Model) Transcribe(pcm []float32, opts *Options) (string, Stats, error) {
	if opts == nil {
		opts = &Options{}
	}
	started := time.Now()
	lang, err := LanguageID(opts.Language)
	if err != nil {
		return "", Stats{}, err
	}
	if opts.Word != nil && m.timing == nil {
		return "", Stats{}, fmt.Errorf("cohereasrv2: word timestamps requested but model loaded without timing heads")
	}
	seg := opts.SegmentSec
	if seg == 0 {
		seg = 35
	}
	win := opts.SearchSec
	if win == 0 {
		win = 5
	}
	if seg < 1 || seg > 35 || win < 0 || win > 35 {
		return "", Stats{}, fmt.Errorf("cohereasrv2: segment/window out of range: seg=%v win=%v", seg, win)
	}
	limit := int(seg * AudioSampleRate)
	window := int(math.Min(win, seg/2) * AudioSampleRate)
	prompt := PromptIDs(lang, opts.Clean)

	var out segmentWriter
	space := lang != 50 && lang != 98
	st := Stats{AudioSec: float64(len(pcm)) / AudioSampleRate}
	if len(pcm) == 0 {
		return "", st, fmt.Errorf("cohereasrv2: empty audio input")
	}
	processed, n := 0, len(pcm)
	// total is the original sample count. The loop must run until processed
	// reaches it; comparing processed against the shrinking remainder n instead
	// would stop at ~half the audio (processed grows while n shrinks, so they
	// cross at the midpoint) — that silently truncated every multi-chunk input.
	total := n
	for {
		count := n
		if count > limit {
			count = quietCut(pcm, limit, window)
		}
		sound := false
		for i := 0; i < count; i++ {
			if pcm[i] != 0 {
				sound = true
				break
			}
		}
		st.Segments++
		if sound && count >= 320 {
			segStart := out.len()
			out.begin(space)
			var taps *encodeTaps
			if opts.Word != nil {
				taps = &encodeTaps{}
			}
			encodeBegin := time.Now()
			session, err := m.encodeAudio(logMel(pcm[:count]), count/160, taps)
			if err != nil {
				return "", st, err
			}
			st.EncodeMS += float64(time.Since(encodeBegin).Microseconds()) / 1000
			decodeBegin := time.Now()
			d := newDecoderState(len(m.dec))
			// Decode is DRAM-bandwidth bound and runs ~1.6x faster on few
			// OS threads (decodeGOMAXPROCS); encode above wants all cores.
			// Drop GOMAXPROCS for the decode loop only, then restore (never
			// raise above the caller's current setting).
			savedGP := runtime.GOMAXPROCS(0)
			runtime.GOMAXPROCS(min(decodeGOMAXPROCS, savedGP))
			_, err = m.generate(d, session, prompt, func(id int) {
				out.pw.Piece(id, m.Vocab)
				end := out.len() - segStart
				if id >= 255 && id <= 510 {
					out.pieces = append(out.pieces, -1-end)
				} else {
					out.pieces = append(out.pieces, end)
				}
				st.Tokens++
			})
			runtime.GOMAXPROCS(savedGP)
			if err != nil {
				return "", st, err
			}
			out.pw.Flush()
			if lang == 21 && out.len() > segStart {
				space = !mostlyCJK(out.text()[segStart:])
			}
			if opts.Word != nil {
				err = m.alignWords(out.text()[segStart:], out.pieces, taps, lang, count/160, float64(processed)/AudioSampleRate, opts.Word)
				if err != nil {
					return "", st, err
				}
			}
			st.DecodeMS += float64(time.Since(decodeBegin).Microseconds()) / 1000
		}
		processed += count
		if processed >= total {
			break
		}
		pcm = pcm[count:]
		n -= count
	}
	if st.Segments == 0 {
		return "", st, fmt.Errorf("cohereasrv2: no audio segments processed")
	}
	st.WallMS = float64(time.Since(started).Microseconds()) / 1000
	return out.text(), st, nil
}

// quietCut finds the lowest-energy 100 ms window near the end of the chunk
// and cuts there, mirroring the reference chunking heuristic.
func quietCut(samples []float32, end, window int) int {
	if window < 3200 {
		return end
	}
	best := end - window
	lowest := math.Inf(1)
	for i := best; i+1600 < end; i += 1600 {
		var energy float64
		for j := 0; j < 1600; j++ {
			energy += float64(samples[i+j]) * float64(samples[i+j])
		}
		if energy < lowest {
			lowest = energy
			best = i
		}
	}
	return best
}
