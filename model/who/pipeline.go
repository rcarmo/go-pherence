package who

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"time"
)

// whoTiming reports whether phase timing is enabled (WHO_TIMING=1).
func whoTiming() bool { return os.Getenv("WHO_TIMING") != "" }

func whoLogPhase(name string, start time.Time) {
	if whoTiming() {
		fmt.Fprintf(os.Stderr, "TIMING %s: %v\n", name, time.Since(start))
	}
}

// writeRawF32 writes v as little-endian float32, for cross-runtime comparison.
func writeRawF32(path string, v []float32) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()
	b := make([]byte, 4*len(v))
	for i, x := range v {
		binary.LittleEndian.PutUint32(b[4*i:], math.Float32bits(x))
	}
	_, err = f.Write(b)
	return err
}

// Decision thresholds and timing, from who_meta.json ("decision" + "frames").
// The thresholds apply to the sigmoid of the model's presence/mask logits: the
// graphs emit logits, and the reference runtime sigmoids them before comparing.
const (
	whoPresenceThreshold = 0.8
	whoMaskThreshold     = 0.5
	whoStepS             = 0.01 // a frame's start is its index * step_s
)

// whoSigmoid is the decision rule's sigmoid, turning a logit into a probability.
func whoSigmoid(z float32) float64 { return 1.0 / (1.0 + math.Exp(float64(-z))) }

// Turn is one contiguous stretch of one speaker's speech, in seconds from the
// start of the recording.
type Turn struct {
	Speaker int
	Start   float64
	End     float64
}

// Duration reports the stretch length.
func (t Turn) Duration() float64 { return t.End - t.Start }

// Result is a full diarization: the turns plus the recording's length and the
// number of distinct speakers.
type Result struct {
	Duration     float64
	SpeakerCount int
	Turns        []Turn
}

// Diarize runs the encoder → queries → decision pipeline over 16 kHz mono
// samples and returns the speaker turns. Recordings that fit one window are
// diarized in a single pass; longer ones are cut into pieces of the longest
// window's frames, diarized piece by piece, and the per-piece speaker lanes are
// joined across pieces by voice, so a full-length recording comes out as one
// consistent speaker numbering. The mel is computed once for the whole
// recording (so every piece shares the recording-wide mean removal) and padded
// per piece to the window's frame count, which the fixed-shape graphs require.
func (m *model) Diarize(samples []float32) (*Result, error) {
	n := len(samples)
	if n == 0 {
		return &Result{}, nil
	}
	frames := melFrameCount(n)
	if frames == 0 {
		return nil, fmt.Errorf("who: recording shorter than one mel frame")
	}

	encFE := newMelFrontend(m.melBank, 23)
	tMel := time.Now()
	fullMel := encFE.compute(samples)
	whoLogPhase("mel23", tMel)

	pieces := cutPieces(frames, whoMaxWinFrames)
	var lanes []whoLane
	for idx, p := range pieces {
		tPiece := time.Now()
		winFrames := windowForFrames(p.frames())
		mel := slicePieceMel(fullMel, p, winFrames)
		po, err := m.runPiece(winFrames, mel, p.frames())
		if err != nil {
			return nil, err
		}
		lanes = append(lanes, decideLanes(idx, p, po.presence, po.masks)...)
		whoLogPhase(fmt.Sprintf("piece%d(%df)", idx, p.frames()), tPiece)
	}

	var labelled []whoLabelledTurn
	if len(pieces) > 1 {
		tJoin := time.Now()
		labels, err := m.joinLanes(lanes, samples, frames)
		if err != nil {
			return nil, err
		}
		for g, ln := range lanes {
			for _, t := range ln.turns {
				labelled = append(labelled, whoLabelledTurn{start: t.start, end: t.end, label: labels[g]})
			}
		}
		whoLogPhase("join", tJoin)
	} else {
		for _, ln := range lanes {
			labelled = append(labelled, ln.turns...)
		}
	}

	turns := renumberFirstAppearance(linkerJoined(labelled))
	speakerCount := 0
	for _, t := range turns {
		if t.Speaker+1 > speakerCount {
			speakerCount = t.Speaker + 1
		}
	}
	return &Result{
		Duration:     float64(n) / 16000.0,
		SpeakerCount: speakerCount,
		Turns:        turns,
	}, nil
}
