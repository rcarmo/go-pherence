package who

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
)

// dumpFrameDiff reports the RMS difference between consecutive frames of a
// [1,T,D] tensor. Near zero means the frames are degenerate (all similar),
// which would collapse cross-attention.
func dumpFrameDiff(name string, v []float32, T, D int) {
	if len(v) < T*D {
		return
	}
	var ss float64
	var cnt float64
	for t := 1; t < T; t++ {
		for d := 0; d < D; d++ {
			diff := float64(v[t*D+d] - v[(t-1)*D+d])
			ss += diff * diff
			cnt++
		}
	}
	fmt.Printf("DEBUG %s frame-to-frame RMS diff: %.4f\n", name, sqrt(ss/cnt))
}

func sqrt(x float64) float64 {
	// Newton's method; avoids importing math for this one debug helper.
	if x <= 0 {
		return 0
	}
	z := x
	for i := 0; i < 20; i++ {
		z = (z + x/z) / 2
	}
	return z
}

func dumpStats(name string, v []float32) {
	if len(v) == 0 {
		fmt.Printf("DEBUG %s: empty\n", name)
		return
	}
	mn, mx := v[0], v[0]
	var sum float64
	for _, x := range v {
		if x < mn {
			mn = x
		}
		if x > mx {
			mx = x
		}
		sum += float64(x)
	}
	fmt.Printf("DEBUG %s: n=%d min=%.4f max=%.4f mean=%.4f\n", name, len(v), mn, mx, sum/float64(len(v)))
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
// samples and returns the speaker turns. Recordings up to the 60 s window are
// supported; the mel is padded to the window's frame count (last frame
// repeated) and the mask outputs truncated back to the real frame count, which
// is what the fixed-shape graphs and the reference runtime both require.
func (m *model) Diarize(samples []float32) (*Result, error) {
	n := len(samples)
	if n == 0 {
		return &Result{}, nil
	}
	frames := melFrameCount(n)

	const winFrames = 6000 // 60 s window
	if frames > winFrames {
		return nil, fmt.Errorf("who: %d mel frames exceeds the 60 s window (%d); 300 s window not yet supported", frames, winFrames)
	}

	// Encoder mel (23 bands), padded to the window by repeating the last frame.
	encFE := newMelFrontend(m.melBank, 23)
	encMel := encFE.compute(samples)
	padded := make([]float32, winFrames*23)
	copy(padded, encMel)
	if frames < winFrames {
		last := encMel[(frames-1)*23 : frames*23]
		for t := frames; t < winFrames; t++ {
			copy(padded[t*23:], last)
		}
	}

	encG, ok := m.Graph("encoder_6000")
	if !ok {
		return nil, fmt.Errorf("who: no encoder_6000 graph")
	}
	encOut, err := encG.Run(map[string]*value{"mel": f32Value([]int{1, winFrames, 23}, padded)})
	if err != nil {
		return nil, fmt.Errorf("who: encoder: %w", err)
	}
	qG, ok := m.Graph("queries_6000")
	if !ok {
		return nil, fmt.Errorf("who: no queries_6000 graph")
	}
	qOut, err := qG.Run(map[string]*value{"memory": encOut["memory"], "frames_0": encOut["frames"]})
	if err != nil {
		return nil, fmt.Errorf("who: queries: %w", err)
	}

	pres, err := qOut["presence"].toF32()
	if err != nil {
		return nil, err
	}
	mask, err := qOut["masks_0"].toF32()
	if err != nil {
		return nil, err
	}

	// Optional raw f32 dumps for offline comparison against a reference
	// runtime (onnxruntime) on identical inputs.
	if dir := os.Getenv("WHO_DUMP_DIR"); dir != "" {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return nil, err
		}
		memF, err := encOut["memory"].toF32()
		if err != nil {
			return nil, err
		}
		frmF, err := encOut["frames"].toF32()
		if err != nil {
			return nil, err
		}
		for _, d := range []struct {
			name string
			v    []float32
		}{
			{"mel_padded.f32", padded},
			{"memory.f32", memF},
			{"frames.f32", frmF},
			{"presence.f32", pres},
			{"masks.f32", mask},
		} {
			if err := writeRawF32(filepath.Join(dir, d.name), d.v); err != nil {
				return nil, err
			}
		}
	}

	const numQ = 50 // masks are [1, 50, winFrames]
	if os.Getenv("WHO_DEBUG") != "" {
		if mem := encOut["memory"]; mem != nil {
			mf, _ := mem.toF32()
			dumpStats("encoder.memory", mf)
			dumpFrameDiff("encoder.memory", mf, 600, 256)
		}
		if fr := encOut["frames"]; fr != nil {
			ff, _ := fr.toF32()
			dumpStats("encoder.frames", ff)
			dumpFrameDiff("encoder.frames", ff, winFrames, 256)
		}
		dumpStats("encMel", encMel)
		dumpFrameDiff("encMel", encMel, frames, 23)
		dumpStats("presence", pres)
		dumpStats("mask", mask)
		above := 0
		for q := 0; q < numQ; q++ {
			if whoSigmoid(pres[q]) > whoPresenceThreshold {
				above++
			}
		}
		anyOn := 0
		for t := 0; t < frames; t++ {
			for q := 0; q < numQ; q++ {
				if whoSigmoid(mask[q*winFrames+t]) > whoMaskThreshold {
					anyOn++
					break
				}
			}
		}
		fmt.Printf("DEBUG presence>%.1f: %d/%d; frames with any mask>%.1f: %d/%d\n", whoPresenceThreshold, above, numQ, whoMaskThreshold, anyOn, frames)
		for q := 0; q < numQ && q < 10; q++ {
			fmt.Printf("DEBUG presence[%d]=%.4f\n", q, pres[q])
		}
	}
	// A query is a speaker where its presence is above the threshold; it talks
	// where its mask alone is above the mask threshold, frame by frame.
	type lane struct {
		id    int
		first int
		runs  [][2]int // [startFrame, endFrame)
	}
	var lanes []lane
	for q := 0; q < numQ; q++ {
		if whoSigmoid(pres[q]) <= whoPresenceThreshold {
			continue
		}
		l := lane{id: q, first: -1}
		inRun := false
		var start int
		for t := 0; t < frames; t++ {
			on := whoSigmoid(mask[q*winFrames+t]) > whoMaskThreshold
			if on && !inRun {
				inRun = true
				start = t
				if l.first < 0 {
					l.first = t
				}
			} else if !on && inRun {
				inRun = false
				l.runs = append(l.runs, [2]int{start, t})
			}
		}
		if inRun {
			l.runs = append(l.runs, [2]int{start, frames})
		}
		if len(l.runs) > 0 {
			lanes = append(lanes, l)
		}
	}

	// Speakers are numbered in order of first appearance.
	sort.Slice(lanes, func(i, j int) bool { return lanes[i].first < lanes[j].first })
	var turns []Turn
	for i := range lanes {
		for _, r := range lanes[i].runs {
			turns = append(turns, Turn{Speaker: i, Start: float64(r[0]) * whoStepS, End: float64(r[1]) * whoStepS})
		}
	}
	sort.Slice(turns, func(i, j int) bool {
		if turns[i].Start != turns[j].Start {
			return turns[i].Start < turns[j].Start
		}
		return turns[i].Speaker < turns[j].Speaker
	})

	return &Result{
		Duration:     float64(n) / 16000.0,
		SpeakerCount: len(lanes),
		Turns:        turns,
	}, nil
}
