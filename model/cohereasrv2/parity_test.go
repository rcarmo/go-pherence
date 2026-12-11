package cohereasrv2

import (
	"encoding/binary"
	"math"
	"os"
	"strings"
	"testing"
)

func readF32(t *testing.T, path string) []float32 {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Skipf("oracle %s not available: %v", path, err)
	}
	out := make([]float32, len(b)/4)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))
	}
	return out
}

func cmpTensor(t *testing.T, name string, got, want []float32) {
	t.Helper()
	if len(got) != len(want) {
		t.Errorf("%s: length mismatch got %d want %d", name, len(got), len(want))
		return
	}
	var maxD, sumD float64
	var maxAt int
	for i := range got {
		d := math.Abs(float64(got[i] - want[i]))
		sumD += d
		if d > maxD {
			maxD, maxAt = d, i
		}
	}
	mean := sumD / float64(len(got))
	t.Logf("%-14s mean=%.3e max=%.3e (at %d)", name, mean, maxD, maxAt)
	if maxD > 2e-2 {
		t.Errorf("%s: max abs diff %.3e exceeds tolerance", name, maxD)
	}
}

// TestEncoderParity feeds the HF reference mel (1003x128) into the Go encoder
// and compares every checkpoint against the torch oracle.
func TestEncoderParity(t *testing.T) {
	dir := os.Getenv("COHERE_MODEL_DIR")
	if dir == "" {
		dir = "/home/me/scratch/cohere-model"
	}
	mel := readF32(t, "/tmp/hf_mel.f32")
	frames := 1003
	if len(mel) != frames*MelBands {
		t.Fatalf("mel len %d != %d", len(mel), frames*MelBands)
	}
	m, err := Load(dir, true)
	if err != nil {
		t.Fatal(err)
	}
	taps := &encodeTaps{captureHidden: true}
	if _, err := m.encodeAudio(mel, frames, taps); err != nil {
		t.Fatal(err)
	}
	steps := taps.steps
	if steps != 126 {
		t.Fatalf("steps %d != 126", steps)
	}
	_ = steps
	cmpTensor(t, "subsampler", taps.sub, readF32(t, "/tmp/oracle_subsampler.f32"))
	cmpTensor(t, "hs9", taps.hs9, readF32(t, "/tmp/oracle_hs9.f32"))
	cmpTensor(t, "hs25", taps.hs25, readF32(t, "/tmp/oracle_hs25.f32"))

	lastPre := readF32(t, "/tmp/oracle_last_hidden.f32")
	lastPost := readF32(t, "/tmp/oracle_last_hidden.f32")
	// Decide whether the oracle's last_hidden is pre- or post-final-norm.
	var preMean, postMean float64
	for i := range taps.lastPreNorm {
		preMean += math.Abs(float64(taps.lastPreNorm[i] - lastPre[i]))
		postMean += math.Abs(float64(taps.lastPostNorm[i] - lastPost[i]))
	}
	t.Logf("last_hidden vs preNorm mean=%.3e vs postNorm mean=%.3e",
		preMean/float64(len(taps.lastPreNorm)), postMean/float64(len(taps.lastPreNorm)))

	cmpTensor(t, "ctcScores", taps.ctcScores, readF32(t, "/tmp/oracle_wts.f32"))
	cmpTensor(t, "boundary", taps.boundary, readF32(t, "/tmp/oracle_wbl.f32"))
}

// TestDecoderSequences compares greedy decode output token ids against the
// torch oracle sequence.
func TestDecoderSequences(t *testing.T) {
	dir := os.Getenv("COHERE_MODEL_DIR")
	if dir == "" {
		dir = "/home/me/scratch/cohere-model"
	}
	wantPath := "/tmp/oracle_sequences.txt"
	wantRaw, err := os.ReadFile(wantPath)
	if err != nil {
		t.Skipf("oracle sequences not available: %v", err)
	}
	var want []int32
	for _, f := range strings.Fields(string(wantRaw)) {
		var v int64
		for _, c := range f {
			if c >= '0' && c <= '9' {
				v = v*10 + int64(c-'0')
			}
		}
		want = append(want, int32(v))
	}
	mel := readF32(t, "/tmp/hf_mel.f32")
	m, err := Load(dir, false)
	if err != nil {
		t.Fatal(err)
	}
	session, err := m.encodeAudio(mel, 1003, nil)
	if err != nil {
		t.Fatal(err)
	}
	prompt := PromptIDs(62, false)
	t.Logf("prompt: %v", prompt)
	d := newDecoderState(len(m.dec))
	got, err := m.generate(d, session, prompt, nil)
	if err != nil {
		t.Fatalf("generate: %v", err)
	}
	// Oracle sequences = prompt(6) + generated + EOS. Strip prompt and EOS.
	gen := want[PromptLen:]
	if len(gen) > 0 && gen[len(gen)-1] == EOSTokenID {
		gen = gen[:len(gen)-1]
	}
	t.Logf("got  %d tokens: %v", len(got), got)
	t.Logf("want %d tokens: %v", len(gen), gen)
	n := len(gen)
	if len(got) < n {
		n = len(got)
	}
	mismatch := 0
	for i := 0; i < n; i++ {
		if got[i] != int(gen[i]) {
			if mismatch < 10 {
				t.Errorf("token %d: got %d want %d", i, got[i], gen[i])
			}
			mismatch++
		}
	}
	if mismatch > 0 {
		t.Errorf("%d/%d token mismatches", mismatch, len(gen))
	}
}
