package cohereasrv2

import (
	"os"
	"runtime/pprof"
	"testing"

	"github.com/rcarmo/go-pherence/loader/audio"
)

// TestProfileDecode profiles only the autoregressive decode phase (load and
// encode run beforehand, outside the profile window).
func TestProfileDecode(t *testing.T) {
	wav := os.Getenv("PROF_WAV")
	if wav == "" {
		t.Skip("PROF_WAV not set")
	}
	samples, _, err := audio.WAV(wav)
	if err != nil {
		t.Fatal(err)
	}
	m, err := Load("/home/me/scratch/cohere-model", false)
	if err != nil {
		t.Fatal(err)
	}
	mel := logMel(samples)
	frames := len(mel) / MelBands
	sess, err := m.encodeAudio(mel, frames, nil)
	if err != nil {
		t.Fatal(err)
	}
	f, err := os.Create("/tmp/decode.prof")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if err := pprof.StartCPUProfile(f); err != nil {
		t.Fatal(err)
	}
	d := newDecoderState(len(m.dec))
	prompt := PromptIDs(62, false) // en
	if _, err := m.generate(d, sess, prompt, nil); err != nil {
		t.Fatal(err)
	}
	pprof.StopCPUProfile()
}
