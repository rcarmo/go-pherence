package cohereasrv2

import (
	"os"
	"runtime/pprof"
	"testing"

	"github.com/rcarmo/go-pherence/loader/audio"
)

func TestProfileEncode(t *testing.T) {
	wav := os.Getenv("PROF_WAV")
	if wav == "" {
		t.Skip("PROF_WAV not set")
	}
	f, err := os.Create("/tmp/encode.prof")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if err := pprof.StartCPUProfile(f); err != nil {
		t.Fatal(err)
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
	if _, err := m.encodeAudio(mel, frames, nil); err != nil {
		t.Fatal(err)
	}
	pprof.StopCPUProfile()
}
