package cohereasrv2

import (
	"os"
	"runtime/pprof"
	"testing"
	"time"

	"github.com/rcarmo/go-pherence/loader/audio"
)

// TestProfileEncodeClean profiles encodeAudio ALONE — Load + mel happen before
// StartCPUProfile, unlike TestProfileEncode (zz_prof_test.go) whose window
// includes the one-time load-time bf16-widen + prepack. This is the clean way
// to attribute encodeAudio time. Gated by PROF_WAV.
func TestProfileEncodeClean(t *testing.T) {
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
	t0mel := time.Now()
	mel := logMel(samples)
	t.Logf("logMel wall = %v", time.Since(t0mel).Round(time.Millisecond))
	frames := len(mel) / MelBands
	t.Logf("wav=%s samples=%d melFrames=%d", wav, len(samples), frames)

	f, err := os.Create("/tmp/encode2.prof")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	profiling := os.Getenv("PROF_CPU") != ""
	if profiling {
		if err := pprof.StartCPUProfile(f); err != nil {
			t.Fatal(err)
		}
	}
	t0 := time.Now()
	if _, err := m.encodeAudio(mel, frames, nil); err != nil {
		if profiling {
			pprof.StopCPUProfile()
		}
		t.Fatal(err)
	}
	if profiling {
		pprof.StopCPUProfile()
	}
	t.Logf("encodeAudio wall = %v", time.Since(t0).Round(time.Millisecond))
}
