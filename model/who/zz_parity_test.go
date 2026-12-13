package who

import (
	"encoding/json"
	"os"
	"testing"

	"github.com/rcarmo/go-pherence/loader/audio"
)

// TestParity runs the full Diarize pipeline on a WAV and (optionally) writes
// the turns as JSON for comparison against the Node SDK oracle. Gated on
// WHO_NATIVE_DIR (model dir) and WHO_WAV (audio); WHO_GO_OUT writes JSON.
func TestParity(t *testing.T) {
	dir := os.Getenv("WHO_NATIVE_DIR")
	wav := os.Getenv("WHO_WAV")
	if dir == "" || wav == "" {
		t.Skip("set WHO_NATIVE_DIR and WHO_WAV to run")
	}
	m, err := Load(dir)
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	samples, rate, err := audio.WAV(wav)
	if err != nil {
		t.Fatalf("wav: %v", err)
	}
	if rate != 16000 {
		t.Fatalf("parity harness expects 16 kHz input, got %d", rate)
	}
	res, err := m.Diarize(samples)
	if err != nil {
		t.Fatalf("diarize: %v", err)
	}

	type outTurn struct {
		Speaker int     `json:"speaker"`
		Start   float64 `json:"start"`
		End     float64 `json:"end"`
	}
	type outRes struct {
		File         string    `json:"file"`
		Duration     float64   `json:"duration"`
		SpeakerCount int       `json:"speakerCount"`
		Turns        []outTurn `json:"turns"`
	}
	o := outRes{File: wav, Duration: res.Duration, SpeakerCount: res.SpeakerCount}
	for _, tn := range res.Turns {
		o.Turns = append(o.Turns, outTurn{tn.Speaker, tn.Start, tn.End})
	}
	if out := os.Getenv("WHO_GO_OUT"); out != "" {
		b, _ := json.MarshalIndent(o, "", "  ")
		if err := os.WriteFile(out, append(b, '\n'), 0o644); err != nil {
			t.Fatalf("write: %v", err)
		}
	}
	t.Logf("duration=%.2f speakers=%d turns=%d", res.Duration, res.SpeakerCount, len(res.Turns))
	for _, tn := range res.Turns {
		t.Logf("  spk%d %.3f-%.3f", tn.Speaker, tn.Start, tn.End)
	}
}
