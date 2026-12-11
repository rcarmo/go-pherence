package cohereasrv2

import (
	"encoding/binary"
	"math"
	"os"
	"testing"

	"github.com/rcarmo/go-pherence/loader/audio"
)

// TestDumpMel is a debugging aid: with MEL_WAV and MEL_OUT set it writes the
// raw float32 log-mel matrix produced by logMel to MEL_OUT.
func TestDumpMel(t *testing.T) {
	wav, out := os.Getenv("MEL_WAV"), os.Getenv("MEL_OUT")
	if wav == "" || out == "" {
		t.Skip("MEL_WAV/MEL_OUT not set")
	}
	samples, rate, err := audio.WAV(wav)
	if err != nil {
		t.Fatal(err)
	}
	if rate != AudioSampleRate {
		t.Fatalf("sample rate %d != %d", rate, AudioSampleRate)
	}
	mel := logMel(samples)
	f, err := os.Create(out)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	buf := make([]byte, 4*len(mel))
	for i, v := range mel {
		binary.LittleEndian.PutUint32(buf[4*i:], math.Float32bits(v))
	}
	if _, err := f.Write(buf); err != nil {
		t.Fatal(err)
	}
	t.Logf("wrote %d frames x %d", len(mel)/MelBands, MelBands)
}
