package cohereasrv2

import (
	"os"
	"testing"
	"time"

	"github.com/rcarmo/go-pherence/loader/audio"
)

// TestZZSegmentation replicates Transcribe's chunking on a WAV and times
// logMel+encodeAudio per segment, logging steps (t) to expose the packed-GEMM
// batch>=64 cliff (a segment with t<64 falls back to the slow blocked-FMA
// path). Gated by SEG_WAV. Scratch — remove before commit.
func TestZZSegmentation(t *testing.T) {
	wav := os.Getenv("SEG_WAV")
	if wav == "" {
		t.Skip("SEG_WAV not set")
	}
	pcm, _, err := audio.WAV(wav)
	if err != nil {
		t.Fatal(err)
	}
	m, err := Load("/home/me/scratch/cohere-model", false)
	if err != nil {
		t.Fatal(err)
	}
	limit := 35 * 16000
	window := 5 * 16000
	if window > limit/2 {
		window = limit / 2
	}
	processed, n := 0, len(pcm)
	total := n
	buf := pcm
	seg := 0
	for {
		count := n
		if count > limit {
			count = quietCut(buf, limit, window)
		}
		sound := false
		for i := 0; i < count; i++ {
			if buf[i] != 0 {
				sound = true
				break
			}
		}
		seg++
		if sound && count >= 320 {
			frames := count / 160
			st := (frames + 1) / 2
			st = (st + 1) / 2
			st = (st + 1) / 2
			t0 := time.Now()
			mel := logMel(buf[:count])
			tMel := time.Since(t0)
			t1 := time.Now()
			if _, err := m.encodeAudio(mel, frames, nil); err != nil {
				t.Fatal(err)
			}
			tEnc := time.Since(t1)
			t.Logf("seg=%d count=%d frames=%d steps=%d mel=%v encode=%v", seg, count, frames, st, tMel.Round(time.Millisecond), tEnc.Round(time.Millisecond))
		} else {
			t.Logf("seg=%d count=%d (skipped: sound=%v)", seg, count, sound)
		}
		processed += count
		if processed >= total {
			break
		}
		buf = buf[count:]
		n -= count
	}
}
