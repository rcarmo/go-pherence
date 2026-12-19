package cohereasrv2

import "testing"

// TestTranscribeProcessesAllChunks is a regression test for the segment chunk
// loop in Transcribe. The loop used to break on `processed >= n`, comparing the
// cumulative processed-sample count against the *shrinking* remainder n; the two
// cross at the midpoint, so any input needing more than one chunk was silently
// truncated to roughly half its length (a 7-minute clip stopped at 252 s, a
// 103-minute episode at 52 min). Single-chunk inputs (<= 35 s) were unaffected,
// which is why every short parity fixture passed.
//
// It feeds 180 s of silence: the per-chunk sound check skips encoder/decode for
// silent chunks, so no model weights are touched and a zero-value Model is
// enough. All six <=35 s chunks must be counted; the bug stopped at four.
func TestTranscribeProcessesAllChunks(t *testing.T) {
	const sec = 180
	pcm := make([]float32, sec*AudioSampleRate) // zeros: sound check skips inference
	var m Model
	_, st, err := m.Transcribe(pcm, nil)
	if err != nil {
		t.Fatalf("Transcribe: %v", err)
	}
	limitSamples := 35 * AudioSampleRate
	want := (len(pcm) + limitSamples - 1) / limitSamples // ceil(180/35) = 6
	if st.Segments < want {
		t.Errorf("Transcribe counted %d segments, want >= %d for %d s of audio (chunk loop truncated)", st.Segments, want, sec)
	}
	if st.AudioSec < float64(sec)-0.5 || st.AudioSec > float64(sec)+0.5 {
		t.Errorf("AudioSec = %v, want %d", st.AudioSec, sec)
	}
}
