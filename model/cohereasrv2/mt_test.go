package cohereasrv2

import "testing"

// TestMT19937ReferenceStream pins the dither RNG to the exact stream produced by
// the C reference (antirez/cohere-asr.c, audio.c uniform()). The mel frontend
// dither must match this bit-for-bit: tempering the pre-twist mix instead of the
// twisted state — a subtle porting bug — yields a completely different stream and
// shifts the log-mel enough to flip borderline decoder tokens.
func TestMT19937ReferenceStream(t *testing.T) {
	g := newMT19937(1000)
	want := [...]float32{
		0.318934619, 0.613561094, 0.441776693, 0.258037567,
		0.272414863, 0.626119494, 0.440999746, 0.365280211,
	}
	for i, w := range want {
		if got := g.uniform(); got != w {
			t.Fatalf("uniform()[%d] = %.9f, want %.9f", i, got, w)
		}
	}
}
