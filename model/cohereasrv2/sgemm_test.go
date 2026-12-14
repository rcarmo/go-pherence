package cohereasrv2

import "testing"

// TestSgemmNTOverwrite verifies sgemmNT overwrites its destination (beta=0
// semantics, matching the C reference's linear()) rather than accumulating into
// whatever was already there. The arm64 SgemmNT kernel accumulates by design, so
// the model wrapper clears the destination first; without that clear a second
// projection onto the same buffer would double-count.
func TestSgemmNTOverwrite(t *testing.T) {
	a := []float32{1, 2, 3, 4}         // 2x2
	b := []float32{1, 0, 0, 1}         // 2x2 identity
	c := []float32{100, 100, 100, 100} // pre-filled garbage
	sgemmNT(c, a, b, 2, 2, 2, 1, 2, 2, 2, 0, 0, nil)
	want := []float32{1, 2, 3, 4} // a @ I == a; garbage must be gone
	for i := range want {
		if c[i] != want[i] {
			t.Fatalf("c[%d] = %v, want %v (sgemmNT must overwrite, not accumulate)", i, c[i], want[i])
		}
	}
}
