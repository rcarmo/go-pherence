package simd

import (
	"fmt"
	"math/rand"
	"testing"
)

// TestDotI8I8Parity checks the DotI8I8 dispatch (SVE2 ZSDOT on
// arm64+GOEXPERIMENT=simd, scalar elsewhere) against the portable scalar
// reference across sizes that straddle SVE vector boundaries and tails.
func TestDotI8I8Parity(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	sizes := []int{1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65,
		100, 127, 128, 129, 255, 256, 257, 511, 512, 1024, 4095, 4096}
	for _, n := range sizes {
		x := make([]int8, n)
		y := make([]int8, n)
		for i := range x {
			switch i % 4 {
			case 0:
				x[i] = int8(rng.Intn(256) - 128) // full int8 range
			case 1:
				x[i] = int8(rng.Intn(16)) // small positives
			case 2:
				x[i] = -128 // extreme negative
			default:
				x[i] = int8(rng.Intn(256) - 128)
			}
			y[i] = int8(rng.Intn(256) - 128)
		}
		got, ok := DotI8I8(x, y)
		if !ok {
			t.Fatalf("n=%d: ok=false, want true", n)
		}
		want := dotI8I8Scalar(x, y)
		if got != want {
			t.Fatalf("n=%d: got %d, want %d", n, got, want)
		}
	}
}

// TestDotI8I8OverflowParity forces int32 overflow; because int32 addition is
// associative modulo 2^32 the SVE and scalar accumulations must still agree.
func TestDotI8I8OverflowParity(t *testing.T) {
	const n = 200000 // 16384 * n exceeds int32
	x := make([]int8, n)
	y := make([]int8, n)
	for i := range x {
		x[i] = -128
		y[i] = -128
	}
	got, ok := DotI8I8(x, y)
	if !ok {
		t.Fatal("ok=false")
	}
	want := dotI8I8Scalar(x, y)
	if got != want {
		t.Fatalf("overflow parity: got %d, want %d", got, want)
	}
}

func TestDotI8I8InvalidInput(t *testing.T) {
	if _, ok := DotI8I8(nil, nil); ok {
		t.Error("empty inputs: ok=true, want false")
	}
	if _, ok := DotI8I8([]int8{1, 2}, []int8{1}); ok {
		t.Error("length mismatch: ok=true, want false")
	}
	if _, ok := DotI8I8([]int8{}, []int8{}); ok {
		t.Error("empty slices: ok=true, want false")
	}
}

var dotI8I8BenchSink int32

func BenchmarkDotI8I8(b *testing.B) {
	rng := rand.New(rand.NewSource(2))
	for _, n := range []int{256, 1024, 4096, 16384} {
		x := make([]int8, n)
		y := make([]int8, n)
		for i := range x {
			x[i] = int8(rng.Intn(256) - 128)
			y[i] = int8(rng.Intn(256) - 128)
		}
		b.Run(fmt.Sprintf("n=%d/dispatch", n), func(b *testing.B) {
			b.ReportAllocs()
			for i := 0; i < b.N; i++ {
				dotI8I8BenchSink, _ = DotI8I8(x, y)
			}
		})
		b.Run(fmt.Sprintf("n=%d/scalar", n), func(b *testing.B) {
			b.ReportAllocs()
			for i := 0; i < b.N; i++ {
				dotI8I8BenchSink = dotI8I8Scalar(x, y)
			}
		})
	}
	if dotI8I8BenchSink == 12345 { // keep the sink live
		b.Fatal("unreachable")
	}
}
