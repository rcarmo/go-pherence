package who

import (
	"testing"
)

// refBroadcastF32 is an independent broadcast reference: it decomposes each
// output index with the (flat/stride)%shape helper and maps right-aligned,
// skipping unit source dims.
func refBroadcastF32(src []float32, srcShape, dstShape []int) []float32 {
	n := prodDims(dstShape)
	dstStrides := rowStrides(dstShape)
	srcStrides := rowStrides(srcShape)
	off := len(dstShape) - len(srcShape)
	out := make([]float32, n)
	coord := make([]int, len(dstShape))
	for i := 0; i < n; i++ {
		decompose(i, dstShape, dstStrides, coord)
		srcOff := 0
		for d := 0; d < len(srcShape); d++ {
			if srcShape[d] != 1 {
				srcOff += coord[off+d] * srcStrides[d]
			}
		}
		out[i] = src[srcOff]
	}
	return out
}

func TestBroadcastF32(t *testing.T) {
	cases := [][2][]int{
		{{256}, {1, 600, 256}},       // tile (bias)
		{{256}, {600, 256}},          // tile
		{{1, 256}, {600, 256}},       // tile
		{{2, 1}, {2, 3}},             // non-tile: intra-row replication
		{{1}, {2, 3}},                // scalar fill
		{{1, 1, 256}, {1, 600, 256}}, // tile
		{{600, 256}, {1, 600, 256}},  // tile (leading broadcast)
		{{3, 1, 5}, {2, 3, 5}},       // general: leading broadcast dim
		{{4, 1, 3}, {4, 5, 3}},       // general: middle broadcast dim
		{{2, 3}, {2, 3}},             // identical
		{{5, 1, 1, 7}, {2, 5, 4, 7}}, // general multi-dim
	}
	for _, c := range cases {
		srcShape, dstShape := c[0], c[1]
		ns := prodDims(srcShape)
		src := make([]float32, ns)
		for i := range src {
			src[i] = float32(i)*0.5 + 1
		}
		b := &value{shape: srcShape, kind: 0, f32: src}
		got, err := broadcastF32(b, dstShape)
		if err != nil {
			t.Fatalf("broadcastF32 %v->%v: %v", srcShape, dstShape, err)
		}
		want := refBroadcastF32(src, srcShape, dstShape)
		if len(got) != len(want) {
			t.Fatalf("%v->%v: len %d != want %d", srcShape, dstShape, len(got), len(want))
		}
		for i := range want {
			if got[i] != want[i] {
				t.Fatalf("%v->%v: [%d] = %v, want %v", srcShape, dstShape, i, got[i], want[i])
			}
		}
	}
}

func TestBroadcastI64(t *testing.T) {
	srcShape, dstShape := []int{3}, []int{2, 3}
	src := []int64{7, 8, 9}
	b := &value{shape: srcShape, kind: 1, i64: src}
	got, err := broadcastI64(b, dstShape)
	if err != nil {
		t.Fatal(err)
	}
	want := []int64{7, 8, 9, 7, 8, 9}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("i64 broadcast [%d] = %d, want %d", i, got[i], want[i])
		}
	}
}

func TestElementwiseBinaryBroadcast(t *testing.T) {
	add := func(x, y float32) float32 { return x + y }
	mul := func(x, y float32) float32 { return x * y }

	// a [2,3] full + b [3] broadcast (tile path).
	a := &value{shape: []int{2, 3}, kind: 0, f32: []float32{1, 2, 3, 4, 5, 6}}
	b := &value{shape: []int{3}, kind: 0, f32: []float32{10, 20, 30}}
	res, err := elementwiseBinary(a, b, add, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	wantAdd := []float32{11, 22, 33, 14, 25, 36}
	for i := range wantAdd {
		if res.f32[i] != wantAdd[i] {
			t.Fatalf("add [%d] = %v, want %v", i, res.f32[i], wantAdd[i])
		}
	}

	// a [2,3] * b [2,1] (non-tile broadcast path).
	b2 := &value{shape: []int{2, 1}, kind: 0, f32: []float32{2, 3}}
	res2, err := elementwiseBinary(a, b2, mul, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	wantMul := []float32{2, 4, 6, 12, 15, 18}
	for i := range wantMul {
		if res2.f32[i] != wantMul[i] {
			t.Fatalf("mul [%d] = %v, want %v", i, res2.f32[i], wantMul[i])
		}
	}

	// First operand [3] broadcast, second [2,3] full (bFull path).
	res3, err := elementwiseBinary(b, a, add, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	// {10,20,30} broadcast to [2,3] = [10,20,30,10,20,30]; plus {1,2,3,4,5,6}
	// => [11,22,33,14,25,36] (same as the commutative first case).
	want3 := []float32{11, 22, 33, 14, 25, 36}
	for i := range want3 {
		if res3.f32[i] != want3[i] {
			t.Fatalf("bFull [%d] = %v, want %v", i, res3.f32[i], want3[i])
		}
	}
}
