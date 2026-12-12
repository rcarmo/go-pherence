package who

import (
	"fmt"
	"math"
)

// value is one tensor flowing through the graph executor. Exactly one of the
// data forms is populated, selected by kind: float32 (the common case), int64
// (shape and index tensors produced by Shape/Mod/Constant), or bool (masks
// produced by Equal). Shape is the logical tensor shape.
type value struct {
	shape []int
	kind  int // 0 = f32, 1 = i64, 2 = bool
	f32   []float32
	i64   []int64
	bools []bool
}

func f32Value(shape []int, data []float32) *value {
	return &value{shape: shape, kind: 0, f32: data}
}

func i64Value(shape []int, data []int64) *value {
	return &value{shape: shape, kind: 1, i64: data}
}

func boolValue(shape []int, data []bool) *value {
	return &value{shape: shape, kind: 2, bools: data}
}

// numel returns the element count.
func (v *value) numel() int {
	n := 1
	for _, d := range v.shape {
		n *= d
	}
	return n
}

// asF32 returns the float32 payload, or nil when the value is not f32.
func (v *value) asF32() []float32 {
	if v.kind != 0 {
		return nil
	}
	return v.f32
}

// asI64 returns the int64 payload, or nil.
func (v *value) asI64() []int64 {
	if v.kind != 1 {
		return nil
	}
	return v.i64
}

// asBool returns the bool payload, or nil.
func (v *value) asBool() []bool {
	if v.kind != 2 {
		return nil
	}
	return v.bools
}

// toF32 converts the value to float32 (used by Cast and mixed-type ops).
func (v *value) toF32() ([]float32, error) {
	switch v.kind {
	case 0:
		return v.f32, nil
	case 1:
		out := make([]float32, len(v.i64))
		for i, x := range v.i64 {
			out[i] = float32(x)
		}
		return out, nil
	case 2:
		out := make([]float32, len(v.bools))
		for i, b := range v.bools {
			if b {
				out[i] = 1
			}
		}
		return out, nil
	}
	return nil, fmt.Errorf("who: cannot convert value to float32")
}

// toBool converts the value to bool (nonzero is true).
func (v *value) toBool() ([]bool, error) {
	switch v.kind {
	case 2:
		return v.bools, nil
	case 0:
		out := make([]bool, len(v.f32))
		for i, x := range v.f32 {
			out[i] = x != 0
		}
		return out, nil
	case 1:
		out := make([]bool, len(v.i64))
		for i, x := range v.i64 {
			out[i] = x != 0
		}
		return out, nil
	}
	return nil, fmt.Errorf("who: cannot convert value to bool")
}

// toI64 converts the value to int64 (used by Slice bounds, Reshape shapes).
func (v *value) toI64() ([]int64, error) {
	switch v.kind {
	case 1:
		return v.i64, nil
	case 0:
		out := make([]int64, len(v.f32))
		for i, x := range v.f32 {
			out[i] = int64(x)
		}
		return out, nil
	case 2:
		out := make([]int64, len(v.bools))
		for i, b := range v.bools {
			if b {
				out[i] = 1
			}
		}
		return out, nil
	}
	return nil, fmt.Errorf("who: cannot convert value to int64")
}

// broadcastPair resolves two shapes under numpy broadcasting rules and returns
// the common shape. Shapes are right-aligned; a missing leading dimension is
// treated as 1 (broadcast). A rank-0 (scalar) shape broadcasts against everything.
func broadcastPair(a, b []int) ([]int, error) {
	rank := len(a)
	if len(b) > rank {
		rank = len(b)
	}
	out := make([]int, rank)
	for i := 0; i < rank; i++ {
		var ai, bi int
		if i >= rank-len(a) {
			ai = a[i-(rank-len(a))]
		} else {
			ai = 1
		}
		if i >= rank-len(b) {
			bi = b[i-(rank-len(b))]
		} else {
			bi = 1
		}
		if ai != bi && ai != 1 && bi != 1 {
			return nil, fmt.Errorf("who: cannot broadcast shapes %v and %v", a, b)
		}
		switch {
		case ai == 1:
			out[i] = bi
		default:
			out[i] = ai
		}
	}
	return out, nil
}

// broadcastIndex maps a flat index in the broadcasted result to the source
// index in a tensor of shape src broadcast to dst. Returns false when the
// source dimension is 1 (broadcast) — the caller then reads element 0.
func broadcastOffset(dst, src []int, flat int) (int, bool, error) {
	// Decompose flat into dst strides.
	strides := make([]int, len(dst))
	st := 1
	for i := len(dst) - 1; i >= 0; i-- {
		strides[i] = st
		st *= dst[i]
	}
	rem := flat
	coord := make([]int, len(dst))
	for i := range dst {
		coord[i] = rem / strides[i]
		rem %= strides[i]
	}
	// Map to src coordinates (right-aligned).
	srcOff := 0
	srcStride := 1
	si := len(src) - 1
	for di := len(dst) - 1; di >= 0; di-- {
		if si < 0 {
			break
		}
		c := coord[di]
		if src[si] == 1 {
			// broadcast: element 0
		} else {
			if c >= src[si] {
				return 0, false, fmt.Errorf("who: broadcast index out of range")
			}
			srcOff += c * srcStride
		}
		srcStride *= src[si]
		si--
	}
	return srcOff, true, nil
}

// elementwiseBinary applies op elementwise over two values with broadcasting.
// Both operands must share a kind; the result has that kind.
func elementwiseBinary(a, b *value, op func(x, y float32) float32, opI func(x, y int64) int64, opB func(x, y bool) bool) (*value, error) {
	shape, err := broadcastPair(a.shape, b.shape)
	if err != nil {
		return nil, err
	}
	n := 1
	for _, d := range shape {
		n *= d
	}
	switch a.kind {
	case 0:
		return elementwiseBinaryF32(a, b, shape, n, op)
	case 1:
		return elementwiseBinaryI64(a, b, shape, n, opI)
	case 2:
		return nil, fmt.Errorf("who: bool operands not supported for this binary op")
	}
	return nil, fmt.Errorf("who: unknown value kind %d", a.kind)
}

// elementwiseBinaryF32 applies op elementwise over a broadcast pair, reading
// full-size operands in place and only materializing whichever side broadcasts.
func elementwiseBinaryF32(a, b *value, shape []int, n int, op func(x, y float32) float32) (*value, error) {
	out := make([]float32, n)
	aFull := equalDims(a.shape, shape)
	bFull := equalDims(b.shape, shape)
	switch {
	case aFull && bFull:
		for i := 0; i < n; i++ {
			out[i] = op(a.f32[i], b.f32[i])
		}
	case aFull:
		bf, err := broadcastF32(b, shape)
		if err != nil {
			return nil, err
		}
		for i := 0; i < n; i++ {
			out[i] = op(a.f32[i], bf[i])
		}
	case bFull:
		af, err := broadcastF32(a, shape)
		if err != nil {
			return nil, err
		}
		for i := 0; i < n; i++ {
			out[i] = op(af[i], b.f32[i])
		}
	default:
		af, err := broadcastF32(a, shape)
		if err != nil {
			return nil, err
		}
		bf, err := broadcastF32(b, shape)
		if err != nil {
			return nil, err
		}
		for i := 0; i < n; i++ {
			out[i] = op(af[i], bf[i])
		}
	}
	return f32Value(shape, out), nil
}

// elementwiseBinaryI64 is the integer analogue of elementwiseBinaryF32.
func elementwiseBinaryI64(a, b *value, shape []int, n int, op func(x, y int64) int64) (*value, error) {
	out := make([]int64, n)
	aFull := equalDims(a.shape, shape)
	bFull := equalDims(b.shape, shape)
	switch {
	case aFull && bFull:
		for i := 0; i < n; i++ {
			out[i] = op(a.i64[i], b.i64[i])
		}
	case aFull:
		bi, err := broadcastI64(b, shape)
		if err != nil {
			return nil, err
		}
		for i := 0; i < n; i++ {
			out[i] = op(a.i64[i], bi[i])
		}
	case bFull:
		ai, err := broadcastI64(a, shape)
		if err != nil {
			return nil, err
		}
		for i := 0; i < n; i++ {
			out[i] = op(ai[i], b.i64[i])
		}
	default:
		ai, err := broadcastI64(a, shape)
		if err != nil {
			return nil, err
		}
		bi, err := broadcastI64(b, shape)
		if err != nil {
			return nil, err
		}
		for i := 0; i < n; i++ {
			out[i] = op(ai[i], bi[i])
		}
	}
	return i64Value(shape, out), nil
}

// rowStrides returns the row-major strides of shape.
func rowStrides(shape []int) []int {
	s := make([]int, len(shape))
	st := 1
	for i := len(shape) - 1; i >= 0; i-- {
		s[i] = st
		st *= shape[i]
	}
	return s
}

// tileRepeats reports how many times b's contiguous payload (length p) tiles
// the broadcast result shape, or ok=false when a genuine per-element broadcast
// is required. A pure tile is possible exactly when b's non-unit dimensions
// form a trailing block that matches shape's aligned dimensions, with every
// broadcast (unit) dimension leading — e.g. [256]→[1,600,256] tiles, but
// [2,1]→[2,3] does not (it would need intra-row replication).
func tileRepeats(bShape, shape []int, n, p int) (reps int, ok bool) {
	rank := len(shape)
	srcRank := len(bShape)
	if srcRank > rank || p <= 1 || n%p != 0 {
		return 0, false
	}
	f := srcRank
	for i, d := range bShape {
		if d != 1 {
			f = i
			break
		}
	}
	off := rank - srcRank
	for d := f; d < srcRank; d++ {
		if bShape[d] != shape[off+d] {
			return 0, false
		}
	}
	return n / p, true
}

func broadcastF32(b *value, shape []int) ([]float32, error) {
	bf, err := b.toF32()
	if err != nil {
		return nil, err
	}
	n := 1
	for _, d := range shape {
		n *= d
	}
	if equalDims(b.shape, shape) {
		return bf, nil
	}
	out := make([]float32, n)
	// Scalar fill: a single source element broadcasts to everything.
	if len(bf) == 1 {
		v := bf[0]
		for i := range out {
			out[i] = v
		}
		return out, nil
	}
	// Pure tile: replicate the contiguous payload with memcpy.
	if reps, ok := tileRepeats(b.shape, shape, n, len(bf)); ok {
		for m := 0; m < reps; m++ {
			copy(out[m*len(bf):(m+1)*len(bf)], bf)
		}
		return out, nil
	}
	// General broadcast: strides hoisted out of the element loop so nothing is
	// allocated per element.
	rank := len(shape)
	srcRank := len(b.shape)
	if srcRank > rank {
		return nil, fmt.Errorf("who: broadcast source rank %d exceeds %d", srcRank, rank)
	}
	dstStrides := rowStrides(shape)
	srcStrides := rowStrides(b.shape)
	off := rank - srcRank
	coord := make([]int, rank)
	for i := 0; i < n; i++ {
		rr := i
		for d := 0; d < rank; d++ {
			coord[d] = rr / dstStrides[d]
			rr -= coord[d] * dstStrides[d]
		}
		srcOff := 0
		for d := 0; d < srcRank; d++ {
			if b.shape[d] != 1 {
				srcOff += coord[off+d] * srcStrides[d]
			}
		}
		out[i] = bf[srcOff]
	}
	return out, nil
}

// broadcastI64 expands b to shape as int64.
func broadcastI64(b *value, shape []int) ([]int64, error) {
	bi, err := b.toI64()
	if err != nil {
		return nil, err
	}
	n := 1
	for _, d := range shape {
		n *= d
	}
	if equalDims(b.shape, shape) {
		return bi, nil
	}
	out := make([]int64, n)
	if len(bi) == 1 {
		v := bi[0]
		for i := range out {
			out[i] = v
		}
		return out, nil
	}
	if reps, ok := tileRepeats(b.shape, shape, n, len(bi)); ok {
		for m := 0; m < reps; m++ {
			copy(out[m*len(bi):(m+1)*len(bi)], bi)
		}
		return out, nil
	}
	rank := len(shape)
	srcRank := len(b.shape)
	if srcRank > rank {
		return nil, fmt.Errorf("who: broadcast source rank %d exceeds %d", srcRank, rank)
	}
	dstStrides := rowStrides(shape)
	srcStrides := rowStrides(b.shape)
	off := rank - srcRank
	coord := make([]int, rank)
	for i := 0; i < n; i++ {
		rr := i
		for d := 0; d < rank; d++ {
			coord[d] = rr / dstStrides[d]
			rr -= coord[d] * dstStrides[d]
		}
		srcOff := 0
		for d := 0; d < srcRank; d++ {
			if b.shape[d] != 1 {
				srcOff += coord[off+d] * srcStrides[d]
			}
		}
		out[i] = bi[srcOff]
	}
	return out, nil
}

func equalDims(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// prodDims returns the product of dims.
func prodDims(dims []int) int {
	n := 1
	for _, d := range dims {
		n *= d
	}
	return n
}

// frontDims returns the shape with the last dim removed (rows of a matrix).
func frontDims(shape []int) []int {
	if len(shape) == 0 {
		return nil
	}
	return shape[:len(shape)-1]
}

var _ = math.Copysign // keep math for future ops in this file
