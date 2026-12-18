package who

import (
	"fmt"
	"math"
	"sort"
)

// stridesOf returns row-major strides for a shape.
func stridesOf(shape []int) []int {
	st := make([]int, len(shape))
	s := 1
	for i := len(shape) - 1; i >= 0; i-- {
		st[i] = s
		s *= shape[i]
	}
	return st
}

// decompose writes the row-major coordinates of a flat index into coord.
// shape and strides must be parallel; coord is reused across calls.
func decompose(flat int, shape, strides []int, coord []int) {
	for i := range coord {
		coord[i] = (flat / strides[i]) % shape[i]
	}
}

// opConstant returns the materialized tensor named by the "tensor" attribute.
func (ex *executor) opConstant(n *nodeSpec) error {
	tname, _ := n.Attrs["tensor"].(string)
	v, ok := ex.g.tensors[tname]
	if !ok {
		return fmt.Errorf("who: Constant %q references missing tensor %q", n.Name, tname)
	}
	ex.set(n, v)
	return nil
}

// opConstantOfShape builds a tensor of the given shape filled with a scalar.
func (ex *executor) opConstantOfShape(n *nodeSpec) error {
	shapeV, err := ex.inAt(n, 0)
	if err != nil {
		return err
	}
	dims, err := int64Input(shapeV, "shape")
	if err != nil {
		return err
	}
	shape := make([]int, len(dims))
	for i, d := range dims {
		shape[i] = int(d)
	}
	tname, _ := n.Attrs["value"].(string)
	fillV, ok := ex.g.tensors[tname]
	if !ok {
		return fmt.Errorf("who: ConstantOfShape %q references missing tensor %q", n.Name, tname)
	}
	total := prodDims(shape)
	switch fillV.kind {
	case 1: // int64 fill
		if len(fillV.i64) == 0 {
			return fmt.Errorf("who: ConstantOfShape %q fill tensor is empty", n.Name)
		}
		f := fillV.i64[0]
		out := make([]int64, total)
		for i := range out {
			out[i] = f
		}
		ex.set(n, i64Value(shape, out))
	case 0: // float32 fill
		if len(fillV.f32) == 0 {
			return fmt.Errorf("who: ConstantOfShape %q fill tensor is empty", n.Name)
		}
		f := fillV.f32[0]
		out := make([]float32, total)
		for i := range out {
			out[i] = f
		}
		ex.set(n, f32Value(shape, out))
	case 2: // bool fill
		if len(fillV.bools) == 0 {
			return fmt.Errorf("who: ConstantOfShape %q fill tensor is empty", n.Name)
		}
		f := fillV.bools[0]
		out := make([]bool, total)
		for i := range out {
			out[i] = f
		}
		ex.set(n, boolValue(shape, out))
	default:
		return fmt.Errorf("who: ConstantOfShape %q unknown fill kind", n.Name)
	}
	return nil
}

// opIdentity aliases its input. Values are immutable after production, so this
// is safe.
func (ex *executor) opIdentity(n *nodeSpec) error {
	v, err := ex.inAt(n, 0)
	if err != nil {
		return err
	}
	ex.set(n, v)
	return nil
}

// opShape emits the input's shape as an int64 tensor.
func (ex *executor) opShape(n *nodeSpec) error {
	v, err := ex.inAt(n, 0)
	if err != nil {
		return err
	}
	out := make([]int64, len(v.shape))
	for i, d := range v.shape {
		out[i] = int64(d)
	}
	ex.set(n, i64Value([]int{len(v.shape)}, out))
	return nil
}

// opCast converts a value to the dtype named by the "to" attribute (ONNX
// TensorProto.DataType: 1=FLOAT, 6=INT32, 7=INT64, 9=BOOL).
func (ex *executor) opCast(n *nodeSpec) error {
	v, err := ex.inAt(n, 0)
	if err != nil {
		return err
	}
	to := attrInt(n.Attrs, "to", 1)
	switch to {
	case 1, 10, 11: // FLOAT / FLOAT16 / DOUBLE
		f, err := v.toF32()
		if err != nil {
			return err
		}
		ex.set(n, f32Value(v.shape, f))
	case 6, 7: // INT32 / INT64
		i, err := v.toI64()
		if err != nil {
			return err
		}
		ex.set(n, i64Value(v.shape, i))
	case 9: // BOOL
		b, err := v.toBool()
		if err != nil {
			return err
		}
		ex.set(n, boolValue(v.shape, b))
	default:
		return fmt.Errorf("who: Cast %q unsupported target dtype %d", n.Name, to)
	}
	return nil
}

// opTranspose permutes axes according to the "perm" attribute.
// singleAxisSwap reports whether perm is the identity except for swapping
// positions i and j (i<j), returning them. This is the permutation shape of
// attention head rearrangements and [B,T,D]<->[B,D,T] transposes, which
// dominate the Who graphs; it unlocks the block-copy transpose fast path.
func singleAxisSwap(perm []int) (int, int, bool) {
	r := len(perm)
	i, j := -1, -1
	for k := 0; k < r; k++ {
		if perm[k] == k {
			continue
		}
		if i < 0 {
			i = k
		} else if j < 0 {
			j = k
		} else {
			return 0, 0, false
		}
	}
	if i < 0 || j < 0 {
		return 0, 0, false
	}
	if perm[i] != j || perm[j] != i {
		return 0, 0, false
	}
	return i, j, true
}

func (ex *executor) opTranspose(n *nodeSpec) error {
	v, err := ex.inAt(n, 0)
	if err != nil {
		return err
	}
	perm := attrInts(n.Attrs, "perm")
	if len(perm) == 0 {
		// default: reverse axes
		perm = make([]int, len(v.shape))
		for i := range perm {
			perm[i] = len(v.shape) - 1 - i
		}
	} else if len(perm) == len(v.shape) {
		// normalize negative
		for i, p := range perm {
			if p < 0 {
				perm[i] = p + len(v.shape)
			}
		}
	}
	if len(perm) != len(v.shape) {
		return fmt.Errorf("who: Transpose %q perm length %d != rank %d", n.Name, len(perm), len(v.shape))
	}
	outShape := make([]int, len(perm))
	for i, p := range perm {
		outShape[i] = v.shape[p]
	}
	total := prodDims(outShape)
	inStrides := stridesOf(v.shape)
	outStrides := stridesOf(outShape)
	// Map each output flat index to the input flat index via coordinate transfer.
	outFlat := func(coord []int) int {
		off := 0
		for i, c := range coord {
			off += c * inStrides[perm[i]]
		}
		return off
	}
	switch v.kind {
	case 0:
		out := make([]float32, total)
		r := len(perm)
		// Fast path: a permutation that swaps exactly two axes. When the swapped
		// pair has a contiguous inner tail (sj < r-1), that tail is a run of
		// contiguous floats in both layouts, so whole runs memcpy across instead
		// of computing coordinates per element. Bit-identical to the general path.
		if si, sj, ok := singleAxisSwap(perm); ok {
			if sj < r-1 {
				run := 1
				for k := sj + 1; k < r; k++ {
					run *= v.shape[k]
				}
				numRuns := total / run
				coord := make([]int, sj+1)
				for m := 0; m < numRuns; m++ {
					if m > 0 {
						d := sj
						for d >= 0 {
							coord[d]++
							if coord[d] < outShape[d] {
								break
							}
							coord[d] = 0
							d--
						}
					}
					inOff := 0
					for k := 0; k <= sj; k++ {
						ck := coord[k]
						if k == si {
							ck = coord[sj]
						} else if k == sj {
							ck = coord[si]
						}
						inOff += ck * inStrides[k]
					}
					copy(out[m*run:(m+1)*run], v.f32[inOff:inOff+run])
				}
				ex.set(n, f32Value(outShape, out))
				return nil
			}
			// sj == r-1: the last axis is swapped. When it is the trailing two
			// axes (si == r-2) this is a batched matrix transpose; the inner loop
			// reads contiguously and writes with a fixed stride.
			if si == r-2 && r >= 2 {
				xDim := v.shape[si]
				yDim := v.shape[sj]
				plane := xDim * yDim
				batch := total / plane
				for b := 0; b < batch; b++ {
					inBase := b * plane
					for x := 0; x < xDim; x++ {
						inRow := inBase + x*yDim
						outRow := b*plane + x
						for y := 0; y < yDim; y++ {
							out[outRow+y*xDim] = v.f32[inRow+y]
						}
					}
				}
				ex.set(n, f32Value(outShape, out))
				return nil
			}
		}
		coord := make([]int, len(outShape))
		for flat := 0; flat < total; flat++ {
			decompose(flat, outShape, outStrides, coord)
			out[flat] = v.f32[outFlat(coord)]
		}
		ex.set(n, f32Value(outShape, out))
	case 1:
		out := make([]int64, total)
		coord := make([]int, len(outShape))
		for flat := 0; flat < total; flat++ {
			decompose(flat, outShape, outStrides, coord)
			out[flat] = v.i64[outFlat(coord)]
		}
		ex.set(n, i64Value(outShape, out))
	default:
		return fmt.Errorf("who: Transpose %q unsupported kind %d", n.Name, v.kind)
	}
	return nil
}

// opReshape reinterprets the input with a new shape (input[1]).
func (ex *executor) opReshape(n *nodeSpec) error {
	v, err := ex.inAt(n, 0)
	if err != nil {
		return err
	}
	shapeV, err := ex.inAt(n, 1)
	if err != nil {
		return err
	}
	dims, err := int64Input(shapeV, "shape")
	if err != nil {
		return err
	}
	allowZero := attrInt(n.Attrs, "allowzero", 0) == 1
	newShape := make([]int, len(dims))
	infer := -1
	for i, d := range dims {
		switch {
		case d == -1:
			newShape[i] = -1
			infer = i
		case d == 0 && !allowZero:
			// copy from input
			if i < len(v.shape) {
				newShape[i] = v.shape[i]
			} else {
				return fmt.Errorf("who: Reshape %q zero-dim but input rank too small", n.Name)
			}
		default:
			newShape[i] = int(d)
		}
	}
	if infer >= 0 {
		known := 1
		for i, d := range newShape {
			if i != infer {
				known *= d
			}
		}
		total := v.numel()
		if known == 0 || total%known != 0 {
			return fmt.Errorf("who: Reshape %q cannot infer -1 dim", n.Name)
		}
		newShape[infer] = total / known
	}
	total := prodDims(newShape)
	if total != v.numel() {
		return fmt.Errorf("who: Reshape %q numel %d != input %d", n.Name, total, v.numel())
	}
	// Data is unchanged; only the shape view differs. Reuse the payload.
	switch v.kind {
	case 0:
		ex.set(n, f32Value(newShape, v.f32))
	case 1:
		ex.set(n, i64Value(newShape, v.i64))
	case 2:
		ex.set(n, boolValue(newShape, v.bools))
	}
	return nil
}

// normalizeAxes converts possibly-negative axis indices to positive and sorts
// with their original positions preserved for Unsqueeze/Squeeze/Concat/Split.
func normalizeAxes(axes []int, rank int) ([]int, error) {
	out := make([]int, len(axes))
	for i, a := range axes {
		if a < 0 {
			a += rank
		}
		if a < 0 || a >= rank {
			return nil, fmt.Errorf("axis %d out of range for rank %d", axes[i], rank)
		}
		out[i] = a
	}
	return out, nil
}

// opSqueeze removes size-1 dimensions at the given axes (input[1]).
func (ex *executor) opSqueeze(n *nodeSpec) error {
	v, err := ex.inAt(n, 0)
	if err != nil {
		return err
	}
	axesV, err := ex.inAt(n, 1)
	if err != nil {
		return err
	}
	rawAxes, err := int64Input(axesV, "axes")
	if err != nil {
		return err
	}
	drop := map[int]bool{}
	for _, a := range rawAxes {
		ai := int(a)
		if ai < 0 {
			ai += len(v.shape)
		}
		if ai < 0 || ai >= len(v.shape) {
			return fmt.Errorf("who: Squeeze %q axis %d out of range", n.Name, a)
		}
		if v.shape[ai] != 1 {
			return fmt.Errorf("who: Squeeze %q axis %d has size %d, not 1", n.Name, ai, v.shape[ai])
		}
		drop[ai] = true
	}
	newShape := make([]int, 0, len(v.shape))
	for i, d := range v.shape {
		if !drop[i] {
			newShape = append(newShape, d)
		}
	}
	ex.set(n, reshapeKind(v, newShape))
	return nil
}

// opUnsqueeze inserts size-1 dimensions at the given axes (input[1]).
func (ex *executor) opUnsqueeze(n *nodeSpec) error {
	v, err := ex.inAt(n, 0)
	if err != nil {
		return err
	}
	axesV, err := ex.inAt(n, 1)
	if err != nil {
		return err
	}
	rawAxes, err := int64Input(axesV, "axes")
	if err != nil {
		return err
	}
	rank := len(v.shape) + len(rawAxes)
	axes, err := normalizeAxes(toIntSlice(rawAxes), rank)
	if err != nil {
		return err
	}
	sort.Ints(axes)
	insert := map[int]bool{}
	for _, a := range axes {
		insert[a] = true
	}
	newShape := make([]int, 0, rank)
	next := 0
	for i := 0; i < rank; i++ {
		if insert[i] {
			newShape = append(newShape, 1)
		} else {
			newShape = append(newShape, v.shape[next])
			next++
		}
	}
	ex.set(n, reshapeKind(v, newShape))
	return nil
}

// reshapeKind reuses a value's payload under a new shape.
func reshapeKind(v *value, shape []int) *value {
	switch v.kind {
	case 0:
		return f32Value(shape, v.f32)
	case 1:
		return i64Value(shape, v.i64)
	case 2:
		return boolValue(shape, v.bools)
	}
	return v
}

func toIntSlice(xs []int64) []int {
	out := make([]int, len(xs))
	for i, x := range xs {
		out[i] = int(x)
	}
	return out
}

// opSlice extracts a sub-range. Inputs: [data, starts, ends, axes, steps].
func (ex *executor) opSlice(n *nodeSpec) error {
	v, err := ex.inAt(n, 0)
	if err != nil {
		return err
	}
	startsV, _ := ex.in(n, 1)
	endsV, _ := ex.in(n, 2)
	axesV, _ := ex.in(n, 3)
	stepsV, _ := ex.in(n, 4)
	starts, err := int64Input(startsV, "starts")
	if err != nil {
		return err
	}
	ends, err := int64Input(endsV, "ends")
	if err != nil {
		return err
	}
	rank := len(v.shape)
	var axes []int
	if axesV != nil {
		ax, err := int64Input(axesV, "axes")
		if err != nil {
			return err
		}
		axes, err = normalizeAxes(toIntSlice(ax), rank)
		if err != nil {
			return err
		}
	} else {
		axes = make([]int, len(starts))
		for i := range axes {
			axes[i] = i
		}
	}
	steps := make([]int, len(axes))
	for i := range steps {
		steps[i] = 1
	}
	if stepsV != nil {
		st, err := int64Input(stepsV, "steps")
		if err != nil {
			return err
		}
		for i := range steps {
			if i < len(st) {
				steps[i] = int(st[i])
			}
		}
	}
	if len(starts) != len(ends) || len(starts) != len(axes) {
		return fmt.Errorf("who: Slice %q inconsistent starts/ends/axes lengths", n.Name)
	}
	// Resolve each axis's [start, end, step] into an output index map.
	type axisSpec struct {
		idxs []int
	}
	specs := make([]axisSpec, rank)
	for i := range specs {
		specs[i].idxs = make([]int, v.shape[i])
		for j := range specs[i].idxs {
			specs[i].idxs[j] = j
		}
	}
	for k, ax := range axes {
		dim := v.shape[ax]
		start := int(starts[k])
		end := int(ends[k])
		step := steps[k]
		if start < 0 {
			start += dim
		}
		if end < 0 {
			end += dim
		}
		// clamp
		if step > 0 {
			if start < 0 {
				start = 0
			}
			if end > dim {
				end = dim
			}
		} else {
			if start > dim-1 {
				start = dim - 1
			}
			if end < -1 {
				end = -1
			}
		}
		var idxs []int
		if step > 0 {
			for i := start; i < end; i += step {
				idxs = append(idxs, i)
			}
		} else {
			for i := start; i > end; i += step {
				idxs = append(idxs, i)
			}
		}
		specs[ax].idxs = idxs
	}
	newShape := make([]int, rank)
	for i := range newShape {
		newShape[i] = len(specs[i].idxs)
	}
	total := prodDims(newShape)
	inStrides := stridesOf(v.shape)
	outStrides := stridesOf(newShape)
	// Innermost-axis step: when it is 1, every output run of
	// len(specs[rank-1].idxs) elements maps to a contiguous input range, so the
	// copy degenerates to a memcpy per run instead of a per-element gather
	// (decompose + rank-loop + indirection per element). Bit-identical: the same
	// values are copied, just block-wise.
	innerStep := 1
	for k, ax := range axes {
		if ax == rank-1 {
			innerStep = steps[k]
			break
		}
	}
	copySlice := func(dst, src []float32) {
		if innerStep == 1 {
			run := len(specs[rank-1].idxs)
			inStart := specs[rank-1].idxs[0]
			if rank == 1 {
				copy(dst[:run], src[inStart:inStart+run])
				return
			}
			coord := make([]int, rank-1)
			for {
				outFlatBase, inBase := 0, inStart
				for i := 0; i < rank-1; i++ {
					outFlatBase += coord[i] * outStrides[i]
					inBase += specs[i].idxs[coord[i]] * inStrides[i]
				}
				copy(dst[outFlatBase:outFlatBase+run], src[inBase:inBase+run])
				wrapped := false
				for i := rank - 2; i >= 0; i-- {
					coord[i]++
					if coord[i] < newShape[i] {
						break
					}
					coord[i] = 0
					if i == 0 {
						wrapped = true
					}
				}
				if wrapped {
					break
				}
			}
			return
		}
		coord := make([]int, rank)
		for flat := 0; flat < total; flat++ {
			decompose(flat, newShape, outStrides, coord)
			inOff := 0
			for i := 0; i < rank; i++ {
				inOff += specs[i].idxs[coord[i]] * inStrides[i]
			}
			dst[flat] = src[inOff]
		}
	}
	copySliceI64 := func(dst, src []int64) {
		coord := make([]int, rank)
		for flat := 0; flat < total; flat++ {
			decompose(flat, newShape, outStrides, coord)
			inOff := 0
			for i := 0; i < rank; i++ {
				inOff += specs[i].idxs[coord[i]] * inStrides[i]
			}
			dst[flat] = src[inOff]
		}
	}
	switch v.kind {
	case 0:
		out := make([]float32, total)
		copySlice(out, v.f32)
		ex.set(n, f32Value(newShape, out))
	case 1:
		out := make([]int64, total)
		copySliceI64(out, v.i64)
		ex.set(n, i64Value(newShape, out))
	default:
		return fmt.Errorf("who: Slice %q unsupported kind %d", n.Name, v.kind)
	}
	return nil
}

// opConcat concatenates inputs along the "axis" attribute.
func (ex *executor) opConcat(n *nodeSpec) error {
	axis := attrInt(n.Attrs, "axis", 0)
	first, err := ex.inAt(n, 0)
	if err != nil {
		return err
	}
	rank := len(first.shape)
	if axis < 0 {
		axis += rank
	}
	if axis < 0 || axis >= rank {
		return fmt.Errorf("who: Concat %q axis %d out of range", n.Name, axis)
	}
	// All inputs share shape except along axis; sum the axis dimension.
	axisSum := 0
	for i := 0; i < len(n.Inputs); i++ {
		in, err := ex.in(n, i)
		if err != nil {
			return err
		}
		if in == nil {
			continue
		}
		if len(in.shape) != rank {
			return fmt.Errorf("who: Concat %q rank mismatch", n.Name)
		}
		for d := 0; d < rank; d++ {
			if d != axis && in.shape[d] != first.shape[d] {
				return fmt.Errorf("who: Concat %q shape mismatch on dim %d", n.Name, d)
			}
		}
		axisSum += in.shape[axis]
	}
	newShape := make([]int, rank)
	copy(newShape, first.shape)
	newShape[axis] = axisSum
	total := prodDims(newShape)
	outer := prodDims(newShape[:axis])
	inner := prodDims(newShape[axis+1:])
	// Gather the non-nil inputs in order.
	var ins []*value
	for i := 0; i < len(n.Inputs); i++ {
		in, err := ex.in(n, i)
		if err != nil {
			return err
		}
		if in != nil {
			ins = append(ins, in)
		}
	}
	// For each outer block, concatenate the inputs' axis blocks (each is a
	// contiguous run of shape[axis]*inner elements within that outer block).
	switch first.kind {
	case 0:
		out := make([]float32, total)
		for o := 0; o < outer; o++ {
			dstBase := o * axisSum * inner
			for _, in := range ins {
				blk := in.shape[axis] * inner
				srcBase := o * in.shape[axis] * inner
				copy(out[dstBase:dstBase+blk], in.f32[srcBase:srcBase+blk])
				dstBase += blk
			}
		}
		ex.set(n, f32Value(newShape, out))
	case 1:
		out := make([]int64, total)
		for o := 0; o < outer; o++ {
			dstBase := o * axisSum * inner
			for _, in := range ins {
				blk := in.shape[axis] * inner
				srcBase := o * in.shape[axis] * inner
				copy(out[dstBase:dstBase+blk], in.i64[srcBase:srcBase+blk])
				dstBase += blk
			}
		}
		ex.set(n, i64Value(newShape, out))
	default:
		return fmt.Errorf("who: Concat %q unsupported kind %d", n.Name, first.kind)
	}
	return nil
}

// opSplit splits along the "axis" attribute into equal parts.
func (ex *executor) opSplit(n *nodeSpec) error {
	v, err := ex.inAt(n, 0)
	if err != nil {
		return err
	}
	num := attrInt(n.Attrs, "num_outputs", len(n.Outputs))
	axis := attrInt(n.Attrs, "axis", 0)
	if axis < 0 {
		axis += len(v.shape)
	}
	dim := v.shape[axis]
	if dim%num != 0 {
		return fmt.Errorf("who: Split %q axis dim %d not divisible by %d", n.Name, dim, num)
	}
	part := dim / num
	if len(n.Outputs) != num {
		return fmt.Errorf("who: Split %q outputs %d != num_outputs %d", n.Name, len(n.Outputs), num)
	}
	// Build each output as a view by copying. For f32 we can slice per row-block.
	switch v.kind {
	case 0:
		outer := prodDims(v.shape[:axis])
		inner := prodDims(v.shape[axis+1:])
		rowLen := inner // elements per (outer, axis-index)
		_ = rowLen
		blockLen := part * inner
		for oi := 0; oi < num; oi++ {
			outShape := make([]int, len(v.shape))
			copy(outShape, v.shape)
			outShape[axis] = part
			out := make([]float32, outer*blockLen)
			for o := 0; o < outer; o++ {
				srcBase := (o*dim + oi*part) * inner
				copy(out[o*blockLen:(o+1)*blockLen], v.f32[srcBase:srcBase+blockLen])
			}
			ex.vals[n.Outputs[oi]] = f32Value(outShape, out)
		}
	case 1:
		outer := prodDims(v.shape[:axis])
		inner := prodDims(v.shape[axis+1:])
		blockLen := part * inner
		for oi := 0; oi < num; oi++ {
			outShape := make([]int, len(v.shape))
			copy(outShape, v.shape)
			outShape[axis] = part
			out := make([]int64, outer*blockLen)
			for o := 0; o < outer; o++ {
				srcBase := (o*dim + oi*part) * inner
				copy(out[o*blockLen:(o+1)*blockLen], v.i64[srcBase:srcBase+blockLen])
			}
			ex.vals[n.Outputs[oi]] = i64Value(outShape, out)
		}
	default:
		return fmt.Errorf("who: Split %q unsupported kind %d", n.Name, v.kind)
	}
	return nil
}

// opExpand broadcasts the input to the shape given by input[1].
//
// The Who ONNX export occasionally mis-represents a Tile as an Expand, putting
// the repeat counts in the shape input instead of the output shape (e.g. the
// encoder frames assembly tiles a [1,1,256] frame by [1,2,1]). Those targets
// are not valid broadcasts of the input, so we detect that and fall back to
// Tile semantics; genuine broadcasts take the normal path.
func (ex *executor) opExpand(n *nodeSpec) error {
	v, err := ex.inAt(n, 0)
	if err != nil {
		return err
	}
	shapeV, err := ex.inAt(n, 1)
	if err != nil {
		return err
	}
	dims, err := int64Input(shapeV, "shape")
	if err != nil {
		return err
	}
	target := make([]int, len(dims))
	for i, d := range dims {
		target[i] = int(d)
	}
	if !validBroadcastTo(v.shape, target) {
		tiled, err := tileValue(v, target)
		if err != nil {
			return fmt.Errorf("who: Expand %q: %w", n.Name, err)
		}
		ex.set(n, tiled)
		return nil
	}
	if equalDims(v.shape, target) {
		ex.set(n, v)
		return nil
	}
	switch v.kind {
	case 0:
		bf, err := broadcastF32(v, target)
		if err != nil {
			return err
		}
		ex.set(n, f32Value(target, bf))
	case 1:
		bi, err := broadcastI64(v, target)
		if err != nil {
			return err
		}
		ex.set(n, i64Value(target, bi))
	default:
		return fmt.Errorf("who: Expand %q unsupported kind %d", n.Name, v.kind)
	}
	return nil
}

// validBroadcastTo reports whether xShape can be broadcast to target under
// right-aligned numpy rules: x must have no more dims than target, and each
// dim of x is either 1 or equal to the aligned target dim.
func validBroadcastTo(xShape, target []int) bool {
	if len(target) < len(xShape) {
		return false
	}
	off := len(target) - len(xShape)
	for i, xd := range xShape {
		td := target[off+i]
		if xd != td && xd != 1 {
			return false
		}
	}
	return true
}

// tileValue tiles v by the repeat counts in reps (ONNX Tile semantics). The
// output shape is v.shape * reps (right-aligned; missing leading dims of v are
// treated as 1), and each output element reads v at its coordinate modulo v's
// shape.
func tileValue(v *value, reps []int) (*value, error) {
	rank := len(v.shape)
	if len(reps) > rank {
		rank = len(reps)
	}
	lead := rank - len(v.shape)
	outShape := make([]int, rank)
	for i := 0; i < rank; i++ {
		xd := 1
		if i >= lead {
			xd = v.shape[i-lead]
		}
		if reps[i] <= 0 {
			return nil, fmt.Errorf("tile: non-positive rep %d on dim %d", reps[i], i)
		}
		outShape[i] = xd * reps[i]
	}
	n := 1
	for _, d := range outShape {
		n *= d
	}
	xStrides := stridesOf(v.shape)
	coord := make([]int, rank)
	switch v.kind {
	case 0:
		out := make([]float32, n)
		for flat := 0; flat < n; flat++ {
			rem := flat
			for i := rank - 1; i >= 0; i-- {
				coord[i] = rem % outShape[i]
				rem /= outShape[i]
			}
			xFlat := 0
			for j := 0; j < len(v.shape); j++ {
				xFlat += (coord[lead+j] % v.shape[j]) * xStrides[j]
			}
			out[flat] = v.f32[xFlat]
		}
		return f32Value(outShape, out), nil
	case 1:
		out := make([]int64, n)
		for flat := 0; flat < n; flat++ {
			rem := flat
			for i := rank - 1; i >= 0; i-- {
				coord[i] = rem % outShape[i]
				rem /= outShape[i]
			}
			xFlat := 0
			for j := 0; j < len(v.shape); j++ {
				xFlat += (coord[lead+j] % v.shape[j]) * xStrides[j]
			}
			out[flat] = v.i64[xFlat]
		}
		return i64Value(outShape, out), nil
	default:
		return nil, fmt.Errorf("tile: unsupported kind %d", v.kind)
	}
}

// opResize performs nearest-neighbor resampling (the encoder's upsample).
// Inputs: [X, roi, scales] (sizes input optional at index 3).
func (ex *executor) opResize(n *nodeSpec) error {
	v, err := ex.inAt(n, 0)
	if err != nil {
		return err
	}
	mode := attrString(n.Attrs, "mode", "nearest")
	if mode != "nearest" {
		return fmt.Errorf("who: Resize %q mode %q unsupported (only nearest)", n.Name, mode)
	}
	// Determine output shape: from sizes input (index 3) if present, else scales.
	var outShape []int
	if sizesV, _ := ex.in(n, 3); sizesV != nil {
		dims, err := int64Input(sizesV, "sizes")
		if err != nil {
			return err
		}
		outShape = toIntSlice(dims)
	} else {
		scalesV, err := ex.inAt(n, 2)
		if err != nil {
			return err
		}
		scales, err := scalesV.toF32()
		if err != nil {
			return err
		}
		if len(scales) != len(v.shape) {
			return fmt.Errorf("who: Resize %q scales rank %d != input rank %d", n.Name, len(scales), len(v.shape))
		}
		outShape = make([]int, len(v.shape))
		for i := range outShape {
			outShape[i] = int(math.Round(float64(v.shape[i]) * float64(scales[i])))
		}
	}
	if len(outShape) != len(v.shape) {
		return fmt.Errorf("who: Resize %q output rank mismatch", n.Name)
	}
	// nearest + asymmetric + floor: out[j] = in[floor(j * in_size / out_size)].
	inStrides := stridesOf(v.shape)
	outStrides := stridesOf(outShape)
	total := prodDims(outShape)
	// Precompute per-dim source index for each output coordinate.
	srcIdx := make([][]int, len(outShape))
	for d := 0; d < len(outShape); d++ {
		srcIdx[d] = make([]int, outShape[d])
		for j := 0; j < outShape[d]; j++ {
			s := (j * v.shape[d]) / outShape[d]
			if s >= v.shape[d] {
				s = v.shape[d] - 1
			}
			srcIdx[d][j] = s
		}
	}
	coord := make([]int, len(outShape))
	switch v.kind {
	case 0:
		out := make([]float32, total)
		for flat := 0; flat < total; flat++ {
			decompose(flat, outShape, outStrides, coord)
			inOff := 0
			for i := 0; i < len(outShape); i++ {
				inOff += srcIdx[i][coord[i]] * inStrides[i]
			}
			out[flat] = v.f32[inOff]
		}
		ex.set(n, f32Value(outShape, out))
	case 1:
		out := make([]int64, total)
		for flat := 0; flat < total; flat++ {
			decompose(flat, outShape, outStrides, coord)
			inOff := 0
			for i := 0; i < len(outShape); i++ {
				inOff += srcIdx[i][coord[i]] * inStrides[i]
			}
			out[flat] = v.i64[inOff]
		}
		ex.set(n, i64Value(outShape, out))
	default:
		return fmt.Errorf("who: Resize %q unsupported kind %d", n.Name, v.kind)
	}
	return nil
}
