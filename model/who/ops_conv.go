package who

import (
	"fmt"

	simd "github.com/rcarmo/go-pherence/backends/simd/runtime"
)

// opConv performs direct convolution. Inputs: [X, W, B]. X is [N, C, *spatial]
// (rank 3 for 1-D, rank 4 for 2-D). W is [M, C/group, *kernel_shape]. B is the
// optional per-output-channel bias. Supports grouping, strides, dilation and
// explicit pads (auto_pad must be NOTSET or VALID in these graphs).
func (ex *executor) opConv(n *nodeSpec) error {
	x, err := ex.inAt(n, 0)
	if err != nil {
		return err
	}
	w, err := ex.inAt(n, 1)
	if err != nil {
		return err
	}
	b, err := ex.in(n, 2)
	if err != nil {
		return err
	}
	if x.kind != 0 || w.kind != 0 {
		return fmt.Errorf("who: Conv %q requires float32 input/weight", n.Name)
	}
	ks := attrInts(n.Attrs, "kernel_shape")
	st := attrInts(n.Attrs, "strides")
	pd := attrInts(n.Attrs, "pads")
	dl := attrInts(n.Attrs, "dilations")
	group := attrInt(n.Attrs, "group", 1)
	autoPad := attrString(n.Attrs, "auto_pad", "NOTSET")
	if len(ks) == 0 {
		return fmt.Errorf("who: Conv %q missing kernel_shape", n.Name)
	}
	sr := len(ks)
	// Defaults for strides/dilations/pads.
	if len(st) == 0 {
		st = make([]int, sr)
		for i := range st {
			st[i] = 1
		}
	}
	if len(dl) == 0 {
		dl = make([]int, sr)
		for i := range dl {
			dl[i] = 1
		}
	}
	if len(pd) == 0 {
		pd = make([]int, 2*sr)
	}
	if len(x.shape) != sr+2 {
		return fmt.Errorf("who: Conv %q input rank %d != spatial %d + 2", n.Name, len(x.shape), sr)
	}
	NN := x.shape[0]
	C := x.shape[1]
	inSpatial := x.shape[2:]
	M := w.shape[0]
	if C%group != 0 {
		return fmt.Errorf("who: Conv %q C=%d not divisible by group=%d", n.Name, C, group)
	}
	Cg := C / group // input channels per group
	Mg := M / group // output channels per group
	if M%group != 0 {
		return fmt.Errorf("who: Conv %q M=%d not divisible by group=%d", n.Name, M, group)
	}
	if len(w.shape) != sr+2 || w.shape[1] != Cg {
		return fmt.Errorf("who: Conv %q weight shape %v inconsistent (want [M=%d, Cg=%d, ks=%v])", n.Name, w.shape, M, Cg, ks)
	}
	padBegin := append([]int(nil), pd[:sr]...)
	padEnd := append([]int(nil), pd[sr:2*sr]...)
	if autoPad == "VALID" {
		for i := range padBegin {
			padBegin[i] = 0
			padEnd[i] = 0
		}
	} else if autoPad != "NOTSET" {
		return fmt.Errorf("who: Conv %q auto_pad %q unsupported", n.Name, autoPad)
	}
	// Output spatial size.
	outSpatial := make([]int, sr)
	for i := 0; i < sr; i++ {
		effK := (ks[i]-1)*dl[i] + 1
		outSpatial[i] = (inSpatial[i]+padBegin[i]+padEnd[i]-effK)/st[i] + 1
		if outSpatial[i] <= 0 {
			return fmt.Errorf("who: Conv %q output dim %d <= 0", n.Name, i)
		}
	}
	outShape := make([]int, 0, sr+2)
	outShape = append(outShape, NN, M)
	outShape = append(outShape, outSpatial...)
	out := make([]float32, prodDims(outShape))
	var bias []float32
	if b != nil {
		bias, err = b.toF32()
		if err != nil {
			return err
		}
		if len(bias) != M {
			return fmt.Errorf("who: Conv %q bias len %d != M %d", n.Name, len(bias), M)
		}
	}
	xStrides := stridesOf(x.shape)
	wStrides := stridesOf(w.shape)
	outStrides := stridesOf(outShape)
	inCoord := make([]int, sr)
	kCoord := make([]int, sr)
	kStrides := stridesOf(ks)

	// Fast path: unit stride, unit dilation. This covers the voice ResNet's
	// 3x3 convolutions and the encoder's 1-D convolutions, which dominate
	// runtime. The innermost loop streams contiguous output elements against
	// a broadcast weight via the shared SIMD scale-add kernel, with the
	// padding boundary handled by clipping the output range up front.
	if allOnes(st) && allOnes(dl) && (sr == 1 || sr == 2) {
		if sr == 1 {
			T := inSpatial[0]
			OT := outSpatial[0]
			K := ks[0]
			pad := padBegin[0]
			for nn := 0; nn < NN; nn++ {
				// Output channels are independent: channel m writes only the
				// disjoint slice out[nn*outStrides[0]+m*outStrides[1] : +OT], so
				// the channel loop parallelizes bit-identically across workers.
				parallelChunks(M, whoConvMinChan, func(mLo, mHi int) {
					for m := mLo; m < mHi; m++ {
						inBase := (m / Mg) * Cg
						outBase := nn*outStrides[0] + m*outStrides[1]
						if bias != nil {
							bv := bias[m]
							for op := 0; op < OT; op++ {
								out[outBase+op] = bv
							}
						}
						for c := 0; c < Cg; c++ {
							xChanBase := nn*xStrides[0] + (inBase+c)*xStrides[1]
							wBase := m*wStrides[0] + c*wStrides[1]
							for k := 0; k < K; k++ {
								wv := w.f32[wBase+k*kStrides[0]]
								oLo := pad - k
								if oLo < 0 {
									oLo = 0
								}
								oHi := T + pad - k
								if oHi > OT {
									oHi = OT
								}
								off := k - pad
								outSeg := out[outBase+oLo : outBase+oHi]
								if !simd.VecScaleAddTo(outSeg, outSeg, x.f32[xChanBase+oLo+off:xChanBase+oHi+off], wv) {
									for o := oLo; o < oHi; o++ {
										out[outBase+o] += x.f32[xChanBase+o+off] * wv
									}
								}
							}
						}
					}
				})
			}
			ex.set(n, f32Value(outShape, out))
			return nil
		}
		H, W := inSpatial[0], inSpatial[1]
		OH, OW := outSpatial[0], outSpatial[1]
		KH, KW := ks[0], ks[1]
		padH, padW := padBegin[0], padBegin[1]
		for nn := 0; nn < NN; nn++ {
			// Output channels are independent: channel m writes only the disjoint
			// slice out[nn*outStrides[0]+m*outStrides[1] : +OH*OW], so the channel
			// loop parallelizes bit-identically across workers, exactly as the 1-D
			// path above. The voice ResNet's 3x3 convs are 2-D and dominate the
			// voice-embedding graph, so this is what keeps the join from running
			// single-threaded.
			parallelChunks(M, whoConv2DMinChan, func(mLo, mHi int) {
				for m := mLo; m < mHi; m++ {
					inBase := (m / Mg) * Cg
					outBase := nn*outStrides[0] + m*outStrides[1]
					if bias != nil {
						bv := bias[m]
						for op := 0; op < OH*OW; op++ {
							out[outBase+op] = bv
						}
					}
					for c := 0; c < Cg; c++ {
						xChanBase := nn*xStrides[0] + (inBase+c)*xStrides[1]
						wBase := m*wStrides[0] + c*wStrides[1]
						for ki := 0; ki < KH; ki++ {
							iiOff := ki - padH
							wRow := wBase + ki*kStrides[0]
							for kj := 0; kj < KW; kj++ {
								wv := w.f32[wRow+kj*kStrides[1]]
								jLo := padW - kj
								if jLo < 0 {
									jLo = 0
								}
								jHi := W + padW - kj
								if jHi > OW {
									jHi = OW
								}
								for i := 0; i < OH; i++ {
									ii := i + iiOff
									if ii < 0 || ii >= H {
										continue
									}
									xRow := xChanBase + ii*xStrides[2]
									outRow := outBase + i*outStrides[2]
									// out[j] += wv * x[j+(kj-padW)] through the shared
									// SIMD scale-add kernel. dst aliases a, which is safe:
									// every element is read before it is written, both in
									// the NEON loop (load→FMA→store per chunk) and the
									// scalar fallback.
									off := kj - padW
									outSeg := out[outRow+jLo : outRow+jHi]
									if !simd.VecScaleAddTo(outSeg, outSeg, x.f32[xRow+jLo+off:xRow+jHi+off], wv) {
										for j := jLo; j < jHi; j++ {
											out[outRow+j] += x.f32[xRow+j+off] * wv
										}
									}
								}
							}
						}
					}
				}
			})
		}
		ex.set(n, f32Value(outShape, out))
		return nil
	}

	// General direct convolution. Loop order n, m, out-position, kernel, in-
	// channel. Each kernel tap's input offset and padding boundary are computed
	// once per (out-position, kernel-tap) pair and hoisted out of the channel
	// loop. Flat indices go through decompose — the row-major (flat/stride)%
	// shape form — because a descending rem/stride loop mis-maps positions as
	// soon as there is more than one spatial dimension.
	kTotal := prodDims(ks)
	outTotal := prodDims(outSpatial)
	outSpatialStrides := outStrides[2:]
	for nn := 0; nn < NN; nn++ {
		nBase := nn * xStrides[0]
		for m := 0; m < M; m++ {
			inBase := (m / Mg) * Cg
			acc0 := float32(0)
			if bias != nil {
				acc0 = bias[m]
			}
			outBase := nn*outStrides[0] + m*outStrides[1]
			mWBase := m * wStrides[0]
			for op := 0; op < outTotal; op++ {
				decompose(op, outSpatial, outSpatialStrides, inCoord)
				acc := acc0
				for kp := 0; kp < kTotal; kp++ {
					decompose(kp, ks, kStrides, kCoord)
					inRange := true
					inPos := 0
					for i := 0; i < sr; i++ {
						ip := inCoord[i]*st[i] + kCoord[i]*dl[i] - padBegin[i]
						if ip < 0 || ip >= inSpatial[i] {
							inRange = false
							break
						}
						inPos += ip * xStrides[i+2]
					}
					if !inRange {
						continue
					}
					xChanBase := nBase + inBase*xStrides[1] + inPos
					wBase := mWBase + kp
					for c := 0; c < Cg; c++ {
						acc += x.f32[xChanBase+c*xStrides[1]] * w.f32[wBase+c*wStrides[1]]
					}
				}
				out[outBase+op] = acc
			}
		}
	}
	ex.set(n, f32Value(outShape, out))
	return nil
}

// allOnes reports whether every element of xs is 1.
func allOnes(xs []int) bool {
	for _, x := range xs {
		if x != 1 {
			return false
		}
	}
	return true
}
