package who

import (
	"math"
	"testing"
)

// refConv2D is an independent, explicitly-looped 2-D convolution reference
// (N=1, group=1, no bias). It deliberately avoids any flat-index decomposition
// so it cannot share a bug with the executor's index math.
func refConv2D(x []float32, H, W, C int, w []float32, M, KH, KW int, stH, stW, pdH, pdW, dlH, dlW int) []float32 {
	OH := (H+2*pdH-((KH-1)*dlH+1))/stH + 1
	OW := (W+2*pdW-((KW-1)*dlW+1))/stW + 1
	out := make([]float32, M*OH*OW)
	for m := 0; m < M; m++ {
		for i := 0; i < OH; i++ {
			for j := 0; j < OW; j++ {
				acc := float32(0)
				for c := 0; c < C; c++ {
					for ki := 0; ki < KH; ki++ {
						for kj := 0; kj < KW; kj++ {
							ii := i*stH + ki*dlH - pdH
							jj := j*stW + kj*dlW - pdW
							if ii < 0 || ii >= H || jj < 0 || jj >= W {
								continue
							}
							acc += x[(c*H+ii)*W+jj] * w[((m*C+c)*KH+ki)*KW+kj]
						}
					}
				}
				out[(m*OH+i)*OW+j] = acc
			}
		}
	}
	return out
}

// refConv1D is the 1-D analogue (N=1, group=1, no bias).
func refConv1D(x []float32, T, C int, w []float32, M, K int, st, pd, dl int) []float32 {
	OT := (T+2*pd-((K-1)*dl+1))/st + 1
	out := make([]float32, M*OT)
	for m := 0; m < M; m++ {
		for o := 0; o < OT; o++ {
			acc := float32(0)
			for c := 0; c < C; c++ {
				for k := 0; k < K; k++ {
					it := o*st + k*dl - pd
					if it < 0 || it >= T {
						continue
					}
					acc += x[c*T+it] * w[(m*C+c)*K+k]
				}
			}
			out[m*OT+o] = acc
		}
	}
	return out
}

func runConv(t *testing.T, xShape []int, xData []float32, wShape []int, wData []float32, attrs map[string]interface{}) *value {
	t.Helper()
	ex := &executor{vals: map[string]*value{}}
	ex.vals["x"] = f32Value(xShape, xData)
	ex.vals["w"] = f32Value(wShape, wData)
	n := nodeSpec{Op: "Conv", Name: "conv", Inputs: []string{"x", "w", ""}, Outputs: []string{"y"}, Attrs: attrs}
	if err := ex.opConv(&n); err != nil {
		t.Fatalf("opConv: %v", err)
	}
	return ex.vals["y"]
}

func expectF32(t *testing.T, got *value, wantShape []int, want []float32) {
	t.Helper()
	if !equalDims(got.shape, wantShape) {
		t.Fatalf("shape %v != want %v", got.shape, wantShape)
	}
	if len(got.f32) != len(want) {
		t.Fatalf("len %d != want %d", len(got.f32), len(want))
	}
	for i := range want {
		if math.Abs(float64(got.f32[i]-want[i])) > 1e-4 {
			t.Fatalf("out[%d] = %v, want %v", i, got.f32[i], want[i])
		}
	}
}

func rampData(n int, seed float32) []float32 {
	d := make([]float32, n)
	for i := range d {
		d[i] = float32(i)*0.137 + seed
	}
	return d
}

// TestConv2DStride1 exercises the unit-stride fast path.
func TestConv2DStride1(t *testing.T) {
	const H, W, C, M, K = 5, 6, 2, 3, 3
	x := rampData(1*C*H*W, 0.5)
	w := rampData(1*M*C*K*K, 0.25)
	attrs := map[string]interface{}{
		"kernel_shape": []int{K, K},
		"strides":      []int{1, 1},
		"pads":         []int{1, 1, 1, 1},
		"dilations":    []int{1, 1},
		"group":        float64(1),
	}
	got := runConv(t, []int{1, C, H, W}, x, []int{M, C, K, K}, w, attrs)
	OH := H + 2*1 - K + 1
	OW := W + 2*1 - K + 1
	want := refConv2D(x, H, W, C, w, M, K, K, 1, 1, 1, 1, 1, 1)
	expectF32(t, got, []int{1, M, OH, OW}, want)
}

// TestConv2DStride2 exercises the general path, whose flat-index decomposition
// previously ran descending and mis-mapped multi-dimensional positions.
func TestConv2DStride2(t *testing.T) {
	const H, W, C, M, K = 6, 7, 2, 3, 3
	x := rampData(1*C*H*W, 0.5)
	w := rampData(1*M*C*K*K, 0.25)
	attrs := map[string]interface{}{
		"kernel_shape": []int{K, K},
		"strides":      []int{2, 2},
		"pads":         []int{1, 1, 1, 1},
		"dilations":    []int{1, 1},
		"group":        float64(1),
	}
	got := runConv(t, []int{1, C, H, W}, x, []int{M, C, K, K}, w, attrs)
	OH := (H+2-K)/2 + 1
	OW := (W+2-K)/2 + 1
	want := refConv2D(x, H, W, C, w, M, K, K, 2, 2, 1, 1, 1, 1)
	expectF32(t, got, []int{1, M, OH, OW}, want)
}

// TestConv2DAsymmetric checks non-square kernels and unequal begin/end pads on
// the general path (stride 2 in H).
func TestConv2DAsymmetric(t *testing.T) {
	const H, W, C, M = 7, 5, 2, 2
	KH, KW := 3, 2
	// pads order is [beginH, beginW, endH, endW].
	pdHB, pdWB, pdHE, pdWE := 1, 0, 1, 1
	x := rampData(1*C*H*W, 0.75)
	w := rampData(1*M*C*KH*KW, 0.1)
	attrs := map[string]interface{}{
		"kernel_shape": []int{KH, KW},
		"strides":      []int{2, 1},
		"pads":         []int{pdHB, pdWB, pdHE, pdWE},
		"dilations":    []int{1, 1},
		"group":        float64(1),
	}
	got := runConv(t, []int{1, C, H, W}, x, []int{M, C, KH, KW}, w, attrs)
	OH := (H+pdHB+pdHE-KH)/2 + 1
	OW := (W+pdWB+pdWE-KW)/1 + 1
	want := refConv2DSplit(x, H, W, C, w, M, KH, KW, 2, 1, pdHB, pdWB, pdHE, pdWE, 1, 1)
	expectF32(t, got, []int{1, M, OH, OW}, want)
}

// refConv2DSplit mirrors refConv2D but with independent begin/end pads.
func refConv2DSplit(x []float32, H, W, C int, w []float32, M, KH, KW int, stH, stW, pdHB, pdWB, pdHE, pdWE, dlH, dlW int) []float32 {
	OH := (H+pdHB+pdHE-((KH-1)*dlH+1))/stH + 1
	OW := (W+pdWB+pdWE-((KW-1)*dlW+1))/stW + 1
	out := make([]float32, M*OH*OW)
	for m := 0; m < M; m++ {
		for i := 0; i < OH; i++ {
			for j := 0; j < OW; j++ {
				acc := float32(0)
				for c := 0; c < C; c++ {
					for ki := 0; ki < KH; ki++ {
						for kj := 0; kj < KW; kj++ {
							ii := i*stH + ki*dlH - pdHB
							jj := j*stW + kj*dlW - pdWB
							if ii < 0 || ii >= H || jj < 0 || jj >= W {
								continue
							}
							acc += x[(c*H+ii)*W+jj] * w[((m*C+c)*KH+ki)*KW+kj]
						}
					}
				}
				out[(m*OH+i)*OW+j] = acc
			}
		}
	}
	return out
}

// TestConv1DStrided exercises the 1-D general path (strided, as in the encoder
// frontend depthwise convolution).
func TestConv1DStrided(t *testing.T) {
	const T, C, M, K = 20, 3, 4, 5
	x := rampData(1*C*T, 0.3)
	w := rampData(1*M*C*K, 0.6)
	attrs := map[string]interface{}{
		"kernel_shape": []int{K},
		"strides":      []int{2},
		"pads":         []int{2, 2},
		"dilations":    []int{1},
		"group":        float64(1),
	}
	got := runConv(t, []int{1, C, T}, x, []int{M, C, K}, w, attrs)
	OT := (T+4-K)/2 + 1
	want := refConv1D(x, T, C, w, M, K, 2, 2, 1)
	expectF32(t, got, []int{1, M, OT}, want)
}

// TestConvDepthwise2D checks grouped (depthwise) 2-D convolution on the general
// path, where each output channel reads a single input channel.
func TestConvDepthwise2D(t *testing.T) {
	const H, W, C = 6, 6, 4 // group == C == M
	K := 3
	x := rampData(1*C*H*W, 0.2)
	w := rampData(1*C*1*K*K, 0.9)
	attrs := map[string]interface{}{
		"kernel_shape": []int{K, K},
		"strides":      []int{2, 2},
		"pads":         []int{1, 1, 1, 1},
		"dilations":    []int{1, 1},
		"group":        float64(C),
	}
	got := runConv(t, []int{1, C, H, W}, x, []int{C, 1, K, K}, w, attrs)
	OH := (H+2-K)/2 + 1
	OW := (W+2-K)/2 + 1
	// Depthwise reference: output channel m uses input channel m only.
	out := make([]float32, C*OH*OW)
	for m := 0; m < C; m++ {
		for i := 0; i < OH; i++ {
			for j := 0; j < OW; j++ {
				acc := float32(0)
				for ki := 0; ki < K; ki++ {
					for kj := 0; kj < K; kj++ {
						ii := i*2 + ki - 1
						jj := j*2 + kj - 1
						if ii < 0 || ii >= H || jj < 0 || jj >= W {
							continue
						}
						acc += x[(m*H+ii)*W+jj] * w[(m*K+ki)*K+kj]
					}
				}
				out[(m*OH+i)*OW+j] = acc
			}
		}
	}
	expectF32(t, got, []int{1, C, OH, OW}, out)
}
