package vulkan

import (
	"context"
	"math"
	"os"
	"strings"
	"testing"

	simd "github.com/rcarmo/go-pherence/backends/simd/runtime"
)

// BenchmarkVulkanSharedArenaLinearF32 is an opt-in zero-copy path check: all
// projection tensors live in one shared arena, CPU writes happen once via
// WithCPUWrite, and repeated dispatch never uploads/downloads a tensor. It is
// not a model-level performance gate; see
// docs/validation/vulkan-panvk-inference-go-no-go-20261219.md.
func BenchmarkVulkanSharedArenaLinearF32(b *testing.B) {
	if os.Getenv("GO_PHERENCE_VULKAN_DEVICE") == "" || os.Getenv("GO_PHERENCE_VULKAN_ALLOW_UNCACHED_HOST") != "1" {
		b.Skip("set GO_PHERENCE_VULKAN_DEVICE to the authorised device and GO_PHERENCE_VULKAN_ALLOW_UNCACHED_HOST=1")
	}
	if !VulkanInit() {
		b.Skip("no Vulkan")
	}
	if want := os.Getenv("GO_PHERENCE_VULKAN_DEVICE"); !strings.Contains(VulkanDeviceName(), want) {
		b.Skipf("device %q does not match %q", VulkanDeviceName(), want)
	}
	ctx := context.Background()
	fill := func(dst []float32, seed int) {
		for i := range dst {
			dst[i] = float32((i+seed)%17)*0.001 - 0.5
		}
	}
	const rows, cols, outDim = 1, 4096, 4096
	capacity := rows*cols*4 + outDim*cols*4 + outDim*4 + rows*outDim*4 + 4096
	arena, err := NewVkSharedTensorArena(ctx, capacity)
	if err != nil {
		b.Fatal(err)
	}
	defer func() {
		if err := arena.Close(); err != nil {
			b.Error(err)
		}
	}()
	x, err := arena.AllocF32(ctx, rows, cols)
	if err != nil {
		b.Fatal(err)
	}
	w, err := arena.AllocF32(ctx, outDim, cols)
	if err != nil {
		b.Fatal(err)
	}
	bias, err := arena.AllocF32(ctx, outDim)
	if err != nil {
		b.Fatal(err)
	}
	out, err := arena.AllocF32(ctx, rows, outDim)
	if err != nil {
		b.Fatal(err)
	}
	xData, wData, biasData := make([]float32, rows*cols), make([]float32, outDim*cols), make([]float32, outDim)
	fill(xData, 1)
	fill(wData, 3)
	fill(biasData, 5)
	if err := x.WithCPUWrite(ctx, func(v []float32) error { copy(v, xData); return nil }); err != nil {
		b.Fatal(err)
	}
	if err := w.WithCPUWrite(ctx, func(v []float32) error { copy(v, wData); return nil }); err != nil {
		b.Fatal(err)
	}
	if err := bias.WithCPUWrite(ctx, func(v []float32) error { copy(v, biasData); return nil }); err != nil {
		b.Fatal(err)
	}

	ref := make([]float32, rows*outDim)
	if !simd.GemvRowsParallel(ref, xData, wData, outDim, cols) {
		b.Fatal("CPU gemv rejected shape")
	}
	for n := 0; n < outDim; n++ {
		ref[n] += biasData[n]
	}
	check := func(b *testing.B) {
		got := make([]float32, rows*outDim)
		if err := out.Download(ctx, got); err != nil {
			b.Fatal(err)
		}
		maxAbs := float32(0)
		for i := range got {
			d := float32(math.Abs(float64(got[i] - ref[i])))
			if d > maxAbs {
				maxAbs = d
			}
		}
		// Loose synthetic sanity bound for F32 reduction order only; not a
		// released-model numerical acceptance threshold.
		if maxAbs > 5e-2 {
			b.Fatalf("zero-copy linear drift %g", maxAbs)
		}
	}

	for _, variant := range []struct {
		name string
		new  func(context.Context) (*VkLinearF32, error)
	}{
		{"tile16", NewVkLinearF32},
		{"tile32", NewVkLinearRegTileF32},
		{"tile64", NewVkLinearRegTile64F32},
	} {
		b.Run("direct/"+variant.name, func(b *testing.B) {
			op, err := variant.new(ctx)
			if err != nil {
				b.Fatal(err)
			}
			defer op.Close()
			if err := op.Forward(ctx, out, x, w, bias); err != nil {
				b.Fatal(err)
			}
			check(b)
			b.SetBytes(int64(rows * outDim * cols * 4))
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if err := op.Forward(ctx, out, x, w, bias); err != nil {
					b.Fatal(err)
				}
			}
		})
		b.Run("plan/"+variant.name, func(b *testing.B) {
			op, err := variant.new(ctx)
			if err != nil {
				b.Fatal(err)
			}
			defer op.Close()
			stage, err := op.Stage(ctx, out, x, w, bias)
			if err != nil {
				b.Fatal(err)
			}
			plan, err := NewVkF32Plan(ctx, []VkF32Stage{stage})
			if err != nil {
				b.Fatal(err)
			}
			defer plan.Close()
			if err := plan.Run(ctx); err != nil {
				b.Fatal(err)
			}
			check(b)
			b.SetBytes(int64(rows * outDim * cols * 4))
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if err := plan.Run(ctx); err != nil {
					b.Fatal(err)
				}
			}
		})
	}

	b.Run("cpu", func(b *testing.B) {
		outCPU := make([]float32, rows*outDim)
		b.SetBytes(int64(rows * outDim * cols * 4))
		b.ReportAllocs()
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			if !simd.GemvRowsParallel(outCPU, xData, wData, outDim, cols) {
				b.Fatal("CPU gemv rejected shape")
			}
			for n := 0; n < outDim; n++ {
				outCPU[n] += biasData[n]
			}
		}
	})
}
