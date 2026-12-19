package vulkan

import (
	"context"
	"math"
	"os"
	"strings"
	"testing"

	simd "github.com/rcarmo/go-pherence/backends/simd/runtime"
)

// BenchmarkVulkanAuxEncoderGemm is an opt-in audit of the shapes that dominate
// native Cohere encoder compute. X/W/bias/out live in one shared arena so no
// tensor is copied per dispatch. It is a device qualification probe, not an
// enablement gate by itself; see
// docs/validation/vulkan-aux-compute-offload-20261220.md.
func BenchmarkVulkanAuxEncoderGemm(b *testing.B) {
	if os.Getenv("GO_PHERENCE_VULKAN_DEVICE") == "" {
		b.Skip("set GO_PHERENCE_VULKAN_DEVICE to the authorised device")
	}
	if !VulkanInit() || !strings.Contains(VulkanDeviceName(), os.Getenv("GO_PHERENCE_VULKAN_DEVICE")) {
		b.Skip("device unavailable")
	}
	ctx := context.Background()
	fill := func(dst []float32, seed int) {
		for i := range dst {
			dst[i] = float32((i+seed)%17)*0.001 - 0.5
		}
	}
	// 2.0 encoder shapes from model/cohereasrv2/zz_gemmbench_test.go. Nano
	// uses the same geometry with K/N scaled down to 768/2304.
	for _, tc := range []struct {
		name                string
		rows, inDim, outDim int
	}{
		{"qkv_126x1280x1280", 126, 1280, 1280},
		{"up_126x1280x3840", 126, 1280, 3840},
		{"down_126x3840x1280", 126, 3840, 1280},
	} {
		rows, k, n := tc.rows, tc.inDim, tc.outDim
		capacity := rows*k*4 + n*k*4 + n*4 + rows*n*4 + 4096
		arena, err := NewVkSharedTensorArena(ctx, capacity)
		if err != nil {
			b.Fatal(err)
		}
		x, err := arena.AllocF32(ctx, rows, k)
		if err != nil {
			b.Fatal(err)
		}
		w, err := arena.AllocF32(ctx, n, k)
		if err != nil {
			b.Fatal(err)
		}
		bias, err := arena.AllocF32(ctx, n)
		if err != nil {
			b.Fatal(err)
		}
		out, err := arena.AllocF32(ctx, rows, n)
		if err != nil {
			b.Fatal(err)
		}
		xData, wData, biasData := make([]float32, rows*k), make([]float32, n*k), make([]float32, n)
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
		ref := make([]float32, rows*n)
		if !simd.GemmRowsParallel(ref, xData, wData, rows, n, k) {
			b.Fatal("CPU gemm rejected shape")
		}
		for r := 0; r < rows; r++ {
			for c := 0; c < n; c++ {
				ref[r*n+c] += biasData[c]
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
			b.Run(tc.name+"/"+variant.name, func(b *testing.B) {
				op, err := variant.new(ctx)
				if err != nil {
					b.Fatal(err)
				}
				defer op.Close()
				if err := op.Forward(ctx, out, x, w, bias); err != nil {
					b.Fatal(err)
				}
				got := make([]float32, rows*n)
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
				// Synthetic F32 reduction-order sanity bound, not a
				// released-model numerical acceptance threshold.
				if maxAbs > 5e-2 {
					b.Fatalf("drift %g", maxAbs)
				}
				b.SetBytes(int64((rows*k + n*k + rows*n) * 4))
				b.ReportAllocs()
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					if err := op.Forward(ctx, out, x, w, bias); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
		b.Run(tc.name+"/cpu", func(b *testing.B) {
			outCPU := make([]float32, rows*n)
			b.SetBytes(int64((rows*k + n*k + rows*n) * 4))
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if !simd.GemmRowsParallel(outCPU, xData, wData, rows, n, k) {
					b.Fatal("CPU gemm rejected shape")
				}
				for r := 0; r < rows; r++ {
					for c := 0; c < n; c++ {
						outCPU[r*n+c] += biasData[c]
					}
				}
			}
		})
		if err := arena.Close(); err != nil {
			b.Fatal(err)
		}
	}
}
