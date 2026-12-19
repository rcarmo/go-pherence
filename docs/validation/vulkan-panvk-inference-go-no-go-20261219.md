# Vulkan/panvk inference acceleration: no-go on CIX P1 (2026-12-19)

Question: after fixing shared host arenas on panvk and inventorying the shader
ABI, can Vulkan accelerate inference on this host now?

Answer: **no**. Do not wire Vulkan into inference paths on this host.

## Scope and limits

This is a kernel-level go/no-go probe, not a released-model qualification. The
locally available checkpoints (Cohere ASR 2.0/nano, Who, Phi-4) have no
end-to-end Vulkan inference path in this tree; model-level Vulkan placement is
still explicitly experimental in `docs/backends/gpu-options.md`. We therefore
measured the existing Vulkan primitive wrappers against the SIMD runtime on the
same shapes. These results cannot establish full-request speed or quality, but
they are sufficient to reject a default inference offload: the GPU primitives
are already slower before any model-level orchestration is added.

Host: CIX P1, aarch64, Mali-G720 MC10, panvk (Mesa 26.1.6), Vulkan 1.4.354.
Go 1.27.4 linux/arm64. Runs used `GOMAXPROCS=2 nice -n 10`,
`GO_PHERENCE_DISABLE_NVIDIA=1`,
`GO_PHERENCE_VULKAN_DEVICE='Mali-G720'` and
`GO_PHERENCE_VULKAN_ALLOW_UNCACHED_HOST=1`. Five samples per benchmark; no
`benchstat` is installed, so only medians are reported and no confidence
interval is claimed.

## Measurements

| Kernel | Vulkan/panvk median | Go SIMD median | Ratio |
|---|---:|---:|---:|
| VecAdd, n=3584 | 302,375 ns/op | 4,342 ns/op | 69.6× slower |
| GEMV F32, 512×4096 | 2,350,534 ns/op | 680,176 ns/op | 3.45× slower |
| GEMV F32, 2048×4096 | 7,090,424 ns/op | 2,102,283 ns/op | 3.37× slower |

Commands:

```sh
go test ./backends/vulkan -run '^$' -bench '^BenchmarkVulkanVecAddF32$' -benchtime=100x -count=5
go test ./backends/simd/runtime -run '^$' -bench '^BenchmarkVecAdd$' -benchtime=100x -count=5
# Temporary in-package benchmark for VkGemvF32 at 512×4096 and 2048×4096,
# removed after the run; compared with BenchmarkGemvRowsThroughput/.../f32.
go test ./backends/simd/runtime -run '^$' -bench '^BenchmarkGemvRowsThroughput/rows_(512|2048)_cols_4096/f32$' -benchtime=10x -count=5
```

The SIMD vecadd set contains one cold outlier (9.18 µs) and the 512×4096 SIMD
GEMV set contains one outlier (5.81 ms); medians are unaffected. The Vulkan
measurements include dispatch and buffer round-trip cost, which is exactly what
an inference offload would pay unless weights are made persistently resident on
the GPU.

## Shared-arena zero-copy check

The objection was that the first benchmark used per-op host round trips. We
then ran a genuinely zero-copy projection: one `NewVkSharedTensorArena` held X,
W, bias and output; CPU writes happened once via `WithCPUWrite`; repeated
`VkLinearF32.Forward` and `VkF32Plan.Run` dispatched directly against arena
byte ranges with no Upload/Download in the timed loop. Shape was M=1,
K=N=4096 (64 MiB of resident weights). This is now an opt-in permanent
benchmark,
`BenchmarkVulkanSharedArenaLinearF32` in
`backends/vulkan/vulkan_shared_arena_bench_test.go`. A one-time CPU reference
check gave max absolute drift 0.0135 for F32 reduction order; the synthetic
sanity bound was 0.05, not a model acceptance threshold.

| Variant | Median ns/op | Effective MB/s |
|---|---:|---:|
| Direct tile16 | 107,088,375 | 626 |
| Plan tile16 | 108,234,264 | 599 |
| Direct tile32 | 119,344,371 | 562 |
| Plan tile32 | 117,814,812 | 566 |
| Direct tile64 | 413,807,473 | 155 |
| CPU `GemvRowsParallel` | 3,286,753 | ~20,000 |

Zero-copy works: descriptors bind offsets inside one shared allocation and no
tensor is copied per dispatch. It does not help here. The kernel reads 64 MiB of
weights per decode at roughly 0.6 GB/s, while CPU SIMD sustains about 20 GB/s;
persistent `VkF32Plan` descriptors do not change that. The 32×32 and 64×64
experimental tiles are slower still.

## Decision

Keep the panvk memory fix as a compatibility/correctness capability: it lets
`NewVkSharedTensorArena` and `TestVulkanNativeCPUAccessLinear` work on this
host. Do **not** enable Vulkan for inference by default and do **not** add a new
CLI/runtime env gate claiming acceleration. Both per-op round trips and fully
resident zero-copy arenas are slower than CPU SIMD here; the driver is
non-conformant and has no `HOST_CACHED` memory type.

Revisit only if one of these changes:
- a conformant vendor driver exposes cached host memory and lower dispatch cost;
- a quantised or fused Vulkan kernel reads materially less than 64 MiB per token;
- a panthor compute shim with explicit cache/coherency control beats SIMD on a
  released model fixture with unchanged numerical acceptance.

The durable artefact is the opt-in benchmark above plus this conclusion; raw
sample logs and the earlier temporary benchmark were deleted.
