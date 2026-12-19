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

## Decision

Keep the panvk memory fix as a compatibility/correctness capability: it lets
`NewVkSharedTensorArena` and `TestVulkanNativeCPUAccessLinear` work on this
host. Do **not** enable Vulkan for inference by default and do **not** add a new
CLI/runtime env gate claiming acceleration. The current driver path is slower
than CPU SIMD at both tiny and large shapes, is non-conformant, and has no
`HOST_CACHED` memory type.

Revisit only if one of these changes:
- a conformant vendor driver exposes cached host memory and lower dispatch cost;
- a model path keeps weights/activations resident in Vulkan buffers across
  tokens, eliminating per-op host round trips;
- a panthor compute shim with explicit cache/coherency control beats SIMD on a
  released model fixture with unchanged numerical acceptance.

No source changes or durable artefacts were created by this probe beyond this
conclusion; the temporary benchmark, raw sample logs and any scratch outputs
were deleted.
