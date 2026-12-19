# Vulkan auxiliary-compute offload inventory (2026-12-20, CIX P1 / Mali-G720)

This records what can plausibly be moved to a GPU as an **auxiliary compute
unit** while CPU/SIMD keeps control flow, plus what was actually measured on
this host. It does not change backend defaults. The [backend selection
policy](../backends/backend-selection.md) remains: NVIDIA PTX first where
available, explicit Vulkan second, CPU SIMD third, scalar last.

## Host capability facts

- CIX P1 aarch64, 12 CPUs (Cortex-X4/A720), 62 GiB RAM.
- Mali-G720 MC10 through `panvk` / Mesa 26.1.6, Vulkan API 1.4.354.
- One 46.85 GiB `DEVICE_LOCAL` heap. Type 1 is
  `DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT`; there is no `HOST_CACHED` type.
- The driver reports `conformanceVersion 0.0.0.0` and warns that panvk is not a
  conformant implementation.
- `shaderInt8`, `shaderInt16`, `shaderInt64`, `shaderFloat16`,
  `timestampComputeAndGraphics` and subgroup control are reported.
- `VulkanInitIntegerDot()` refuses this device: the 4×8 packed feature exists,
  unsigned and signed acceleration flags are both 1, but **mixed signedness
  acceleration is 0**. The current Q8/Q5 mixed unsigned-weight × signed-input
  integer-dot contracts therefore cannot be enabled here.

Zero-copy itself is not the blocker. `NewVkSharedTensorArena` plus
`WithCPUWrite` and `VkF32Plan` already bind X/W/bias/out as offsets into one
buffer with no Upload/Download in the dispatch loop; see
[vulkan-panvk-inference-go-no-go-20261219.md](vulkan-panvk-inference-go-no-go-20261219.md).

## Measured realistic GEMM shapes

A second probe used the Cohere 2.0 encoder's real shapes from
`model/cohereasrv2/zz_gemmbench_test.go`: M=126 rows, with
K/N = 1280/1280 (qkv), 1280/3840 (gate+up) and 3840/1280 (down). All tensors
were resident in one shared arena. Five samples were taken with
`GOMAXPROCS=2 nice -n 10`, explicit device selection, and the uncached-host
opt-in. Medians:

| Shape | CPU SIMD | Vulkan tile16 | Vulkan tile32 | Vulkan tile64 | Best GPU / CPU |
|---|---:|---:|---:|---:|---:|
| qkv 126×1280×1280 | 14.9 ms | 87.5 ms | 45.6 ms | 76.6 ms | 3.1× slower |
| up 126×1280×3840 | 45.3 ms | 253.8 ms | 135.3 ms | 229.5 ms | 3.0× slower |
| down 126×3840×1280 | 46.5 ms | 298.4 ms | 159.5 ms | 238.2 ms | 3.4× slower |

Synthetic F32 drift was `6.4e-4` for qkv/up and `1.2e-2` for down, inside the
loose 0.05 sanity bound used by the probe. This is reduction-order sanity, not
a released-model acceptance threshold.

The opt-in benchmark is
`backends/vulkan/vulkan_aux_bench_test.go:BenchmarkVulkanAuxEncoderGemm`. Run
it deliberately with an explicit device; it skips by default:

```bash
GO_PHERENCE_DISABLE_NVIDIA=1 \
GO_PHERENCE_VULKAN_DEVICE='Mali-G720' \
GO_PHERENCE_VULKAN_ALLOW_UNCACHED_HOST=1 \
go test ./backends/vulkan -run '^$' \
  -bench '^BenchmarkVulkanAuxEncoderGemm$' -benchtime=5x -count=5
```

Conclusion: even at genuinely batched encoder geometry and with zero tensor
copies, panvk is about 3× slower than these NEON kernels. Tile32 is the best of
the available tiles; tile16 and tile64 are worse. Nothing here justifies
routing inference to this GPU as-is. Raw sample logs were deleted after the
medians were recorded.

## Offload candidate inventory

"Vulkan seam" means a validating wrapper or resident graph already exists;
it does not mean that model placement is enabled.

| Workload | Vulkan seam | Residency / shape | This host | Other-GPU potential |
|---|---|---|---|---|
| Dense F32 GEMV / GEMM | `VkLinearF32`, `VkGemvF32`, `VkF32Plan`, shared arena | Decode M=1 K/N≈1024–4096; encoder M=126 K/N up to 3840 | 3–33× slower than SIMD, including zero-copy | **High** on discrete/tensor-core GPUs if weights stay resident and epilogues fuse |
| Q8 symmetric-weight linear | `VkLinearQ8WeightF32` (F32 expansion); integer-dot Q8 path gated on mixed dot | 8-bit weights, F32 activations | Integer-dot path refused; F32 expansion still weight-bandwidth-bound | **High** where 4×8 integer dot is accelerated; needs an exact zero-point contract |
| Q5 grouped/decode4 | `VkLinearQ5*` family | 5-bit packed weights | Integer-dot variants refused; decode/expand variants remain | **High** on NVIDIA/Arc/RDNA-style dot acceleration; Mali needs unsigned correction |
| Attention scores / value | `VkAttentionScoresF32`, Whisper key32/score-ILP/unroll modes, `SgemmNN` seams | O(L²) scores plus KV cache | Not measured in this pass; small L is launch-bound | **High for long prefill** if KV stays device-resident and softmax/value fuse |
| Conv1D / Conv2D frontends | `VkConv*`, `VkConv2DCHW`, Whisper/Community graphs | Audio mel/feature stages | Existing opt-in graphs only; no new measurement | **Moderate**; useful when batched, not for tiny per-window calls |
| LSTM sequence / ResNet tower | `VkLSTMSequence`, Community-1 resident graph | Streaming chunks | Existing opt-in graph only | **Moderate**; recurrence limits overlap, better as a whole resident stage |
| RMSNorm / LayerNorm / SiLU / GELU / RoPE / vec-add | `VkRMSNorm*`, `VkSiLUMulF32`, `VkGELUTanhMulF32`, `VkRoPEPartialF32`, `VkVecAddF32` | Small elementwise or reduction kernels | Poor standalone; launch and memory traffic dominate | **Low alone**; worthwhile only fused into a producer/consumer kernel |
| Training/backprop wrappers | `vulkan_training_*` | Training tape/adjoints | Out of scope | Not an inference-auxiliary candidate |

For Cohere nano specifically, halving encoder dimensions to 768/2304 reduces
resident weight bytes but does not change the conclusion: the measured panvk
dispatch cost is far above the SIMD path, and decode M=1 is the worst case.

## Mali-specific integer-dot opportunity

The device advertises 4×8 packed integer dot with unsigned and signed
acceleration, but not mixed signedness. A small GLSL probe using
`dotPacked4x8EXT(uint, uint)` compiles and validates for `vulkan1.3`. That
means a Mali-viable path could be built by changing the quantisation contract
rather than abandoning integer dot:

- store weights as unsigned `qwu = qw + 128`;
- quantise activations per block as unsigned with scale `sx` and zero point `zx`;
- correct the dot as
  `sx*sw*(Σqx*qwu - 128*Σqx - zx*Σqwu + 128*zx*K)`;
  `Σqwu` is precomputed per output row and `Σqx` per activation block.

This needs a new `VulkanInitIntegerDot`-style mode that requires the unsigned
acceleration flag instead of the mixed one, exact overflow/rounding tests, and
released-fixture parity before it could enter any model path. It is a research
option, not current support.

## What an auxiliary-compute gate should require

For "other GPUs may be faster" to be actionable without regressing this host:

1. **Explicit placement.** Keep CPU ownership of graph/lifecycle. Select a
   device by an explicit config field (the speechjob `ProjectionBackend` /
   `ProjectionDevice` / `ProjectionBackendSHA256` pattern is a good precedent),
   not by silent auto-promotion.
2. **Per-kernel calibration.** Time decode GEMV, batched GEMM, and one fused
   elementwise stage against SIMD on the actual device/driver. Enable only the
   kernels that beat CPU by a clear margin (suggested: ≥1.5×), and record the
   result with device identity and backend hash.
3. **Residency and recycling.** `VkTensorArena` is monotonic with no per-tensor
   free. A long-running auxiliary session needs a pooled/ring arena or
   per-layer resident arenas, plus persistent plans to avoid descriptor churn.
4. **Asynchronous handoff.** Current `Forward`/`Run` calls wait on the fence.
   Auxiliary use needs a bounded queue and fence/syncobj reuse so CPU can do
   independent work while the GPU runs.
5. **Capability gates.** Reject software devices by default; require the
   uncached-host opt-in where `HOST_CACHED` is absent; require the exact
   integer-dot acceleration flag used by a given quant format; never silently
   fall back on device-lost/uncertain state.
6. **Numerical acceptance.** Synthetic drift bounds are not enough. Each
   offloaded model path keeps its released-fixture text/token parity gate and
   must fail closed if the GPU kernel changes rounding.

## Decision

Do not wire Vulkan into inference by default on CIX P1. The GPU is available as
an explicitly selected auxiliary unit on devices that pass calibration, and the
existing wrappers are a usable starting point. On this host the concrete wins
would require either a faster driver/device, a fused integer path with much
lower weight traffic, or a panthor shim that demonstrably beats SIMD on a
released fixture. The unsigned-dot correction above is the most promising
Mali-specific experiment, but it remains unimplemented and unvalidated.
