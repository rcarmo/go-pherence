# Supported models and formats

This page tracks model architecture and weight-format support. The top-level README stays high-level; detailed backend and validation state lives under `docs/`.

## Needle implementation in progress

[Needle 3 and Needle 2](../../model/needle/README.md) have a native FP32 language-model trunk, token-ID generation and full-trunk/LoRA training with upstream small-model logits/loss/gradient parity. Dense forward/backward products use amd64/ARM64 SIMD dispatch. This is not yet full Needle application support: packed-only storage/full hot-path vectorisation, Needle 2 quantized heads, broader tool-use qualification, dataset-level head training/calibration, full SIMD coverage and real-model performance qualification remain pending. Bounded Needle and SIMD correctness tests now pass natively on ARM64 ([report](../validation/needle-native-arm64-20260920.md)). Needle 3 `.cact` records and embedded BPE load into a bounded decoded-weight A8/KV8 reference path with text-file CLI support; opt-in hybrid direct CQ projections also pass bounded released-model smoke tests on Intel and ARM ([report](../validation/needle-packed-real-model-20260920.md)), but retain decoded tensors and are slower in current measurements. Bounded incremental decoding caches KV, convolution and engram history with per-prefix parity; global-context eviction remains unsupported. Needle 3 CQ-W4/A8/KV8 STE, AB-scaled weights/gradients, padding-aware auxiliary head inference and nested depth slicing have upstream parity fixtures; computation uses dequantized weights, not packed kernels. Reduced-depth slicing of AB-scaled models is explicitly unsupported. Frozen-trunk head training and admissible source half-width slicing are implemented with FP32/CQ upstream numerical checks; see the [objectives, formats and restrictions](../guides/needle-head-training.md). Bounded schema-constrained `GenerateTools` / `-mode tools` emits calls without executing them; the [tool-call guide](../guides/needle-tool-calls.md) defines the strict schema subset and budgets.

## Performance snapshot

| Model | Arch | Format | GPU tok/s | CPU tok/s |
|---|---|---|---|---|
| **Qwen2.5-7B** | qwen2 | MLX 4-bit | **~120–158** | 1.1 |
| **SmolLM2-135M** | llama | BF16 | **86** | 35.5 |
| **Gemma3-1B** | gemma3 | MLX 4-bit | **~72** | 4.9 |
| **Qwen2.5-7B** | qwen2 | GPTQ 4-bit | **51** | 0.9 |
| **Qwen2.5-0.5B** | qwen2 | MLX 4-bit | **31** | 7.2 |
| **Qwen3-0.6B** | qwen3 | MLX 4-bit | **25** | 7.2 |
| **Gemma4-E2B** | gemma4 | MLX 4-bit | **~21–22** | — |
| **Qwen3-30B MoE** | qwen3_moe | MLX 4-bit | **~5.2 cold / ~5.5 warm** | 0.6 |

RTX 3060 12GB + i7-12700 6-core. Pure Go, zero CGo. Short-run decode rates vary with prompt length, route-set warmth, and VRAM headroom.

Qwen3 MoE uses native router softmax/top-k and selected-expert execution; optional REAP metadata can mask pruned experts before routing. The GGUF path understands Qwen3Next hybrid attention/SSM metadata, keeps supported quantised matrices packed, and can attach TurboQuant caches only to layers that own autoregressive K/V.

Use `make gguf-ci-qwen36-reap` for the pinned local Qwen3.6 REAP/TurboQuant gate. It checks metadata, tensor/layout readiness, one-token generation, SIMD rotation, KV/scratch accounting and benchmark counters. The detailed checkpoint investigation lives in [Qwen3.6 MTP](qwen36-mtp.md); TurboQuant policy and byte accounting live in [TurboQuant](../backends/turboquant.md).

## Architecture support

[ModernBERT-large](../../model/modernbert/README.md) has a native FP32 encoder with strict safetensor/config loading, tokenizer special-token validation, full/sliding bidirectional attention, local/global RoPE and GeGLU. Tiny all-layer and released layers 0/13/27/final outputs match pinned Transformers; warm `Session.ForwardInto` is zero-allocation. The [validation record](../validation/modernbert-native-20260920.md) separates Intel released-model evidence from native ARM tiny-fixture execution. Task heads, training and quantization remain separate work.

[Laya](../../model/laya/README.md) composes that encoder with its typed choice/score/Noul decision transformer, marker scorer, calibration and action head. Exact sequences, raw released logits and public response assembly match the pinned upstream checkpoint, and warm session inference is zero-allocation. See the [native validation record](../validation/laya-native-20260920.md). Training/RL and quantized heads are not implemented.

[Bespoke Nimble 9B](../../model/nimble/README.md) has native ordered enum/boolean prompt construction, strict answer-code admission, Qwen3.5 hybrid execution, independent per-field state and candidate-only LM-head scoring. The pinned merged BF16 checkpoint matches representative released enum/boolean decisions; the 233-token choice logits are within 0.1 of Transformers. See the [validation record](../validation/nimble-native-20260921.md). The path is currently CPU- and memory-heavy, and upstream quality/calibration claims are not re-run.

[Mapika Decider 0.8B](../../model/decider/README.md) uses the same native Qwen3.5 hybrid runtime with tied embedding/head candidate projection. Ordered Choice, Noul and isolated Score requests reproduce the released prompt tokens and BF16 logits within 0.12; state-first independent scoring is supported, while schema caching, packed questions, FP8, vision and training remain outside the native surface. See the [validation record](../validation/decider-native-20260921.md).

[OpenJEV 0.8B](../../model/openjev/README.md) adds the released three-class sequence head to native Qwen3.5 for text NLI, reranking and reference grading. Four pinned BF16 rows match exact prompt tokens and logits within 0.12. Vision, larger checkpoints, latent MLP heads and shared-prefix batching remain outside the supported surface; see the [validation record](../validation/openjev-native-20260921.md).

| Architecture | Models | Formats | Status |
|---|---|---|---|
| **llama** | SmolLM2, LLaMA 3.x | BF16, F16, F32 | ✅ |
| **qwen2** | Qwen2.5 0.5B–7B | MLX 4-bit, GPTQ 4-bit | ✅ |
| **qwen3** | Qwen3 0.6B+ | MLX 4-bit, BF16 | ✅ |
| **qwen3_5_text** | Qwen3.5 hybrid text, Bespoke Nimble 9B, Mapika Decider 0.8B, OpenJEV 0.8B | HF safetensors BF16, MLX 4-bit | ✅ native hybrid linear/full attention; task packages provide pinned prompt, candidate-head or sequence-head contracts |
| **qwen3_moe** | Qwen3-30B-A3B MoE, Qwen3.6 REAP-pruned MoE route masks | MLX 4-bit; GGUF Q4_K/Q6_K REAP checkpoints | ✅ pure Go/SIMD MoE routing + optional static REAP expert masks; native GGUF inspect/smoke/bench/validation via `cmd/models/ggufinspect`, `cmd/models/ggufsmoke`, and `make gguf-ci-qwen36-reap`, including required SIMD rotation readiness plus TurboQuant KV/scratch/aggregate assertions |
| **gemma3** | Gemma 3 1B+ | MLX 4-bit, BF16 | ✅ |
| **gemma4** | Gemma 4 E2B+ | MLX 4-bit | ✅ |
| **lfm2_moe** | LFM2.5-8B-A1B hybrid conv/attention MoE | HF safetensors BF16 | 🧭 metadata/inspect coverage; runtime not implemented |
| **qwen3_tts** | Qwen3-TTS 0.6B/1.7B speech synthesis | HF safetensors + Qwen tokenizer + speech tokenizer | 🧪 CustomVoice Talker first-token and Decoder12Hz/24 kHz WAV CPU slices implemented; CodePredictor, multi-frame synthesis, released parity, NVIDIA and streaming pending |
| **pocket_tts** | Kyutai Pocket TTS speech synthesis/training | HF safetensors + Unigram tokenizer + Mimi codec | 🧪 Native Go/SIMD preset-voice inference, raw-audio Mimi encoding, streaming chunks and WAV CLI pass released parity and zero-allocation amd64 warm execution; direct upstream one-row loss/all-gradient parity, full-model AdamW/EMA/resume, exact LSD minimal-stop-gradient, transformer/conditioning backward, request-owned allocation optimisation and strict frozen-Mimi latent-cache interchange, production-shape admission, deterministic upstream-format export and exact 24→6 depth/CFG distillation implemented; tiny-graph deterministic resume soak complete; user-facing voice cloning, representative released production-row profiling and long released-shape CPU qualification remain open |
| **jevlike** | Jevlike choice scorer, frozen-decoder scorer, and reusable visual adapters | Native JSON checkpoints; local HF safetensors hidden-state encoders for frozen mode | ✅ native Go training/inference covers the supported scorer and adapter surface; arbitrary Hugging Face encoders, full trained game-policy parity, and visual checkpoint interchange are not supported |
| **gliner2** | GLiNER 2.5 entity, classification, relation, and record extraction | HF safetensors + DeBERTa config + tokenizer | ✅ native inference covers the published base checkpoint and mixed schemas; this is the supported Go surface, not the full upstream Python convenience API |
| **moss_transcribe_diarize** | OpenMOSS MOSS-Transcribe-Diarize (Whisper-Medium encoder + VQ adaptor + Qwen3 decoder) | HF safetensors BF16 + tokenizer/processor sidecars | ✅ native greedy inference from 16 kHz mono PCM WAV; automatic zero-CGo NVIDIA PTX with resident Whisper/adaptor/Qwen3 execution and transparent CPU/SIMD fallback; recording-local speaker labels and text/raw/JSON/SRT/ASS exports; sampling, arbitrary media decode, and stable cross-recording speaker identity are not supported |
| **cohere_asr_v2 + who** | Cohere Transcribe 2.0 (2B) ASR + who EEND-M2F speaker diarization | HF safetensors BF16 (ASR); who-convert native safetensors graphs | ✅ native CPU diarized transcription from arbitrary-length audio via `cmd/audio/diarize-transcribe`; ASR byte-exact vs the antirez C reference, who within desert-ant SDK turn tolerance; ~2.0 GB active RAM (zero-copy BF16 mmap encoder weights); sampling, cross-recording speaker identity and GPU acceleration are not supported |
| **hunyuan3d_dit** | Hunyuan3D-2/2mini/2mv shape generation | HF safetensors + YAML | 🧪 native Go loader/runtime scaffold, image preprocessing, FlowMatch scheduling, tensor binding, fixture comparators, and CPU/SIMD ViT primitive layer; end-to-end generation pending conditioner tensor binding, DiT, ShapeVAE, and mesh kernels |
| **zimage_turbo** | Z-Image-Turbo text-to-image generation | Diffusers safetensors + Qwen tokenizer + AutoencoderKL | 🧭 metadata/inspect coverage; runtime not implemented |
| **qwen_image_2_1** | Qwen Image 2.1 text-to-image | Q2_K GGUF DiT + Qwen3-VL Q4_K_M GGUF + BF16 VAE | ✅ strict native config/layout/scheduler/numerics/inspection plus pinned CPU `stable-diffusion.cpp` tensor backend; 32×32 one-step end-to-end proof, image editing/high-resolution quality unqualified; Qwen Research License (non-commercial without separate licence) |
| **diffusion_gemma** | DiffusionGemma 26B-A4B-it block-diffusion text generation | HF safetensors + Gemma tokenizer/processor; GGUF Q4_K_M text runtime | 🧪 executable native text path: GGUF text runtime plus safetensor CPU/SIMD sparse text execution, real weights, sparse top-k LM head, validated on 2026-09-18 up to the published 256-token canvas with 1/2 denoising steps; `reference_complete` and `runtime_ready` remain false until broader parity fixtures and full image-sequence vision validation land |
| **ideogram4** | Ideogram 4 FP8 text-to-image generation | Diffusers safetensors + Qwen3-VL text encoder + AutoencoderKLFlux2 | ✅ native CPU/SIMD runtime via `cmd/image/ideogram4gen`; real-weight component and tiny end-to-end proof-of-life validation; no CUDA/NVIDIA Ideogram path yet |

Speech support has three native paths: the Whisper commands provide transcription/translation and optional ECAPA diarization, `cmd/audio/moss-transcribe` runs the pinned MOSS speech encoder, adaptor, and Qwen3 decoder end to end with recording-local speaker labels and timestamps, and `cmd/audio/diarize-transcribe` runs the who EEND diarization model and Cohere Transcribe 2.0 ASR end to end with speaker-labelled WebVTT/JSON. See [moss-transcribe-diarize.md](../speech/moss-transcribe-diarize.md) and [cohere-transcribe-diarize.md](../speech/cohere-transcribe-diarize.md).

Jevlike is tracked in [`model/jevlike/README.md`](../../model/jevlike/README.md): the native scorer, frozen-backbone bridge, and reusable visual adapters are the supported surface, not arbitrary Hugging Face encoder compatibility or full trained visual-policy interchange. GLiNER 2.5 is tracked in [`model/gliner2/README.md`](../../model/gliner2/README.md): entities, classification, relations, records, and mixed schemas are covered for the published base checkpoint, but that should not be mistaken for full upstream Python API compatibility.

Any model from [mlx-community](https://huggingface.co/mlx-community) using the supported LLM architectures should work through the compatible loader path. LFM2.5-8B-A1B is a separate hybrid convolution/full-attention MoE decoder family and is tracked in [lfm2-moe-support.md](lfm2-moe-support.md). Qwen3-TTS is a separate multi-stage speech pipeline (talker, code predictor, codec decoder, optional speaker/codec encoder) and is tracked in [qwen3-tts-support.md](qwen3-tts-support.md). Hunyuan3D-2 is a separate diffusion/3D pipeline family rather than an LLM decode architecture; native Go loading, config/tensor validation, image preprocessing, FlowMatch scheduling, fixture comparison, and initial CPU/SIMD ViT primitives exist, but full image-to-shape generation remains pending conditioner weight binding plus DiT/ShapeVAE/mesh kernels. See [hunyuan3d-2-support.md](hunyuan3d-2-support.md). Z-Image-Turbo is a separate text-to-image S3-DiT pipeline; config inspection is tracked in [zimage-turbo-support.md](zimage-turbo-support.md), with native Go/SIMD AVX/NEON/RVV implementation required before generation is marked ready. DiffusionGemma is tracked in [diffusiongemma-support.md](diffusiongemma/README.md): native text execution exists, and historical sparse runs reached the published 256-token canvas with one and two denoising steps. Those outputs are not fresh parity for later masking and self-conditioning changes. `reference_complete=false` and `runtime_ready=false` retain broader parity and full image-sequence vision gaps. Ideogram 4 FP8 is another separate text-to-image pipeline with Qwen3-VL hidden-state conditioning, conditional/unconditional Ideogram4 DiTs, FlowMatch Euler scheduling, and AutoencoderKLFlux2 decode; native CPU/SIMD generation and validation status are tracked in [ideogram4-support.md](ideogram4-support.md). Qwen Image 2.1 uses a different single-stream block-causal transformer and Wan-derived VAE. Its strict native contracts and pinned CPU backend proof are tracked in the [Qwen Image 2.1 validation record](../validation/qwen-image-2.1-native-20260921.md).

## Weight format support

| Format | Detection | Dequant | GPU | Notes |
|---|---|---|---|---|
| **MLX affine 4-bit** | `config.json` quantization block | `val × scale + bias` | Transpose → GPTQ/MLX kernels | Primary format; runtime validates packed shape and F32/F16/BF16 scale/bias dtypes. |
| **GPTQ INT4** | `quantize_config.json` | `(val - 8) × scale` | Native tiled GEMV | Symmetric; runtime validates qweight/g_idx/scales/qzeros and Q4 GEMV inputs. |
| **BF16** | safetensors dtype | Direct load | F32/GPU BF16 helpers | Half bandwidth. |
| **F16** | safetensors dtype | F16→F32 at load | F32 on GPU | Compatibility path. |
| **F32** | safetensors dtype | Direct load | Native | Reference path. |
| **NVFP4 / FP4** | `quantization_config` ModelOpt/compressed-tensors metadata | FP4 E2M1 + F8_E4M3FN scale reference path | Upload + dequant-to-F32 fallback kernel | Experimental/internal only; synthetic CPU/NVIDIA dequant agrees, but public loading rejects NVFP4 until real checkpoint logits/tokens agree. |

## LFM2.5-8B-A1B roadmap

`LiquidAI/LFM2.5-8B-A1B` is tracked as a future architecture family rather than as a supported Qwen/LLaMA-compatible checkpoint.

Initial config inventory:

```text
model_type: lfm2_moe
architecture: Lfm2MoeForCausalLM
hidden_size: 2048
layers: 24
attention heads: 32 query / 8 KV
experts: 32 total / 4 active per token
layer pattern: conv + full_attention hybrid
conv_L_cache: 3
format: BF16 safetensors
```

See [lfm2-moe-support.md](lfm2-moe-support.md). Metadata/config inspection (`model/lfm2/config.go` and `cmd/models/lfm2inspect`) is in place; next steps are reference fixtures and CPU block parity, not generation shortcuts.

## Qwen3.6 MTP candidates

Current recommended Qwen native-MTP stress target:

```text
samwang0041/Qwen3.6-27B-MLX-4bit-MTP
```

Summary:

```text
model_type: qwen3_5
hidden_size: 5120
num_hidden_layers: 64
mtp_num_hidden_layers: 1
format: MLX affine 4-bit, group_size=64
size: ~15.37GB safetensors
```

Alternative similar candidate: `kradih/Qwen3.6-27B-MTP-4bit-MLX`. Larger MoE candidates exist, but they are less attractive for the current loader/runtime work. See [qwen36-mtp.md](qwen36-mtp.md).

## Gemma4 MTP model pairs

Use [mtp-speculative.md](mtp-speculative.md) and [gemma4-31b-runbook.md](gemma4-31b-runbook.md) for current MTP status.

Recommended local development pair:

```text
checkpoints/gemma4-e4b-it-4bit
checkpoints/gemma4-e4b-mtp-drafter
```

This E4B pair fully fits on the local RTX 3060 with current loader behavior (`42/42` layers resident, compact MLX LM head resident, ~5GiB VRAM free) and is much faster than the 31B stress path.

Needle 2 additionally supports its distinct FP32 contrastive/confidence head pooling and frozen-trunk MSE/BCE updates; see the [head guide](../guides/needle-head-training.md). Contrastive temperature is preserved, not trained; no paired contrastive objective or calibration is claimed.

Needle 2 source CQ-W4/A8 trunk inference and STE training use FP32 KV and leave RoPE queries unquantized, matching its pinned upstream. Select `-numerics needle2-cq4-a8-fp32kv`; see the [version-2 CQ reference record](../validation/needle2-cq-20260920.md) for cached decoding, loss/gradient parity and limits.

Needle 2 `.cact` archives load with a mandatory, strict architecture sidecar because their 20-byte header does not encode model geometry. The [archive validation record](../validation/needle2-archive-20260920.md) covers decoded/packed inference, tokenizer matching, optional heads, ownership and malformed input; released-model quality and lower-bit KV remain unqualified.
