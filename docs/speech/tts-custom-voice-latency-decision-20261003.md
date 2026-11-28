# Lowest-latency custom-voice route — 3 October 2026

Finish Pocket TTS reference-voice conditioning and cached streaming inference before spending more time on GPU voice training. Pocket is the strongest candidate among the targeted engines for local CPU real-time speech. No same-hardware, custom-reference benchmark currently establishes an absolute winner.

This decision follows Rui's request to complete Pocket or identify the fastest real-time custom-voice engine. Source/evidence audit at go-pherence `a90aec30567d485784f2e04d1803c543c9f2817f`. No tests, model execution, downloads of weights/audio, native/GPU operations or listening occurred. Existing source and execution holds remain intact. The previously approved test-only training join has not been implemented.

## Evidence by engine

| Engine | Custom voice | Local native latency evidence | Decision |
|---|---|---|---|
| Pocket TTS | Upstream supports reference-audio cloning and reusable voice-state export. Native Go has Mimi encoding and imported voice states, but no complete user-facing reference-to-state flow | i7-12700 preset: first 80 ms chunk 51–54 ms; 1.2 s emitted audio in 398–427 ms. Later baseline first-chunk median 49.89 ms. Warm generation excludes loading/voice preparation | Best completion target. These timings do not yet qualify custom-reference synthesis |
| Qwen3-TTS | Base supports reference cloning; the native CustomVoice checkpoint currently uses fixed speaker IDs | i7-12700 native 16-frame request: 41.05–43.48 s for 1.28 s audio. Native GPU path held; no admitted complete streaming/custom-reference route | Official upstream GPU streaming is an alternative to evaluate, not the current Go latency winner |
| OmniVoice | Native reference-WAV conditioning with an explicit transcript | N100 VM: about 83–94 s for about 3 s audio; prepared-input work is also slower than real time | Useful reference-voice functionality, unsuitable for present interactive-latency target. Different hardware prevents direct speed ranking |
| Chatterbox / Turbo | Upstream reference-audio conditioning | Native implementation absent; no local timings | Larger implementation/qualification effort than finishing Pocket |
| Nemotron VoiceChat 11B | Conversational speech model; custom identity and standalone TTS invocation unresolved | Native implementation absent; no local timings | Do not use as a standalone low-latency TTS shortcut |

Local sources: `docs/models/pocket-tts-support.md`, `docs/validation/pocket-tts-native-inference-2026-09-22.md`, `docs/validation/pocket-tts-bf16-eight-row-20260930.md`, Qwen3-TTS sixteen-frame/decoder hold records, `model/omnivoice/README.md`, and Chatterbox/Nemotron roadmaps.

Pocket's baseline synthesis consumes roughly 0.33–0.36 seconds of compute per second of emitted audio on the recorded Intel host. The staged x8 candidate gives modest/noisy short-request improvements and no clear long-request gain; it is not a prerequisite for a usable custom-voice path. Its publication/listening hold remains separate.

## Primary upstream claims, not local measurements

Current upstream README inspection on 3 October:

- [Pocket TTS](https://github.com/kyutai-labs/pocket-tts): 100M parameters, CPU streaming, about 200 ms first audio chunk and about 6× real-time throughput on MacBook Air M4 using two cores; reference voice cloning. Current README covers more languages than our pinned English port.
- [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS): streaming synthesis as low as 97 ms; Base models clone from a short reference. The headline alone does not establish hardware-matched, warm custom-voice time to playable PCM or local Go performance.
- [Chatterbox](https://github.com/resemble-ai/chatterbox): Turbo 350M; newer Nano 110M with a claimed 3× real-time CPU rate on eight cores. Nano is outside our pinned native roadmap. No comparative local TTFA exists. Hosted service sub-200 ms claims are not open-checkpoint timings.

Search-provider results were unrelated and were discarded. These claims were checked directly against official README source. Model-main revisions and historical native pins differ; no new checkpoint was executed or imported.

## Smallest useful Pocket completion

The pinned upstream `tts_model.py` at `0acce6b2f390150267557770d2098c5caa9a18ac` defines the exact path:

1. Admit a bounded mono 24 kHz reference recording, preserving source/consent/provenance.
2. Frozen Mimi encoder produces `[frames,32]` latents. Apply `speaker_proj_weight` directly to those encoder latents; do not substitute output-latent mean/std normalisation.
3. Prepend `bos_before_voice` only when the config requires it, then prefill FlowLM K/V from projected voice rows.
4. Cache/export this voice state and use it as the immutable template for separate synthesis sessions.
5. Keep the model resident and emit frame-sized PCM promptly; 1,920 samples represent 80 ms at 24 kHz. The CLI currently buffers a whole WAV. It needs an explicit streamed output/service path with bounded backpressure and cancellation before interactive integration.

Native `FlowLMCPU` currently lacks loaded speaker projection/BOS-before-voice inference fields. Training counterparts have these weights, but the inference implementation must use the reviewed checkpoint and numerical contract instead of exposing training state. The public no-cloning bundle/preset cannot establish arbitrary-reference quality. The full cloning checkpoint is gated: access terms and a pinned artifact/independent prompt oracle are required before execution. The workspace metadata search did not establish that this checkpoint is present.

Voice preparation is an offline/cacheable cost. Existing encoder evidence is 4.29–4.77 s for 30 s reference audio after setup; this does not predict short-reference preparation latency. Training is unnecessary for reference-conditioned identity. Fine-tuning may improve a particular voice but is a separate quality/resource project.

## Completion evidence required

Use a consented reference voice and the same text/host/settings across candidates. Separate:

- cold model load;
- reference preparation and cache load;
- warm text-to-first-playable-PCM latency, including text prefill and decoder;
- full-utterance compute/audio ratio, p50/p95 latency and streaming gaps;
- voice similarity, intelligibility, pronunciation, sentence completion and long-text behaviour;
- cancellation, backpressure, retained memory and session isolation.

Compare the reference-conditioned state, first latent and PCM against independent pinned upstream fixtures at existing contracts. Assess waveform error distributions and listening, never output hashes. Prepared preset parity alone cannot close the custom-voice gate.

Return an explicit inference/custom-voice implementation scope to `@default`; retain the existing GPU/recovery and model/audio/listening holds until their bounded execution is approved. Do not infer that this goal authorises checkpoint download, runtime recovery or publication. The practical next milestone is one cached custom voice producing complete short phrases faster than real time, not another training mock-backend milestone.
