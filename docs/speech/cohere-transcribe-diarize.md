# Native Cohere Transcribe 2.0 + who diarization

`cmd/audio/diarize-transcribe` runs a complete speaker-diarized transcription
pipeline entirely in Go: the **who** EEND diarization model labels the speakers,
then **Cohere Transcribe 2.0** (ASR v2, 2B) transcribes, and the two are merged
into a single timestamped, speaker-labelled transcript (WebVTT and JSON). Both
stages are pure Go with checked NEON/AVX2 kernels and scalar fallbacks — no CGo,
no native SDK, no GPU.

## Pinned references

- **ASR:** `CohereLabs/cohere-transcribe-2.0` at revision
  `48365bd792a8542f8a833ee468c261106a9dc80d`
  (`CohereAsrV2ForConditionalGeneration`, `model_type: cohere_asr_v2`, native
  dtype BF16). Checkpoint `model.safetensors`, 4,294,823,566 bytes,
  SHA-256 `fa297096a0ca09110b7d21c89a8987ed5e8bfbd377809221dd45f0da11319e30`.
  Checkpoint terms follow the upstream model card.
- **Diarization:** the published **who** EEND-M2F speaker-diarization model
  (`architecture: eend_m2f`, dim 256, 50 queries), converted from its LiteRT/ONNX
  export to native safetensors graphs by `cmd/audio/who-convert`. Terms follow
  upstream.
- **Behavioural oracle:** antirez's native C implementation
  (`cohere-asr.c`, OpenBLAS + OpenMP). The Go ASR reproduces the C reference
  **byte-exactly** on every fixture; who is validated turn-by-turn against the
  desert-ant Node SDK.

## Native pipeline contract

```text
16 kHz mono samples (PCM WAV, or MP3/M4A/MP4/MOV/FLAC/OGG/OPUS via ffmpeg)
  -> who frontend: 23-mel log-mel, frame 400 / shift 160, n_fft 512,
     preemphasis 0.97, recording-mean removed
  -> who encoder + queries (60 s / 300 s windows; long audio is cut into
     end-to-end pieces, each encoded, then joined)
  -> voice_3256 speaker-embedding join: average-linkage cosine clustering
     (threshold 0.65, min-solo 1 s, voiceless lanes folded to the nearest
     voiced speaker), speakers numbered by first appearance
  -> Cohere ASR: 128-bin log-mel -> 48-layer Conformer-style encoder
     (hidden 1280, 8 heads, FFN 3840, conv kernel 9, subsampling 8, QK-norm,
     RoPE theta 10000) -> cross-attending 8-layer decoder
     (hidden 1024, 8 Q / 4 KV heads, head dim 128, FFN 3072, vocab 16384),
     greedy decoding with CTC boundary/alignment segments
  -> merge: each ASR segment is assigned the speaker active over its window
  -> WebVTT + JSON (segments, words, speaker labels, timestamps)
```

The ASR encoder is 1.974 B parameters and the decoder 0.152 B (≈2.1 B total).
`diarize-transcribe` accepts arbitrary-length audio: who chunks it into
end-to-end pieces and the ASR processes every segment chunk (a pre-existing
truncation defect that silently dropped audio beyond ~105 s was found and fixed;
a full 103-minute episode now transcribes end to end).

## Native CLI

Diarize + transcribe in one command:

```bash
go build -o bin/diarize-transcribe ./cmd/audio/diarize-transcribe
bin/diarize-transcribe \
  -model  /path/to/cohere-transcribe-2.0 \
  -who    /path/to/who-native \
  -audio  meeting.m4a \
  -out    meeting        # writes meeting.vtt + meeting.json
```

Flags: `-model` (Cohere checkpoint dir), `-who` (converted who graph dir),
`-audio` (input; PCM WAV direct, other containers via ffmpeg), `-out` (output
base path), `-language` (ASR language hint), `-silent` (suppress progress),
`-bf16-decode` (BF16 decode weights, the CLI default), and the opt-in
`-chunked` / `-mem-cap` pair. That mode monitors memory around the same native
Who/Cohere chunk loops and is parity-equivalent to the default path; the target
is advisory, not a hard RSS cap. See
[monitored native chunking](../chunked-processing.md) for validation and memory
limits.

Standalone ASR without diarization:

```bash
go build -o bin/cohere-transcribe ./cmd/audio/cohere-transcribe
bin/cohere-transcribe \
  -model-dir /path/to/cohere-transcribe-2.0 \
  -audio     meeting.wav \
  -timestamps -json
```

Useful `cohere-transcribe` flags: `-model-dir`, `-audio`, `-language`,
`-timestamps`, `-json`, `-segment-sec` (1–35, default 35), `-search-sec`
(0–35, default 5), `-bf16-decode`, `-list-languages`, `-capabilities`, `-clean`,
`-silent`.

## Verification

The ASR path is gated by an 8-check parity suite (fixtures in en_us/de_de/ja_jp
against pinned truth, a 30 s clip, and four diarized clips against saved
baselines) plus `TestDecoderSequences` (35/35 tokens byte-identical to the
oracle) and `TestTranscribeProcessesAllChunks`. The who path is validated
turn-by-turn against the desert-ant Node SDK (turn-start tolerance 0.02–0.20 s).
All gates are bit-stable across the optimization programme; accumulation-order
changes are only accepted when the 8-check suite stays bit-identical.

## Observed performance and memory

Measured on a CIX P1 (aarch64, 8×A720 + 4×A520), pinned to the 8 performance
cores:

- **Parity:** Go == C byte-exact on all ASR fixtures; who within SDK tolerance.
- **Throughput:** a full 102.9-minute episode (4 speakers, 698 segments)
  completes end to end at **RTF ≈ 0.72** (~74 min wall), including the
  speaker-join phase that dominates long-audio runtime.
- **Decode threading:** the decoder runs at 4 OS threads (a runtime
  `GOMAXPROCS` switch around `generate`), which is ~1.6× faster than 8 for
  autoregressive decode; the encoder uses the full core count. BF16 decode
  weights make the Go decoder faster than the C reference.
- **Memory (the headline result):** the encoder's ~576 GEMM weight matrices are
  retained as **zero-copy BF16 views into the still-mmap'd checkpoint** rather
  than heap-resident F32 copies + prepacked panels. On a 3-minute clip:

  | metric | before | after | reduction |
  |---|---|---|---|
  | active (anonymous, non-reclaimable) peak | ~15.5 GB | **2.0 GB** | **7.6×** |
  | peak RSS | 18.2 GB | **6.0 GB** | **3×** |
  | heap after load | 15.9 GB | 0.87 GB | 18× |

  The ~4 GB of weights now live as reclaimable page cache instead of anonymous
  heap, so the active footprint the kernel cannot reclaim drops by 7.6×. The
  who phase's dead graph intermediates are evicted by liveness, cutting its peak
  from 13 GB to 1.45 GB. Per-call weight materialization costs ~10–13%
  end-to-end, an accepted trade for the memory reduction.

## Readiness

The native pipeline runs the complete who + Cohere graph end to end from
arbitrary-length audio with speaker labels and timestamps, verified byte-exact
against the C reference (ASR) and the desert-ant SDK (who). Sampling/temperature
control, cross-recording stable speaker identity, and GPU acceleration are not
part of the supported surface; the Mali-G720 GPU was measured and rejected
(48× slower than CPU on the encoder GEMM), so this is a CPU path.