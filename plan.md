# go-pherence — pending work

Current state: **Cohere Transcribe 2.0 (ASR v2, 2B) + who speaker diarization
are feature-complete and parity-verified** — the Go ASR reproduces antirez's C
reference byte-exactly, who lands within the desert-ant Node SDK's turn
tolerance — and the zero-copy BF16 mmap weight refactor has landed (active RAM
15.5 GB → 2.0 GB on a 3-min clip). The full engineering log (investigations,
measurements, rejected levers) is preserved in
[docs/history/cohere-who-optimization-log.md](docs/history/cohere-who-optimization-log.md);
the user-facing results are in
[docs/speech/cohere-transcribe-diarize.md](docs/speech/cohere-transcribe-diarize.md).
**This file tracks only unfinished work.**

## Pending

### Review & cleanup

- [ ] Review the full-episode transcript quality (`/tmp/atp721_full.vtt` —
      102.9 min, 4 speakers / 698 segments), especially the 52–103 min second
      half and speaker 3's 8 turns.
- [ ] Decide the fate of `model/cohereasrv2/zz_seg_test.go` (scratch, marked
      "remove before commit"): delete or keep.

### Deferred performance levers

All low-priority; pursue only if a measurement shows the need.

- [ ] **Persistent pinned decode worker pool** (≤5 workers pinned to the big
      cores) — candidate fix for decode scheduler overhead (~8.5%:
      futex/findRunnable/mcall). Decode already runs ~1.6× faster on 4 OS
      threads than 8 (landed as a runtime `GOMAXPROCS` switch around
      `generate`).
- [ ] **SIMD `BF16ToF32SliceInto`** (currently scalar Go) — would recover part
      of the ~10–13% end-to-end cost of the zero-copy BF16 mmap encoder-weight
      refactor.
- [ ] **Fused conv kernel for the who voice join** (voice ResNet 3×3 convs) —
      the join is ~92% of who time on long audio; the residual is per-call
      kernel overhead (~42 ns per `VecScaleAddTo` on short OW rows), not worker
      count.
- [ ] **NEON for the scalar stride-2 3×3 `conv2d` subsample stage** (~0.82 s
      flat, <1% of the encoder profile).
- [ ] **Register-blocked arm64 `SgemmNN` rewrite** (~11.7 GF/s rank-1 broadcast
      vs 44–101 GF/s for the prepacked GEBP path) — only if attend ever matters
      again at scale.
- [ ] **`capabilities.go` SVE reporting** — the Go toolchain emits baseline A64
      only; SVE/SVE2/i8mm/SVEBF16 are unused.

## Closed — do not re-litigate

Measured, implemented and rejected, or proven dead ends (details in the history
log and the commit messages):

- **SIGBUS watch item** — closed: environmental (zram swap-in failure under host
  memory pressure), not a code bug.
- **MR=6 gebp tile** — bit-exact but rejected (+5.8% median under load; the
  longer critical section makes the `wg.Wait` barrier tail preemption-sensitive).
- **gebp reblocking / 8×32 register block** — dead end (the kernel is FMA-issue
  / LD1R-latency bound, not B-panel-streaming bound).
- **Decode GEMV worker caps** — negative; they capture none of the thread-count
  effect.
- **Encoder GEMM kernel work** — the encoder GEMM is at OpenBLAS parity; the
  encoder is *not* a GEMM problem (its gap was non-GEMM work).
- **BF16-input batched GEMM kernel** — numerically fine (`maxAbs/maxOut` ~2e-6)
  but 8–9× slower than the F32 prepacked path on encoder shapes; killed.
- **Vulkan / GPU offload (decode or encode)** — Mali-G720/panvk measured 48×
  slower than CPU on the encoder GEMM; rejected for both ends.
- **who encoder graph-level (node) parallelism** — dead end (average dependency
  width 1.24, max 4).
- **who NN-matmul M-split** — wrong lever.
- **who broadcast-elementwise parallelism** — dead end.
- **who join worker-count tuning** — ruled out (the residual is per-call kernel
  overhead).
- **Decode GEMV kernel tuning** — decode is DRAM-bandwidth-bound (~600 MB of
  weights stream per token); kernel tuning there is pointless.
- **GLU exp precision-gate widening** — parity risk for ~1 s; skipped (the
  chunked `SiLUMulExpTo` was rejected: not bit-identical).
- **`SoftmaxRowsInPlace`** — shared kernel; do not edit.

## Known pre-existing failures (do not chase)

Reproduced on a clean worktree; unrelated to the speech work:

- `TestSgemmNTPackedOnlyParity/dispatch/m4/n64/k128/a0.75` (2.4e-4 tolerance).
- `TestDecodeLoopGolden/gemma4_pli`.
- `cmd/audio/speechjobserve/config_test.go:330:84: undefined: originalQ5`.
- `TestEncoderParity` vs the HF torch oracle — the HF tap dumps diverge
  downstream of the mel frontend; end-to-end **C** parity holds, and C parity
  (not the HF taps) is the signal.
- `bf16x4_arm64.s` vet noise (`bf16DotF32x4Arm64Asm`, `unknown variable ret0`,
  `RET without writing`).
- The who 16-vs-18 desert-ant SDK turn-count gap.

## Verification (run before every commit)

- `gofmt -l` + `go vet` (filtered) clean.
- `/tmp/parity_check.sh` → 8/8; `TestDecoderSequences` 35/35;
  `TestTranscribeProcessesAllChunks`.
- `zz_*` scratch tests are env-gated (`COHERE_MEM_TEST`, `SIMD_BF16_GEMM_TEST`,
  …) or removed.