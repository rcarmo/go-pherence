# go-pherence — pending work

Current state: **Cohere Transcribe 2.0 (ASR v2, 2B) + who speaker diarization are
feature-complete and parity-verified** — the Go ASR reproduces antirez's C
reference byte-exactly, who lands within the desert-ant Node SDK's turn tolerance —
and the zero-copy BF16 mmap weight refactor has landed (active RAM 15.5 GB → 2.0 GB
on a 3-min clip). This file tracks **only unfinished work**. The full engineering
log — investigations, measurements, rejected levers, closed items, known
pre-existing failures and the verification checklist — is preserved in
[docs/history/cohere-who-optimization-log.md](docs/history/cohere-who-optimization-log.md);
the user-facing results are in
[docs/speech/cohere-transcribe-diarize.md](docs/speech/cohere-transcribe-diarize.md).

## Pending

### Review & cleanup

- [ ] Review the full-episode transcript quality (`/tmp/atp721_full.vtt` —
      102.9 min, 4 speakers / 698 segments), especially the 52–103 min second half
      and speaker 3's 8 turns.
- [ ] Decide the fate of `model/cohereasrv2/zz_seg_test.go` (scratch, marked
      "remove before commit"): delete or keep.

### Deferred performance levers

All low-priority; pursue only if a measurement shows the need.

- [ ] **Persistent pinned decode worker pool** (≤5 workers pinned to the big cores)
      — candidate fix for decode scheduler overhead (~8.5%: futex/findRunnable/mcall).
      Decode already runs ~1.6× faster on 4 OS threads than 8.
- [ ] **SIMD `BF16ToF32SliceInto`** (currently scalar Go) — would recover part of
      the ~10–13% end-to-end cost of the zero-copy BF16 mmap encoder-weight refactor.
- [ ] **Fused conv kernel for the who voice join** (voice ResNet 3×3 convs) — the
      join is ~92% of who time on long audio; the residual is per-call kernel
      overhead (~42 ns per `VecScaleAddTo` on short OW rows), not worker count.
- [ ] **NEON for the scalar stride-2 3×3 `conv2d` subsample stage** (~0.82 s flat,
      <1% of the encoder profile).
- [ ] **Register-blocked arm64 `SgemmNN` rewrite** (~11.7 GF/s rank-1 broadcast vs
      44–101 GF/s for the prepacked GEBP path) — only if attend ever matters again
      at scale.
- [ ] **`capabilities.go` SVE reporting** — the Go toolchain emits baseline A64
      only; SVE/SVE2/i8mm/SVEBF16 are unused.