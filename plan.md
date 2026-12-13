# go-pherence — Cohere Transcribe 2.0 (ASR v2, 2B) native Go port

## CURRENT: model repaired, parity verified — SIGBUS non-reproducing; cleanup left

Go's transcripts were garbage on the fixtures AND real audio while the C
reference degraded only to a fragment. **Root cause: corrupt model weights
(bit-rot) — a data bug, not a code bug.** Fixed by a clean pinned re-download
(SHA-256 == `fa297096…1319e30`). **Verified end-to-end:** the 10 s fixture
reproduces the reference transcript exactly; atp-c2 transcribes coherently;
**long30 now matches C exactly** (Go == C, both emit the fixture sentence 3× —
long30.wav is byte-identical to the fixture ×3, proven at the PCM level). A
SIGBUS in the arm64 blocked GEMM (`sgemmNTTileFMA`) was observed once on long30
but has **not reproduced across 7 subsequent runs** (all byte-identical, exit 0)
— treated as transient (likely memory pressure during the 4 GB re-download, or
a stale binary); watch for recurrence, do not assume fixed. Remaining work is
cleanup only: revert debug instrumentation, gofmt/vet/test, commit (item 9).

**Important triage fact:** `TestEncoderParity` vs the **HF torch oracle** is a
KNOWN pre-existing failure (see "Remaining" below — HF tap dumps diverge
downstream of the mel frontend). It is NOT the signal. The signal is
**end-to-end C parity on real audio**. Do not chase the HF-oracle diffs.

**Post-repair oracle-test state (verified):** `TestDecoderSequences` **PASSES** —
the Go decoder emits **35/35 tokens byte-identical** to `/tmp/oracle_sequences.txt`
(the strongest direct confirmation the repaired model + Go pipeline are correct).
`TestEncoderParity` still fails, but the repair **eliminated the weight-corruption
explosion** (hs25 max `9.96e+20` → `2.96e+01`); the residual diffs (subsampler
`3.4e-01`, hs9 `2.3e+01`) come from the **oracle-mel inconsistency** — both tests
feed the same `/tmp/hf_mel.f32`, yet the final tokens match exactly while the
tap tensors don't, so the oracle *tap* files were dumped from a different mel than
the oracle *sequences*. A harness/oracle-generation artifact, **not a Go bug**.

### Facts established (do not re-litigate)
- Go ≠ C on the **10 s fixture itself** (NOT length-dependent): reference
  (samples.json) "congress began funding the obscenity initiative in fiscal 2005
  and specified that the fbi must devote 10 agents to adult pornography";
  C → "Begin funding the aptitude initiative and." (fragment); Go → "Funny the"
  (deterministic ×3, degenerate).
- Fixture is sha256-valid (matches samples.json) and genuinely quiet
  (peak −42 dBFS, rms −60 dBFS).
- `TestEncoderParity` vs the **HF torch oracle** is a KNOWN pre-existing failure
  (HF taps diverge downstream of the mel frontend) — NOT the signal.
- Mel frontend Go `mel.go` vs C `audio.c`: algorithmically identical (only
  float64-vs-float32 FFT precision). Go mel reproduces oracle `hs9` **exactly**
  (min −6.908e+01 / max 4.271e+03) ⇒ mel is NOT the bug; `/tmp/hf_mel.f32` is a
  different mel than the one the oracle taps were generated from.
- Encoder bisection (Go mel, fixture): residual max|x| tracks the oracle through
  **layer 16** (~6.9e+03), then **layer 17 explodes to 2.5e+20** and stays.
  Layers 0–8 match the oracle exactly (hs9 identical).
- Ruled out: build cache (clean rebuild identical), mel frontend, CLI wrapper
  (standalone cohere-transcribe loops too), toolchain, GEMM/NEON kernels.

### ROOT CAUSE (confirmed) — corrupt model.safetensors (bit-rot)
- `model.safetensors` SHA-256 `703119cb…360485` ≠ pinned `fa297096…1319e30`
  (models.json). The downloader verifies the digest and the mtime is unchanged
  since the Dec-8 download ⇒ **on-disk bit-rot after download** (not a download
  or code fault; full extent see Repair below).
- Exactly **50 BF16 values** in `encoder.layers.17.feed_forward2.gate_proj.weight`
  (row 540, odd cols, flat idx 691415–691537) hold ~1e+23 instead of ~1; the
  other 4,915,150 are sane (max 1.625). A **gross** (max>100) whole-file scan
  flags only this tensor (plus a legitimate large `final_norm.weight`, max 160,
  smooth — not corruption); it cannot see subtle mantissa-level flips.
- That gate GEMM emits 3.4e+23 → residual explodes at layer 17 → garbage output.
  C degrades to a fragment on the same bytes; Go's float path tips fully over.
- **Repair (done):** a targeted gate-tensor range-patch was **not sufficient**.
  After restoring the gate tensor — and the region a first mis-offset patch had
  clobbered (safetensors `data_offsets` are relative to the data section at byte
  218624, an easy trap) — the whole-file SHA-256 *still* mismatched, proving the
  bit-rot extended **beyond the 50 gross gate values**. Fixed by a **full pinned
  re-download** via `cohere-asr.c/download_model.py` (verifies SHA-256 before
  swapping into place). Now SHA-256 == `fa297096…1319e30` ✓, gate max ≈ 1.6 ✓.
  Corrupt copy kept as `model.safetensors.corrupt` (delete after verification).

Progress checklist:
- [x] 1. Ground truth Go vs C on fixture → DIVERGE (Go degenerate "Funny the").
- [x] 2. Go vs C on long30 / atp-c2 → DIVERGE (C fragment, Go loops/short).
- [x] 3. Mel frontend parity → identical algorithm; Go mel matches oracle hs9.
- [x] 4. Encoder localization → explosion at layer 17, sublayer **FF2 gate GEMM**.
- [x] 5. Exact op → `ff2.gate` GEMM; the raw `ff2.gateW` weight is 3.0e+23.
- [x] 6. Root cause → **corrupt model.safetensors** (bit-rot; SHA-256 mismatch;
        50 values in layer-17 FF2 gate row 540).
- [x] 7. Repair model: range-patch insufficient (bit-rot beyond the gate tensor);
        **full pinned re-download** done — SHA-256 == fa297096… ✓, gate max
        ≈ 1.6 ✓.
- [x] 8. Verify: fixture → **reference transcript exact ✓**; atp-c2 → Go
        coherent English ✓; long30 → **Go == C exact ✓** (both emit the fixture
        sentence 3×; long30 = fixture×3, byte-verified at the PCM level).
- [x] 9. Revert debug instrumentation: zzSubHook/zzMaxAbs + 12 call sites
        removed (encoder.go back to its committed state — the hooks were never
        committed); untracked zz_fixture_test.go deleted; gofmt/vet/build clean;
        fixture + long30 output verified unchanged; committed (plan-only — code
        already at HEAD). **All checklist items now resolved.**
- [~] 10. SIGBUS in `sgemmNTTileFMA` (sgemm_blocked_arm64.s:46) on long30:
        observed once post-repair, **not reproduced in 7 subsequent runs** (all
        byte-identical, exit 0, correct 3× output). Hand-analysis of the tile
        indexing found every read in-bounds; atp-c2 (55 s) never faulted while
        long30 (30 s) did, so not shape/length-dependent. Likely transient
        (memory pressure during the 4 GB re-download, or a stale binary).
        **Watch for recurrence; if it returns, reproduce under delve with the
        exact buffer addresses.** Not a blocker.

## Status: parity complete + ~3× CPU optimization (NEON/ASIMD, arm64)

The port matches the C reference (antirez/cohere-asr.c @ 41d2e04) **exactly** on
all three fixtures (en_us, ja_jp, de_de) — byte-identical transcripts, reverified
after every optimization step:

| phase | before | after |
|---|---|---|
| model load | 4.9 s | **2.5 s** |
| encode (10 s audio) | 14.6 s | **~7.8 s** |
| decode (35–57 tokens) | 7.1 s | **1.5–2.7 s** |
| wall (en_us) | ~36 s | **~12.5 s** |

Target CPU: CIX P1 (ARMv9, 12 cores). ISA: baseline A64/NEON (the Go plan9
assembler emits no SVE; existing repo kernels are NEON). All assembly lives in
`backends/simd`; `model/cohereasrv2` stays asm-free and calls checked runtime
APIs with scalar fallbacks.

### What was done

1. **NEON exp kernel** — `backends/simd/runtime/exp_f32_arm64.{go,s}`:
   Cephes-style range reduction + degree-5 poly + exponent-bit 2^n scale, two
   independent 4-lane chains, gated to |x| ≤ 32 runs; `exp_f32_other.go`
   retagged `!amd64 && !arm64`. Gotcha (documented in the .s header): GNU
   `fcvtas` is float→**int32** round-nearest, not float→float rounding
   (`frinta`); the kernel converts i32→f32 with `scvtf` instead. Verified
   rel < 2e-6 vs `expF32Scalar` over [-80, 80].

2. **Packed parallel GEMM in the model** — `model/cohereasrv2/pack.go`
   pre-packs every batch≥64 / rows≥256 / cols≥256 weight at load
   (`PackSgemmNTWeightsInto`); `gemmRowsP` dispatches to the existing
   `simd.SgemmNTPrepackedParallelTo` (clears `out` first — that kernel
   accumulates, `gemmRows` overwrites). Encoder FFN/attn/pointwise, timing
   head, bridge all routed through it. GEMM kernel share: 90% → ~67% of CPU;
   blocked-FMA 13.5 GF/s → packed 110–160 GF/s on large shapes.
   **Worker cap stays 4**: 8/12-worker experiments were faster in isolated
   warm-cache benches but regressed end-to-end (L3/bandwidth contention when
   each GEMM streams a different 163 MB weight matrix). Lesson: verify GEMM
   changes end-to-end, not just in microbenches.

3. **RoPE tables** — `buildRoPETable(maxPos, headDim)` precomputes
   cos/sin pairs at load (`m.ropeEnc` 512×80, `m.ropeDec` 1024×64) using the
   exact float64 `pow/cos/sin` arithmetic of the old per-element path, so
   lookup rotation is **bit-identical**; `applyRoPEInPlaceT` + out-of-range
   fallback. The ~6M `math.Pow`/`cos`/`sin` calls per encode are gone. No NEON
   kernel needed — the table lookup removed the cost.

4. **SiLU/GLU/softmax exp coalescing** — `siluGateInPlace` →
   `simd.SiLUMulExpTo` (SIMD exp; arm64 finish stage still scalar, <0.12 s);
   `gluInto` and `depthwiseSilu` gained `ExpF32To` fast paths (division finish
   matches the `silu_finish_other.go` rounding shape); `softmaxSliceInPlace` →
   `simd.SoftmaxSIMDInPlace`. All keep scalar fallbacks; float32-exp vs
   float64-`math.Exp` divergence is bounded (~2e-6 rel) and fixture-verified.

5. **Decode logits GEMV** — the tied-embedding projection (m=1, n=16384,
   k=1024) ran through `sgemmNTTileFMA` at ~1 GF/s (tile kernel wastes its
   vector width at m=1). Routed through `gemmRows` batch=1 → parallel `sdotAsm`
   (NEON, 12 workers). Decode 1.9 → 1.5–2.7 s. Layer GEMVs were already
   parallel-Sdot; `dotRowsx4/8` remain scalar on arm64 but are off the hot path.

6. **Load-time BF16 widening** — `loader/safetensors` `GetFloat32` BF16 case
   now uses `simd.BF16WidenToF32` over a 2-byte-aligned `uint16` view of the
   mmap'd payload (pure 16-bit shift, bit-identical; scalar fallback kept).
   Shared by every model in the repo. Load 4.9 → 2.5 s.

7. **Misc** — `addBiasInPlace` whole-row tiled `VecAdd` fast path (plain FADD,
   bit-identical); `attend` scores@v loop reordered (keys outer, dim inner —
   same accumulation order); regression tests `sgemm_test.go`, `mt_test.go`.

### Remaining (performance only; Go == C byte-exact on all 3 fixtures)

**Fixture-parity nuance (verified post-repair):** Go reproduces the **C
reference** byte-exactly on en_us, de_de, and ja_jp. en_us and de_de *also*
match the official HF-transformers `outputs.verbatim.transcript` in
`samples.json`. ja_jp does **not**: both C *and* Go emit
`ロスB数が小さいほど磁気判定に関して星の活性が低下するわけです。` whereas
transformers/NeMo emit `ロスビー数が小さいほど、磁気判定に関して…` — a
C-implementation-vs-transformers Japanese detok discrepancy (the "ビー"→"B"
rendering plus a dropped comma), **not a Go regression**; Go is faithful to the
C oracle. So "byte-exact" below means **vs the C reference**.

- `attend` scores@v is scalar: vectorizing via `VecScaleAdd` would switch
  mul+add → FMA (single rounding) — parity risk not worth ~0.5 s without a
  dedicated non-fused kernel.
- arm64 `siluFinish` scalar (<0.12 s); `dotrowsx4/8_arm64` absent (off hot path).
- GEMM worker cap 4 is the end-to-end optimum on this 12-core part.
- SVE/SVE2/i8mm/SVEBF16 unused: Go toolchain emits baseline A64 only;
  `capabilities.go` does not yet report SVE.
- Pre-existing, unrelated failures (reproduced on a clean HEAD worktree):
  `bf16x4_arm64.s` vet errors, `TestSgemmNTPackedOnlyParity` m4/n64 tolerance
  (2.4e-4), `TestEncoderParity` vs the HF torch oracle (end-to-end C parity
  holds; HF tap dumps diverge downstream of the mel frontend).

### Verification checklist (run before every commit)

- `gofmt -l` + `go vet ./model/cohereasrv2/` clean
- three fixture transcripts byte-identical **to the C reference** (en_us/ja_jp/
  de_de); en_us/de_de also match the HF-transformers transcript, ja_jp carries
  the known C-vs-transformers detok diff above (Go == C)
- `go test ./model/cohereasrv2/ -run 'TestDecoderSequences|TestSgemmNTOverwrite|TestMT19937'` green
- `zz_*` scratch tests gated (`PROF_WAV`, `GEMM_BENCH`) or removed

### Historical phase plan (superseded — kept for reference)

Stage 1 NEON exp ✓ (as built); Stage 2 packed GEMM ✓ (reused
`SgemmNTPrepackedParallelTo` instead of a new runtime entry); Stage 3 RoPE ✓
(tables, not NEON kernel); Stage 4 SiLU/GLU/softmax ✓ (no new
`silu_finish_arm64`); Stage 5 decode GEMV ✓ (logits via parallel Sdot, not
`dotrowsx4_arm64`); Stage 6 BF16 widen ✓ (in `loader/safetensors`), scores@v
deferred; Stage 7 verify/clean/commit — this revision.