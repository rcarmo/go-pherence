# go-pherence — Cohere Transcribe 2.0 (ASR v2, 2B) native Go port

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

### Remaining (performance only; all fixtures byte-exact)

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
- three fixture transcripts byte-identical (en_us/ja_jp/de_de)
- `go test ./model/cohereasrv2/ -run 'TestDecoderSequences|TestSgemmNTOverwrite|TestMT19937'` green
- `zz_*` scratch tests gated (`PROF_WAV`, `GEMM_BENCH`) or removed

### Historical phase plan (superseded — kept for reference)

Stage 1 NEON exp ✓ (as built); Stage 2 packed GEMM ✓ (reused
`SgemmNTPrepackedParallelTo` instead of a new runtime entry); Stage 3 RoPE ✓
(tables, not NEON kernel); Stage 4 SiLU/GLU/softmax ✓ (no new
`silu_finish_arm64`); Stage 5 decode GEMV ✓ (logits via parallel Sdot, not
`dotrowsx4_arm64`); Stage 6 BF16 widen ✓ (in `loader/safetensors`), scores@v
deferred; Stage 7 verify/clean/commit — this revision.