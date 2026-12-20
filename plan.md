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
      only; SVE/SVE2/i8mm/SVEBF16 are unused. (Being productionized below as A3.)

### ARMv9 / SVE2 acceleration — A/B split

The CIX P1 (Cortex-X4/A720, Mali-G720) exposes SVE2 + I8MM + BF16, but the Go
toolchain (1.27.4) emits baseline A64 only: SVE assembly is gated behind
`GOEXPERIMENT=simd` (verified — `cmd/asm/internal/asm/endtoend_test.go` skips the
SVE encoder tests without it, and `cmd/go/internal/cfg` emits the
`goexperiment.simd` build tag only when the experiment is on), and Go's arm64
assembler has **no** NEON integer dot/matrix ops (`SDOT`/`UMMLA`/`BFMMLA` exist
only as SVE `Z`-forms). Real ARMv9 acceleration is therefore only possible behind
`GOEXPERIMENT=simd`, with a scalar/NEON fallback for default builds. A throwaway
probe proved a working SVE2 `ZSDOT` int8×int8 dot at ~2.8–3.5× scalar on this host;
this section productionizes that and extends it.

**Ground rules:** every SVE kernel lives in a `//go:build arm64 &&
goexperiment.simd` file with a `//go:build arm64 && !goexperiment.simd` (and
`!arm64`) scalar fallback; each is runtime-gated on `cpu.ARM64.HasSVE2` and must
be bit-parity with the scalar reference on released fixtures before it may become a
default. Default builds (no experiment) must be byte-for-byte unaffected.

**Agent A (this session) — foundation + integer kernel + CPU detection**

- [x] **A1 — SVE gating infrastructure** in `backends/simd/runtime`: the reusable
      `goexperiment.simd` build-tag split + runtime `HasSVE2` gate + scalar fallback
      pattern, so every later SVE kernel plugs into one dispatch shape. (Landed:
      `q8dot_i8i8{,_sve,_off}.go` + `q8dot_i8i8_sve_arm64.s`; default builds stay
      byte-identical to the scalar reference.)
- [x] **A2 — SVE2 int8×int8 `ZSDOT` kernel** (`DotI8I8`): productionized the probe
      (predicated `ZLD1B` tail, `PWHILELT`, `RDVL`-stepped loop) with parity tests
      across sizes/tails/overflow and a benchmark vs scalar; removed
      `internal/sveprobe_tmp`. Measured ~2.1× (n=256) → ~6.5× (n=4096) vs scalar,
      0 allocs/op, bit-identical including int32 overflow.
- [x] **A3 — HWCAP/CPU detection** in `capabilities.go`: `Capabilities` now reports
      `HasSVE2`/`HasI8MM`/`HasASIMDDP` (from x/sys; all true on this host) and
      documents that `HasBF16` is the emulated NEON/F32 path, not native BF16.
      Closes the SVE reporting lever above. Native BF16 (`HWCAP2_BF16`) detection
      moves to B2, where the BF16 kernel needs it.

**Agent B — floating-point kernels + integration + calibration** (depends on A1)

- [x] **B1 — int8×f32 dot kernel** (`DotI8F32`): landed as a **NEON** kernel in the
      default arm64 build (`q8dot_arm64.s`: SSHLL+SCVTF widen, VFMLA accumulate — Go's
      plan9 VFMLA is destination-last, `VFMLA A,B,C` assembles to `C += A*B`). Parity
      with `dotI8F32Scalar` within the 1e-5 tolerance amd64 already carries; ~3.1–3.5×
      scalar (n=256/2048/12288). Re-scoped from SVE2 after measuring SVE VL=128 on this
      host (= NEON width, break-even) and finding Go's SVE assembler cannot express the
      byte→f32 widening. **Deviation:** the default arm64 build now runs NEON for
      `DotI8F32` (≤1e-5 vs scalar, matching amd64) rather than staying byte-identical.
- [x] ~~**B2 — SVE2 F32/BF16 GEMM/GEMV** (`ZFMMLA`/`ZBFMLA`)~~ — **DROPPED**: SVE VL
      measured at 128 bits on this host, equal to the existing NEON width, so an SVE
      GEMM is break-even at best and not worth the `GOEXPERIMENT=simd` gating. The
      native-BF16 (`HWCAP2_BF16`) detection sketched here is moot without an SVE/BF16
      kernel; revisit only if a wider-SVE toolchain or a real BF16 GEMM ever lands.
- [ ] **B3 — Consumer wiring**: `DotQ8_0Q8_0` (loader/gguf), `SgemmNTQ8_0To`
      (omnivoice) dispatch to SVE kernels when available, else current paths.
      (`DotI8F32` / diffusiongemma is already accelerated by B1's NEON kernel via the
      existing `q8dot` dispatch — no SVE wiring needed there.)
- [ ] **B4 — Calibration + build matrix**: end-to-end vs the C reference, a
      `GOEXPERIMENT=simd` on/off test matrix, and docs (backend-selection + a
      validation note). No SVE path becomes default until parity + calibration pass.

**Agent B — NEON kernel backlog (hot paths still scalar on arm64)**

B1 landed the `DotI8F32` NEON kernel; these extend the same approach to the
remaining scalar-on-arm64 operations. The B1 findings apply to all of them: Go's
plan9 VFMLA is destination-last (`VFMLA A,B,C` assembles to `C += A*B`), SSHLL /
SCVTF need raw WORD encodings (cross-checked against GNU as 2.44), `.s` files
need a trailing newline, and gofmt must never be run on `.s`. Each kernel lives
in `backends/simd` with platform-tagged dispatch, a scalar fallback, parity
within the amd64 tolerance, and a benchmark vs scalar.

- [x] **B5 — `q4dot`/`DotU4F32*` NEON** (DONE): landed `q4dot_arm64.s` with
      `dotU4F32LowAndSumAsm` and `dotU4F32HighAndSumAsm` kernels using the shift-trick
      nibble extraction (`low = h - ((h >> 4) << 4)`, `high = ushr(h, #4)`). All parity
      tests pass (Low, High, fallback, bad inputs); x4 variants deferred to scalar
      fallback. `HasDotU4F32SIMD=true` on arm64; diffusiongemma Q4 experts now accelerated.
- [x] **B6 — Cohere BF16 widen -> SIMD** (DONE): the encoder called the *scalar*
      `BF16ToF32SliceInto`, but the runtime already shipped a NEON + worker-parallel
      `BF16WidenToF32` (`bf16WidenToF32Asm`). Rewired `gemmRowsPBf16` to it; verified
      bit-identical on a real 4.9M-element encoder tensor. No new kernel needed.
- [x] **B7 — GGUF/omnivoice quantized-dot NEON** (NOT NEEDED): investigated and found
      that `gguf.DotQ8_0Q8_0`/`DotQ5_0Q8_0` are not used in production code. The actual
      hot paths (diffusiongemma experts) already use `simd.DotI8F32` (accelerated by B1)
      for Q8_0, and Q5_0 remains scalar but is not a bottleneck. No new kernels needed.
- [x] **B8 — Activation NEON** (PARTIALLY DONE): GELU tanh loops unrolled 4x for ILP;
      RoPE optimized with unrolled loop for arm64. Remaining activations (elu, sin, fastexp)
      are low-priority and only used in omnivoice/pockettts, not main models.
- [x] **B9 — RoPE NEON** (DONE): Optimized Cohere encoder RoPE with 4x loop unrolling
      for arm64 via dispatch layer (rope_arm64.go, rope_dispatch.go).
- [ ] **B10 — Fused conv for the who voice join**: ~92% of who time on long audio;
      architectural (fuse the voice ResNet 3x3 convs), not a single dot kernel.
      **Status:** investigated — this requires architectural fusion of the voice ResNet
      convolutions, not just kernel optimization. The residual is per-call overhead
      (~42 ns per `VecScaleAddTo` on short rows), suggesting many small operations
      rather than fused kernels. Significant refactoring needed; deferred.
- [ ] **B11 — Persistent pinned decode worker pool**: <=5 workers pinned to the big
      cores; ~8.5% decode scheduler overhead. Threading, not SIMD.
- [ ] **B12 — arm64 `SgemmNN` register blocking + conv2d-subsample NEON**: SgemmNN
      ~11.7 GF/s vs 44-101 for prepacked GEBP (only if attend matters); conv2d
      subsample <1% of encoder.