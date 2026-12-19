# ARM64 assembly acceleration and CPU-gate audit (2026-12-20, CIX P1)

## Scope and method

Audited every `*_arm64.s` file and its Go declaration/call sites in
`backends/simd`, plus the shared `*_asm.go` declarations compiled on arm64.
Checks performed:

- static instruction-family inventory of all arm64 assembly files;
- gate trace from each assembly entrypoint to its exported wrapper;
- `go vet ./backends/simd/...` on the arm64 host;
- gate-on/gate-off microbenchmarks for representative kernels;
- host feature read via `golang.org/x/sys/cpu.ARM64` and `/proc/cpuinfo`.

## Headline finding

**There is no ARMv9-specific assembly in this repository.** No arm64 assembly
file uses SVE/SVE2, I8MM, BF16/BFMLA, integer `sdot`/`udot`/`smmla`, FP16 FMLA
or SME instructions. The arm64 assembly is baseline ARMv8-A ASIMD/NEON F32 work
(`VFMLA`, `VFADD`, `VLD1`, `VST1`, `FMADDS`, `FMOVS`) or scalar FP used to avoid
Go bounds checks.

That makes the current gates correct: `arm64` build tags plus ASIMD runtime
flags are sufficient for the instructions actually emitted. It also means the
CIX P1's ARMv9 features are entirely unused by this assembly surface.

Host capabilities:

```text
ASIMD=true DP=true I8MM=true SVE=true SVE2=true FHM=true FPHP=true
/proc/cpuinfo: ... asimddp asimdfhm sve sve2 i8mm bf16 svei8mm svebf16 ...
RuntimeCapabilities: arch=arm64 neon=true vec=true dot=true sgemm=true
                     bf16=true pack=true rope=false activation=false
```

`HasBF16=true` here means **emulated BF16** using NEON/F32 widening and
`MOVHU`, not native `FEAT_BF16`. The `golang.org/x/sys/cpu.ARM64` struct exposes
`HasASIMDDP`, `HasI8MM`, `HasSVE/SVE2` and `HasASIMDFHM`, but not a BF16 bit;
native BF16 would need auxv `HWCAP_BF16` (bit 23) or `HWCAP_SVEBF16` parsing.

## Gate map

| Assembly group | Entrypoints | Requirement | Gate used | Correct? |
|---|---|---|---|---|
| Dot / AXPY | `sdotAsm`, `saxpyAsm` (`simd_arm64.s`) | baseline ASIMD | `HasDotAsm` from `cpu.ARM64.HasASIMD` | yes |
| Vector / norms / BF16 conversion | `vecAddAsm`, `vecMulAsm`, `vecScale*`, `rmsNorm*`, `toBF16Asm`, `bf16DotAsm`, `bf16Widen*`, `bf16Narrow*` (`vec_arm64.s`) | baseline ASIMD | `HasVecAsm` from `cpu.ARM64.HasASIMD` | yes |
| Vec mul-add | `vecMulAddAsm` | baseline ASIMD | `HasVecAsm` | yes |
| Exp | `expF32Asm` | baseline ASIMD | `HasVecAsm` plus fast-path range checks | yes |
| SiLU finish / div-one-plus | `siluFinishAsm`, `divOnePlusAsm` | baseline ASIMD | `HasVecAsm`; arm64-only const `HasDivOnePlusAsm` | yes |
| Depthwise conv | `convDW9Asm` | baseline ASIMD | arm64-only const `HasConvDWAsm` | yes (build-tag gate) |
| BF16 4-row dot | `bf16DotF32x4Arm64Asm` | baseline ASIMD | `HasVecAsm` | yes, after vet/ABI fix below |
| BF16 8-row GEMV | `bf16GemvRows8xAsm` | baseline ASIMD | arm64 const `bf16Gemv8Fast` **and** `HasVecAsm` | yes, after fix below |
| GEMM | `sgemmNTTileFMA`, `gebpMicroKernel`, `fmaMatrixArm64Asm`, `SgemmNNBlockedTo` | baseline ASIMD | `HasSgemmAsm` (`HasNEON && hasSgemmAsm`) | yes |
| NT weight packing | `packBNTAsm` | baseline ASIMD | arm64 const `hasNeonPack`; called inside `HasSgemmAsm` paths | yes |
| FFT / Conv1D | `fftButterfly2NEON`, `conv1dK3S1InnerNEON` | scalar FP only | `arm64` build tag | yes; the `NEON` names are historical |

No assembly entrypoint was found that requires an ARMv9 feature while relying
only on the ASIMD gate.

## Defects found and fixed

1. **`bf16x4_arm64.s` ABI metadata was wrong.** The assembler declared
   `$0-104` and stored results through `ret0..ret3`; `go vet` reported:

   ```text
   wrong argument size 104; expected $...-72
   unknown variable ret0; offset 56 is ret+56(FP)
   RET without writing to 4-byte ret+56(FP)
   ```

   The real frame is 56 argument bytes + 16 result bytes = 72. Fixed by
   changing the TEXT frame to `$0-72`, naming the four results in the Go
   declaration, and storing to `dot0+56(FP)`..`dot3+68(FP)`. Machine-code offsets
   were already correct, but vet/ABI annotation was not.

2. **`GemvRowsBF16Parallel` ignored the runtime ASIMD gate.** The 8-row arm64
   kernel was entered when build-time `bf16Gemv8Fast` and `cols%8==0` held,
   even if `HasVecAsm` had been disabled. Added `HasVecAsm` to the condition and
   a regression test that disables the gate on a multi-worker shape.

After both fixes, `go vet ./backends/simd/...` passes and the targeted BF16 and
capability tests pass.

## Measured acceleration (baseline NEON, not ARMv9)

Opt-in `BenchmarkArm64AsmGateAudit` toggles each runtime gate while running the
same Go wrapper. Five samples, `GOMAXPROCS=2 nice -n 10`; medians:

| Kernel | Gate on | Gate off scalar | Speedup |
|---|---:|---:|---:|
| VecAdd, n=1<<20 | 570 µs | 1,038 µs | 1.8× |
| Sdot, n=4096 | 1.14 µs | 6.77 µs | 5.9× |
| SgemmNT, 126×1280×1280 | 25.7 ms | 163.3 ms | 6.4× |
| BF16→F32 widen, n=1<<20 | 227 µs | 881 µs | 3.9× |
| ExpF32, n=4096 | 14.6 µs | 125.8 µs | 8.6× |

These confirm the gated paths are genuinely faster than their scalar fallbacks
on this CPU. Raw sample logs were deleted; only the medians and the opt-in
benchmark remain.

Command:

```bash
go test ./backends/simd/runtime -run '^$' \
  -bench '^BenchmarkArm64AsmGateAudit$' -benchtime=100x -count=5
```

## Unrelated pre-existing failure

`TestSgemmNTPackedOnlyParity/dispatch/m4/n64/k128/a0.75` fails with a
`2.44140625e-4` F32 difference. It reproduced after reverting this audit's
changes, so it is not introduced by the fixes above and is outside the
assembly-gate scope.

## Recommendations for actual ARMv9 acceleration

If the unused SVE2/I8MM/BF16 capability on this host should be exploited, add
new kernels rather than relabelling the existing ones:

- `HasASIMDDP` gate for integer `sdot`/`udot` Q8/Q5 kernels;
- `HasI8MM` and a parsed `HWCAP_BF16` gate for `bfmmla`/`bfmlal` F32/BF16 GEMV;
- `HasSVE2` gate for scalable F32/BF16 GEMM with a NEON fallback;
- `HasASIMDFHM` only for genuine FP16-weight paths;
- released-fixture parity plus gate-on/gate-off calibration before any path
  becomes a default.

Do not treat `HasBF16` in `RuntimeCapabilities` as native BF16 support; it is
the emulated NEON/F32 path.
