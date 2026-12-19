> **Historical log (superseded).** The full engineering log of the Cohere Transcribe 2.0 (ASR) + who diarization campaign — investigations, measurements, rejected levers and superseded plans — retained per the [history](README.md) conventions. Current pending work lives in [`plan.md`](../../plan.md); the user-facing results are summarised in [docs/speech/cohere-transcribe-diarize.md](../speech/cohere-transcribe-diarize.md).

# go-pherence — Cohere Transcribe 2.0 (ASR v2, 2B) native Go port

## CURRENT: parity verified (Go == C byte-exact); decode fixed (≤5 threads), encoder GEMM at OpenBLAS parity — remaining gap is non-GEMM work (2026-12-18)

**Parity is done and stable.** Go reproduces the C reference byte-exactly on
all fixtures; the earlier garbage-transcript saga was **corrupt model weights
(bit-rot)** — a data bug, fixed by a full pinned re-download (SHA-256 ==
`fa297096…1319e30`); `TestDecoderSequences` is 35/35 oracle-identical. The
SIGBUS watch item is CLOSED (environmental: zram swap-in failure under host
memory pressure — see "SIGBUS watch item CLOSED" below).

**Active work: the C-vs-Go performance gap** (C = `/home/me/scratch/cohere-asr.c/
cohere_asr`, antirez's C, OpenBLAS+OpenMP, 8 threads on the 8 big cores). Clean
idle alternating A/B on atp-35s, both pinned to the 8 perf cores, 169 tokens:

| phase | C | Go (gp=8) | gap |
|---|---|---|---|
| encoder | 8.0 s | 10.9 s | 1.36× |
| decoder | 2.7 s | 5.2 s | **1.93×** |
| wall | 10.7 s | 16.1 s | 1.50× |

**Headline finding (Item 4 below): Go decode is ~1.6× faster on ≤5 OS threads
than on 8** — gp=4 decodes atp-35s in **3.24 s** vs **5.2 s** at gp=8 (sharp
threshold: gp4 3.24 / gp5 3.75 / gp6 5.02 / gp8 5.28 s). It is a **thread-count
effect, not core-count** (gp=4 on 4 cores = 3.26 s ≈ gp=4 on 8 cores = 3.24 s),
and it is **neither the GEMV worker count** (capping the decode GEMV path at 4
workers leaves decode at 5.2 s) **nor GC** (GOGC=off changes nothing). Encode is
the opposite — it wants all 8 (gp=4 encode = 16.3 s). Decode and encode have
*opposite* optimal thread counts under one process-wide GOMAXPROCS; the exact
mechanism is still unidentified, but the fix is landed and verified.

**Fix landed + verified (2026-12-18):** `Transcribe` (native.go) drops
`runtime.GOMAXPROCS` to `decodeGOMAXPROCS = 4` around the decode (`generate`)
call and restores the caller's value afterward (never raising); encode keeps the
full count. A runtime switch reproduces the start-up gp=4 speed: atp-35s
**decode 5.2 s → 3.27 s** (enc unchanged 10.8 s); **parity 8/8 +
`TestDecoderSequences` 35/35** (worker count only — per-row accumulation order
untouched, bit-safe). Decode gap vs C is now **1.21×** (3.27 vs 2.7 s); the
**encoder** (10.8 vs 8.0 s — Item 5: its GEMM is at OpenBLAS parity, so the gap is non-GEMM work) is the dominant remaining
gap. Do NOT re-attempt the reverted GEMV worker caps — they capture none of this.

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
        **Recurred a 2nd time** (2026-12-13): SIGBUS in `gebpMicroKernel`
        (gebp_arm64.s:54, packed-B read one page past a mapped region) during
        the first `TestDecoderSequences` run after the attend-NN change — a
        different kernel, an untouched code path (encoder FF prepacked GEMM,
        k=1280/n=3840). **8 subsequent runs clean** (3 + 5 stress); dmesg shows
        no EDAC/mCE/hardware errors. Same profile: one-off, unreproducible,
        arm64 asm GEMM kernel, parallel-worker load. **3 further stress runs at
        12 workers** (fb3f727e worker scaling — more concurrent
        `gebpMicroKernel` calls): no recurrence. Still not understood;
        keep watching — if it returns a 3rd time, build a stress harness and
        catch it under delve with the exact buffer addresses. Not a blocker.
        **RESOLVED 2026-12-16**: a stress harness caught the 3rd occurrence
        family — root cause is **environmental**: zram swap-in failure under
        host memory pressure (llama-server cgroup growth + 18.5 GB phi-4
        loads on a 62 GB box). `dmesg` showed `zram: Decompression failed!`
        + `Read-error on swap-device` at the crash window; the arm64 kernels
        are innocent victims (faulting pc = wherever a swapped-out f32 weight
        page failed swap-in). See "SIGBUS watch item CLOSED" section below.
        Closed — do not re-open without new evidence.

## Phi-4-mini-instruct support + arm64 runtime fixes (2026-12-15)

**Phi-4-mini (microsoft/Phi-4-mini-instruct, `Phi3ForCausalLM`, 3.8B bf16) now
runs end-to-end on CPU** via the existing `LoadLlama` + Llama graph + `llmgen`:
`llmgen -model /home/me/scratch/phi-4-mini-instruct -prompt "The capital of
France is" -tokens 32` emits coherent text ("… Paris. The Eiffel Tower is
located in Paris. …"). Load 23.3 s (7.6 GB safetensors → f32, 18.5 GB RSS);
~1.0 tok/s (~965–1020 ms/token) under external llama-server contention — this
is the **optimization baseline**, not a finished number. Model lives at
`/home/me/scratch/phi-4-mini-instruct` (never in the repo).

What it took (all reuse of existing machinery; no new kernels):

- **Fused-tensor split** (`model/llama.go`): the checkpoint ships
  `self_attn.qkv_proj` ([q|k|v] rows, 5120×3072) and `mlp.gate_up_proj`
  ([gate;up], 16384×3072) — no separate q/k/v or gate/up tensors exist.
  Probed once at layer 0 (`hasMergedQKV`/`hasMergedGateUp` via `tryLoad`),
  split row-wise per layer via `loadRaw`+`splitT`; the parts replace the fused
  buffer so **memory is unchanged**. Order matches HF modeling_phi3.py:180
  (q = rows [0,3072), k = [3072,4096), v = [4096,5120)) and :67
  (`chunk(2, dim=-1)` → gate first half, up second half). `large =
  HiddenSize ≥ 3000` → 3072 → NT path, no transpose (same as other large
  models → the prepacked GEBP kernels apply directly).
- **LongRoPE + partial rotary** (`model/rope.go`, `model/common/config.go`):
  new config fields `partial_rotary_factor`, `original_max_position_embeddings`,
  nested `rope_scaling`. `ropeGeom()` derives halfDim = rotDim/2 = 48
  (0.75×128; 32 dims pass through). `buildRoPETable` routes through
  `simd.BuildRoPEFreqsWithFactors(maxSeq, 48, 96, θ, long_factor)` — the
  factors builder's `pos·θ^(−2i/nDims)/factor[i]` is algebraically identical
  to HF's `pos·inv_freq[i]` (rope_utils.py). Attention scale
  `sqrt(1+ln(131072/4096)/ln(4096)) ≈ 1.19024` multiplies every cos/sin entry
  (HF scales cos/sin inside the rope embedding, modeling_phi3.py:378-379).
  Derived once in LoadLlama into `m.ropeFactors`/`m.ropeAttnScale`; long vs
  short factor chosen by HF rule (expanded > original → long).
- **RoPE call-site coalescing**: the four generic rope sites (forward_layer,
  cpu_prefill, batch_prefill CPU fallback, runLegacyCPUToken) now call one
  `m.applyRoPEQK` helper that branches partial vs full internally; Gemma4's
  dual-table path untouched.
- **GPT-4o tokenizer mode** (`loader/tokenizer/tokenizer.go`): phi4's
  tokenizer.json is a bare BPE (200019 vocab + 12 added) with a GPT-4o Split
  pretokenizer. The repo's byte table (`getByteEncoder`: Latin-1 literal +
  chr(256+n) complements, SHY excluded) **already matches GPT-4o exactly** —
  only the split regex was missing. Added `gpt4oSplitSource/Regex` (RE2-safe:
  the `\s+(?!\S)` alternative is dropped; `splitWhitespaceRuns` emulates it,
  as for GPT-2) + `byteLevelGPT4o` detection. **Verified against the o200k_base
  oracle (gpt-tokenizer via bun): 6/6 test strings tokenize to identical IDs**
  (contractions one piece, `\p{N}{1,3}` digit grouping, case-class splits,
  non-ASCII). Special tokens: `<|endoftext|>`=199999, `<|assistant|>`=200019.
- Tied embeddings (`lm_head.weight` absent from the checkpoint) already handled
  (`m.LMHead = m.EmbedTokens`); multi-shard safetensors already handled by
  `weights.OpenSafetensors`.

**Pre-existing bugs found & fixed along the way** (both reproducible on clean
HEAD `1cc155d5`, unrelated to phi4):

1. **arm64 `RMSNormBF16` SIGSEGV** — `rmsNormBF16Asm` called
   `BL ·rmsNormAsm`/`BL ·toBF16Asm` relying on frame-pointer aliasing between
   identical arg frames; the arm64 BL pass-through faulted (wild `w` pointer).
   Deterministic: any run reaching `RMSNormBF16` on arm64 crashed (gemma3 BF16
   norm, gemma4 PLI). **Fix: compose at Go level** (`rmsNormAsm` +
   `toBF16Asm`); removed both arch `rmsNormBF16Asm` TEXTs (amd64's was a
   correct self-contained duplicate — coalesced away). Verified: standalone
   16-elem test passes; `TestCPUPrefillMatchesSequential` (crashed 3/3 before)
   now ok; arm64/amd64/riscv64 all build. The only asm→asm `BL` pass-throughs
   in the runtime were these two — no other instances of the pattern.
2. **amd64/riscv64 build break** — `div_one_plus_other.go` (`!arm64`) defined
   `HasDivOnePlusAsm = false` but no `divOnePlusAsm`, which shared
   `div_one_plus.go` references → `undefined: divOnePlusAsm` on every non-arm64
   build (broken since the Cohere SiLU stack; the repo only ever built
   aarch64). Fix: scalar stub in `div_one_plus_other.go` (never called; the
   `HasDivOnePlusAsm` guard comes first).

**New known pre-existing failure — do not chase (out of phi4 scope):**
`TestDecodeLoopGolden/gemma4_pli` expects `[1 5 9 2 7 3 6 9 12 7 6 9]`, gets
`[… 0 0 0 0 0 0]`. Bisect: the test+golden were created in `1677417a` **in a
crashing state** (SIGSEGV — the same rmsNormBF16Asm pass-through), so the
golden was never validated on arm64; at `37480122^` (ad7f4b14) it runs and
emits zeros cleanly; at HEAD it crashed (pass-through) until fix #1 above
restored the pre-crash behavior (zeros). The zeros are a **gemma4-PLI decode
bug older than 37480122**, masked by the crash. Do not re-record the golden
(zeros are degenerate output); investigate the gemma4 PLI path separately. The
other three subtests (llama_plain, qwen3_qknorm, gemma3_preffn) pass.

**Worker-cap coalescing experiment — tried, measured, reverted.** The uncapped
`GOMAXPROCS` worker pattern (barrier-style parallel-for) existed in six more
places beyond `SgemmNTPrepackedParallelTo` (GemvRowsParallel,
gemmRowsParallelDots, GemmRowsBF16Parallel, SgemmNNParallelTo,
GemmRowsParallel, GQA attention_parallel). Coalesced them behind a
`parallelWorkers()` helper capped at 8 (the 0f66bac8 policy) — bit-exact
(parity 8/8, TestDecoderSequences, TestCPUPrefillMatchesSequential all pass) —
then A/B'd cap-8 vs cap-12 on the two real consumers:

- **phi4 decode** (GemvRowsParallel, DRAM-bound, 128 GEMV/token): 10
  alternating runs, both orderings — cap-12 median 1033 ms/tok vs cap-8 1121
  (uncapped −7.8%; 8 of 10 cap-12 runs landed below cap-8's 10-run minimum of
  1064). Per-round wins were mixed in the reversed run, but the median held in
  both orderings.
- **cohere en_us** (5 alternating rounds, load ~10): encode median 12.8 s
  (uncapped) vs 15.1 s (capped) — 4/5 rounds uncapped; decode median 2.68 vs
  2.60 s — contradictory (uncapped won 4/5 rounds, capped won the median) =
  noise.

**Decision: reverted** (tree back to `8c939dc0` for those files). The proven
cliff (0f66bac8) is specific to the *compute-bound* GEBP tile kernel — its
barrier × oversubscription tail dominates there. The GEMV/GEMM-rows/attention
paths are DRAM-bound: workers stall on memory, so extra goroutines add
memory-level parallelism (more outstanding read streams) rather than FMA-issue
pressure — the cap buys nothing while costing stream count. **Do not re-attempt
extending the GEBP cap-8 policy to the memory-bound paths without new
idle-machine evidence.** (All measurements here were under external
llama-server contention, load ~8–10 — medians only, per house methodology.)

## BF16 decode weights for Phi-4: built, fixed, measured — NEGATIVE (2026-12-16)

**Hypothesis**: decode is weight-bandwidth-bound (~15.2 GB F32/token for
Phi-4-mini at ~760 ms/tok ≈ 20 GB/s vs a ~40 GB/s roofline), so streaming
native-BF16 copies (7.6 GB/token) via a new parallel BF16 GEMV should ~halve
decode time. **Verdict: falsified on this machine — BF16 is 1.6× SLOWER
end-to-end. Kept as an opt-in `-bf16-weights` flag; default path unchanged.**

### What was built

- `backends/simd/runtime/bf16x8_arm64.s` — `bf16GemvRows8xAsm`: 8-row NEON
  kernel; BF16 pairs widened inline (VSHL #16 even; VUSHR+VSHL odd), even/odd
  partial sums in V0–V7/V16–V23, merged with FADD, hsummed via scalar FADDS.
- `GemvRowsBF16Parallel` (gemv.go): deinterleaves x into xe/xo, rows split
  across workers, 8-row fast path when `cols%8==0`, serial `GemvRowsBF16`
  fallback otherwise (arm64 serial path uses the 4-row `bf16DotF32x4` because
  `gemvRowsBF16x8` is amd64-only).
- `model/bf16_decode.go`: `toBF16` (truncate; lossless for BF16-native
  checkpoints), `BF16Weight`, `EnableBF16Decode` (copies of all 7 dense
  projections + LM head; F32 retained for batched prefill; +~2 B/param RSS),
  `mvBF16`; `LlamaModel.UseBF16Decode`/`LMHeadBF16`, per-layer `*Wbf` fields.
- `cmd/llm/llmgen`: `-bf16-weights` flag. Tests: kernel parity vs float64
  reference, parallel-vs-serial parity (tolerance; exact on the cols%8!=0
  fallback), structured + single-row regression tests.

### The kernel bug: scalar FP writes clobber the vector register (IMPORTANT)

The first kernel failed parity on rows 3/4 with values that looked like
cross-talk. After extensive isolation (single-WORD merge tests, lane dumps,
`dotRowsx4` sanity — all individually correct), the root cause:

**On this core, a scalar FP write to `Fn` (FMOVS/FADDS) overwrites `Vn[31:0]`
AND zeroes `Vn[127:32]`.** The hsum section used F4/F9 as accumulators for all
eight rows: row 0's `FMOVS R12, F4` zeroed V4's upper lanes *before* row 4's
hsum read V4, and row 4's own F4 write destroyed its own source mid-hsum —
row 4 returned lane-0-only. Proven directly: V4=[10,20,30,40] + `FMOVS(99)→F4`
→ V4=[99,0,0,0]. **Fix: hsum accumulators moved to F13/F14** (V13/V14 unused
in the kernel, so the clobber is harmless). All parity tests pass; do NOT
"simplify" back to F4/F9 (comment in the .s file).

Secondary discovery: a leftover DEBUG2 block in the kernel wrote 64 B past
`out` (heap corruption that polluted earlier observations — V20pre=[5,5,5,5]
etc.). Removed; `.s` files with a leading `//go:build` line are silently
dropped by `go list` (use `_arm64.s` naming); asm functions need bodyless Go
decls; the runtime package is named `simd`, not `runtime`.

### Performance verdict (idle machine, load <2, 3-round medians)

| | F32 | BF16 (12w) | BF16 (cap-8) |
|---|---|---|---|
| phi4 ms/tok (32 tok) | **757–762** | 1237–1243 | 1528–1615 |

- **cap-8 made it WORSE** (reverted): the 3072×3072 "8-worker peak" (22.7 GB/s
  vs 7.7 at 12w) was an **L3-residency artifact** — 18.9 MB fits in L3,
  end-to-end streams 7.6 GB from DRAM where more workers = more MLP. The LM
  head (1.2 GB, DRAM-resident) confirms: 12w = 38.6 GB/s vs 8w = 27.2 GB/s.
- **The kill shot**: at the DRAM-resident LM head shape, BF16 achieves
  **38.6 GB/s vs F32's 39.9 GB/s** — BF16 moves half the bytes but its
  ~0.83 inst/weight (inline widening) vs F32's ~0.50 cancels the bandwidth
  advantage entirely. Even in the optimal regime BF16 cannot beat F32 here;
  decode is instruction/effective-bandwidth limited, not raw-bandwidth
  limited, and per-call deinterleave+alloc overhead tips it further.
- GOMAXPROCS=1: F32 1146 ms/tok; BF16 2131 (serial fallback — slow 4-row
  path, `gemvRowsBF16x8` is amd64-only). Single-thread kernel bench (L3
  shapes) had BF16 *faster* per call (1.58 vs 2.06 ms) — all kernel benches
  are L3 artifacts; only the LM-head bench is DRAM-representative.
- **Flaky crash watch item**: one run (GOGC=off) produced garbled output +
  a `sgemmNTBlockedParallelTo` goroutine dump; 5 subsequent runs clean, and
  the binary md5-matched the clean runs. Not reproduced ⇒ not fixed, per
  house rule; counts toward the SIGBUS watch item (2 prior occurrences).

**Do not re-attempt BF16 decode weights on this machine without evidence that
the F32 GEMV path has been made instruction-competitive first** (e.g. a wider
F32 kernel or prepacked activations); the bandwidth halving is real but the
widening overhead eats it.

## Phi-4 hardening + SIGBUS watch item CLOSED: zram swap under memory pressure (2026-12-16)

### Phi-4 correctness hardening

- **Chat-template wrapping** (`prepareGenerateTokens`): phi3 checkpoints now
  auto-wrap `<|user|>{prompt}<|end|><|assistant|>` (the checkpoint
  tokenizer_config.json shape — no newlines), following the established
  gemma4/qwen3 convention: wrap only when the tokenizer's InvVocab carries
  the chat specials (`<|user|>`=200021, `<|end|>`=200020,
  `<|assistant|>`=200019); a phi3 tokenizer without them is untouched.
  `Generate` wraps internally, so every entry point is covered. Verified
  end-to-end: instruct-style answers; prompt count = content + 3 special IDs.
- **Golden output test** (`model/phi4_golden_test.go`): chat-wrapped
  "What is the capital of France?" + 16 greedy tokens locked as exact IDs;
  gated on `PHI4_MODEL_DIR` (default scratch path, skips when absent).
  **Bit-stable across GOMAXPROCS 12/4/1** — single-writer-per-output-element
  GEMV/attention keeps accumulation order fixed. Fast unit test
  (`TestPhi3ChatTemplateWrapping`) pins the wrap IDs without weights.
  **Environmentally fragile**: see the SIGBUS section below — an all-zero
  golden failure under memory pressure is the environment, not a regression.
- **LongRoPE + partial rotary numerically validated**
  (`model/rope_phi4_test.go`): scalar reference transcribed from HF
  (`rope_utils.py::_compute_longrope_parameters`,
  `phi4_modeling.py::rotate_half`) vs the production path (`ropeGeom`,
  `ensureRoPE`, `applyRoPEQK`): 8 positions × 48 pairs cos/sin + 2-head
  rotation + tail pass-through, tol 2e-6 — PASS. Findings: (1) HF's
  `_longrope_frequency_update` dynamic long/short switch is a **no-op** for
  type "longrope" (`seq_len` explicitly unused — both branches register the
  same long_factor-based inv_freq), so LoadLlama's static long-factor choice
  matches HF exactly; (2) HF materializes `ext_factors` as float32 — the
  reference must round `long_factor` through float32 or see ~2.4e-5 angle
  error at pos=1000. Fixed the misleading `RopeScalingJSON` comment (factor
  arrays are per rotary **pair**, rotary_dim/2 = 48, not "rotary dimension").

### SIGBUS watch item (item 10) — ROOT CAUSE FOUND, CLOSED

A 10-run golden-test stress loop reproduced the "unreproducible": **9/10
failures** (all-zero generated tokens) plus, in the first loop, two SIGBUS
crashes with the same signatures as the 2026-12-12/13 occurrences
(`dotRowsx4Asm`, `sgemmNTTileFMA` workers).

**Root cause: host memory overcommit + zram swap failure — not a code bug.**

- `dmesg` at the crash window: `zram: Decompression failed! err=-6/-1` +
  `Read-error on swap-device` (18:07:23/18:10:35) — exactly the SIGBUS runs;
  `kswapd0: page allocation failure: order:0` + journald "Under memory
  pressure" (18:13:02).
- The box is overcommitted: llama-server (this session's inference server,
  own cgroup, **52 GB limit**) grew 30→40.6 GB across the day; a phi-4 test
  load is 18.5 GB RSS (7.6 GB bf16 safetensors → f32; the f32 copies are
  **anonymous, swappable** pages); host has 62 GB. 40.6 + 18.5 + cache > 62
  → kswapd → zram → f32 weight pages swapped out → under pressure zram's own
  allocations fail → corrupted/incomplete compressed slots → swap-in SIGBUS
  (crashes) or silently bad/zero pages (garbage). NaN/zero logits then
  cascade: token 0 → degenerate continuation → zeros forever.
- **Not disk**: both shards scan with **zero 4K zero-pages**; sizes match HF
  exactly; shard-2 sha256 identical across reads before/after drop_caches;
  the cohere model still hashes `fa297096…1319e30` (known-good). AER
  counters all zero; no NVMe errors.
- **Not stale zram slots**: `swapoff/swapon` reset (systemd re-added at
  priority -2) did not fix it; the trigger is pressure, not old slots.
- **Recovery proof**: `drop_caches` + killing the stress loop → llmgen
  coherent immediately; golden PASS (36 s) with llama-server back at ~31 GB.
  Failure rate tracked llama-server growth: ~0% early (30 GB), 40% mid-day,
  90% at 40.6 GB.
- The BF16-session "flaky garbled run (GOGC=off)" and both prior SIGBUS
  occurrences are the same environmental failure — GOGC=off raises heap
  pressure, making swap-out more likely.

**The arm64 kernels are innocent victims**: the faulting pc is wherever the
read happened to be when a swapped-out f32 weight page failed swap-in. Do
not "fix" the kernels.

**Mitigations / rules going forward**
- phi-4 golden/stress tests are **environmentally fragile on this box**: run
  them only when llama-server's cgroup is small (<~35 GB) and nothing else
  heavy is loading models. Check `dmesg` for zram/swap errors before blaming
  code.
- Structural follow-up (not done): the loader's bf16→f32 conversion doubles
  RSS (7.6→15.2 GB anonymous). Keeping decode weights as mmap'd bf16 with
  inline widening would make phi-4 pressure-tolerant; until then phi-4 on
  this box shares RAM with a 52 GB-capped inference server and will
  intermittently swap.

## C-vs-Go baseline: the first direct comparison — C is 1.9–2.7× faster (2026-12-16)

Goal restated by the user: **make the Go/asm code as fast as or faster than C**.
This is the first time the C reference was actually timed (all prior benchmarking
was Go-vs-Go). Reference: `/home/me/scratch/cohere-asr.c/cohere_asr` (antirez's C,
-O3 -march=native, **linked against OpenBLAS + OpenMP** — its GEMM/GEMV/attention
all go through `cblas_sgemm`/`cblas_sgemv`; OpenBLAS forced to 1 thread per
OpenMP parallel region, **8 OpenMP threads default** = the 8×A720 big cores).

### Idle A/B (alternating rounds, load 0.5–5, medians)

| fixture | C | Go | C advantage |
|---|---|---|---|
| en_us 10.02 s | **4.46–4.61 s** (5 rounds, tight) | 8.33–9.41 s | **~2.0×** |
| atp-35s 35.0 s | **12.32–13.19 s** | 34.24–35.72 s | **~2.7×** |

Under heavy contention (load 8–10, llama-server active) the gap shrinks to ~1.1–1.2×
because C's OpenMP barriers degrade 3.6× (4.6→16.4 s) vs Go's 2.1× (9.4→19.8 s).
The fair (idle) comparison is the one above.

### Phase breakdown (en_us, from each binary's own JSON stats)

| phase | C | Go | gap |
|---|---|---|---|
| load+startup | ~1.44 s | ~2.87 s | 2.0× |
| encoder | 2470 ms | 3805 ms | **1.54×** |
| decoder | 550 ms (15.7 ms/tok) | 1656 ms (47.3 ms/tok) | **3.01×** |
| inference total | 3021 ms | 5461 ms | 1.81× |

C's decoder runs at **~38.7 GB/s** (roofline); Go's decoder GEMV path delivers
only **~25 GB/s** attributable to the kernel, ~13 GB/s end-to-end.

### pprof findings (TestProfileEncode / TestProfileDecode, en_us)

- **Encode: `gebpMicroKernel` = 76% flat** — the encoder gap is purely the GEMM
  microkernel vs OpenBLAS SGEMM. (`packBNTAsm` 6.5% + `bf16WidenToF32Asm` 5.5%
  are load-time costs inside the profile window.)
- **Decode: `dotRowsx4Asm` = 52% flat**, `sgemmNTTileFMA` 15% + `sdotAsm` 12%
  (attention), futex/stealWork ~7% (goroutine sync). Note the F32 8-row GEMV
  path is `dotRowsx8_other` = 2× `dotRowsx4` — **there is no dedicated arm64
  8-row F32 GEMV kernel** (only the BF16 one from 55849889).

### Key facts uncovered

- **The Cohere checkpoint is BF16 on disk** (1779 BF16 tensors, ~2.1 B params).
  Both C and Go widen BF16→F32 at load (C must — OpenBLAS is F32-only); Go
  materializes 4.3 GB of F32 copies. The chip has BF16 hardware (BFDOT/BFMMLA)
  that neither path uses.
- Accumulation-order changes are **empirically parity-safe**: C (OpenBLAS) and
  Go (gebp/dotRows) already use different kernels/orders yet match C's
  transcripts byte-exactly on all 8 parity checks — greedy argmax absorbs
  last-ulp differences on these fixtures. (Still: every op-form change must
  pass the 8-check suite.)

### Strategy to close the gap

- **A. F32 kernel parity (gets ≈C)**: reblock gebp toward OpenBLAS-level ILP;
  dedicated 8-row arm64 F32 GEMV kernel targeting 39 GB/s; cut per-call
  sync/attention overhead (persistent pool / fused decode step); speed up or
  defer load-time widen+prepack (2.55 s of the 2.87 s load).
- **B. BF16 hardware (the "faster than C" lever)**: keep weights BF16 (half the
  load, half the GEMV bandwidth) + BFDOT/BFMMLA kernels (2× MACs/instruction,
  no inline-widening instruction tax that killed 55849889's approach). C cannot
  follow here (OpenBLAS is F32-only). Parity risk is higher (activation BF16
  rounding) — must pass the 8-check suite; do after A.
- **C. cgo+OpenBLAS** — rejected: the goal is the Go/asm code being fast, not
  delegating to a C library.

Attack order: decode GEMV kernel → encode gebp → load → attention/sync → BF16.

### Item 1 — dedicated 8-row arm64 F32 GEMV: built, bit-exact, NEGATIVE (2026-12-17)

Strategy A's "dedicated 8-row arm64 F32 GEMV kernel targeting 39 GB/s" was
built (`dotrowsx8_arm64.s` — a true single-kernel 8-row NEON GEMV mirroring
`dotRowsx4Asm`'s per-row op order, 9 load streams in flight vs 5) and is
**bit-exact** (`TestDotRowsx8MatchesTwoDotRowsx4`, parity 8/8,
`TestDecoderSequences` all pass). **Verdict: no faster than the existing path —
reverted.**

- **A/B (alternating rounds, identical contention, atp-35s decode):** 8-row
  medians 5484/5518/5300/5438 ms vs 4-row 5226/5222/5371/5406 ms — 4-row wins
  3 of 4 rounds by 32–296 ms. The extra load streams buy nothing.
- **Why (the key fact):** decode is **73% GEMV** (`dotRowsx8Asm` flat, profile)
  but it is **DRAM-bandwidth/page bound, not MLP bound**. The 4-row kernel
  already saturates the achievable bandwidth; 8 concurrent 4 KB row-streams
  thrash DRAM pages instead of helping. "39 GB/s via a wider kernel" is not
  attainable this way.
- **Kernel bug re-found + fixed (same class as the documented BF16 bug above):**
  the first 8-row reduce accumulated into F0–F7 = the *live* V0–V7 being hsummed;
  a scalar FP write to `Fn` zeroes `Vn[127:32]`, destroying lanes 1–3 before
  they were read (cols ≥ 4 returned garbage; cols 1–3 passed via the scalar
  FMADDS path). Fix: extract all four lanes to GPRs (R12–R15) *before* any F{r}
  write — probe-verified (F0=300). The extract-first variant of the F13/F14 cure.
- **Reverted** (no benefit + 294-line asm complexity + slight regression risk),
  per the b6f021a6 "no gain → revert" precedent. The pre-existing `dotRowsx8`
  Go fallback (2× `dotRowsx4` → 2× `dotRowsx4Asm`) is restored on arm64.

**Hardware discovery that reframes the campaign:** this SoC exposes **`bf16`
(FEAT_BF16 → BFDOT/BFMMLA)**, plus `asimddp`, `i8mm`, `asimdhp`, `svebf16`
(/proc/cpuinfo). Strategy B — BF16 weights + native BFDOT/BFMMLA, "the
faster-than-C lever" — is **hardware-feasible**. Native BFDOT removes the
inline-widening instruction tax (~0.83 vs ~0.50 inst/weight) that killed
55849889, so that gate ("make F32 GEMV instruction-competitive first") is
addressed by the kernel itself rather than by a wider F32 path (which item 1
just showed is a dead end). **The decode lever is halving the bytes (BF16),
not more F32 load streams.**

### Item 3 (BF16) assessment — inline-widen path re-measured on decode shapes: MIXED (2026-12-17)

Before committing to native BFDOT, re-ran the DRAM-resident decode-shape GEMV
benchmark (rotating 8-copy weights, `ZZ_GEMV_PAR=1`) comparing the F32 path
against the **parity-safe inline-widen BF16 path** (`GemvRowsBF16Parallel` →
`bf16GemvRows8xAsm`: BF16 weights widened inline to F32, F32 activations — the
checkpoint *is* BF16 so the widening is lossless and only the accumulation
order changes, the established parity-safe class). gp=8 (pinned big cores),
BF16/F32 wall-time ratio per call:

| role | rows×cols | BF16/F32 |
|---|---|---|
| K/V | 512×1024 | 1.43× (slower) |
| Q/O | 1024×1024 | 1.08× (slower) |
| down | 1024×3072 | 0.87× |
| gate/up | 3072×1024 | **0.66×** |
| LM head | 16384×1024 | **0.58×** |

(The pattern holds at gp=4 and gp=12; gp=1 BF16 is 2–4× slower because the
serial fallback uses the 4-row widen path. Absolute GB/s is contention-noisy —
the *direction* is the signal.)

**Finding: BF16 (inline-widen) helps large-row GEMVs, hurts small-row ones.**
The half-byte bandwidth win is eaten on small shapes by the ~0.83-inst/weight
widening tax + per-call deinterleave/alloc. This re-confirms 55849889 at the
kernel level and explains its end-to-end failure.

**Implication:** Cohere decode is dominated by the large-row FFN (3072) + LM
head (16384) GEMVs, where BF16 wins 0.58–0.66×. A **hybrid** (BF16 inline-widen
for rows ≥ ~2048, F32 for the small attention GEMVs) would be **parity-safe**
(F32 activations) and capture the large-shape wins without the small-shape
losses. Native BFDOT (the original item-3 plan) removes the widening tax but
requires **BF16 activations**, risking Cohere's byte-exact-vs-C oracle (C
computes F32) — settleable only by end-to-end integration + the 8-check suite.

**Campaign status:** item 1 (wider F32 GEMV) NEGATIVE; item 2 (gebp reblock) a
dead end (kernel is FMA-issue/LD1R-latency bound; reblock is a memory
optimization; MR=6 already failed); item 3 (BF16) inline-widen baseline MIXED
(above), BFDOT variant pending a parity-risk investment decision.

### Item 4 — decode threading: the 1.6× lever is OS-thread count, not GEMV workers (2026-12-17)

After items 1–3 (wider F32 GEMV: NEGATIVE; gebp reblock: dead end; BF16
inline-widen: MIXED), the user pushed back on "the gap isn't closable" and the C
reference was timed head-to-head. Clean idle alternating A/B (both pinned to the
8 perf cores, atp-35s, 169 tokens): C enc 8.02 s / dec 2.75 s; Go gp=8 enc
10.86 s / dec 5.20 s. C's decoder (16.3 ms/tok ≈ 37 GB/s at ~600 MB F32/token)
is at the DRAM roofline; Go gp=8 (30.8 ms/tok ≈ 19.5 GB/s) leaves ~half the
bandwidth unused.

**The decode sweep (the key data).** Lowering GOMAXPROCS speeds up decode and
slows encode — opposite directions:

| GOMAXPROCS | taskset | encode | decode |
|---|---|---|---|
| 4 | 4 cores | 17.87 s | **3.26 s** |
| 4 | 8 cores | 16.31 s | **3.24 s** |
| 5 | 8 cores | 15.21 s | **3.75 s** |
| 6 | 8 cores | 13.28 s | 5.02 s |
| 8 | 8 cores | 10.86 s | 5.28 s |

Three conclusions:
1. **Thread count, not core count.** gp=4 on 4 cores (3.26 s) ≈ gp=4 on 8 cores
   (3.24 s). The lever is the number of OS threads, not how many cores they span.
2. **Sharp threshold between gp5 and gp6** (3.75 → 5.02 s). Decode wants ≤5
   threads; ≥6 collapses to ~half the bandwidth.
3. **Not the GEMV worker count, not GC.** Capping `gemmRowsParallelDots`
   (batch=1 — the decode GEMV path: decoder.go routes every projection + the
   16384×1024 LM head through `gemmRows`→`GemmRowsParallel`) at 4 workers while
   GOMAXPROCS=8 leaves decode at 5.2–5.4 s (no gain; the two GEMV caps tried
   here were reverted). `GOGC=off` at gp=8 also changes nothing (5.34 s). So the
   effect is global-threading and the mechanism is **not yet identified**
   (candidates: Go scheduler spin/steal on the surplus P's, background-thread
   DRAM contention, or MLP/DRAM-controller saturation at ≥6 threads).

Path correction worth keeping: the decode GEMV path is `gemmRowsParallelDots`
(via `gemmRows`), **not** `GemvRowsParallel`/`gemvParallel` — the latter is only
used by `llama.go` and Cohere's decoder-unused `linearForward`. Caps placed in
`GemvRowsParallel` are dead for Cohere decode.

**Fix landed + verified (2026-12-18).** `Transcribe` (native.go) now drops
`runtime.GOMAXPROCS` to `decodeGOMAXPROCS = 4` around the `generate` (decode)
call and restores the caller's value afterward (never raising); encode runs at
the full count. **A runtime switch does reproduce the start-up gp=4 decode
speed** — atp-35s decode **5.2 s → 3.27 s** with encode unchanged (10.8 s), so
the effect is purely the decode loop's OS-thread count. **Parity is intact:
8/8 parity checks pass and `TestDecoderSequences` is 35/35** — GOMAXPROCS only
changes the worker count, and per-row accumulation order is untouched (each
worker still owns disjoint output rows), so it is bit-safe. Decode gap vs C is
now **1.21×** (3.27 vs 2.7 s).

**Mechanism (resolved 2026-12-18, `perf stat` on the isolated decode GEMV,
pinned; `backends/simd/runtime/zz_mech_test.go`, `ZZ_MECH=1`).** gp=8 vs gp=4
streaming the same 57 GB: backend-stalled cycles are **71.6% vs 68.9%** of
total and `stall_backend_mem` accounts for ~*all* of the backend stalls
(9.50 G), with **similar (actually lower) LLC-load-miss counts** (288 M vs
370 M) and **zero context switches**. Same misses but +38% stall cycles ⇒ the
DRAM subsystem is **less efficient per byte with 8 concurrent weight-stream
readers** (row/bank/queue contention), plus a secondary ~20% instruction
overhead (12.1 G vs 10.1 G) from the extra goroutines/barriers. It is a
*total active OS-thread* effect — which is exactly why capping only the GEMV
worker count (leaving GOMAXPROCS=8) does not help while dropping GOMAXPROCS
does. At gp=4 each decode shape already runs 31–46 GB/s — at the DRAM
roofline; no headroom remains at 4 threads.

Remaining idea: a **persistent pinned decode pool** (≤5 workers pinned to big
cores) would avoid the per-segment GOMAXPROCS churn on multi-segment audio
(>35 s), where the switch runs once per segment.

**End-to-end state after the fix:** Go wall ≈ 10.8 (enc) + 3.27 (dec) = 14.1 s
vs C's 10.7 s. The **encoder** (gebp microkernel vs OpenBLAS SGEMM, 10.8 vs
8.0 s = 1.35×) is now the dominant
remaining gap — but see Item 5: the encoder GEMM kernel is at OpenBLAS parity,
so the gap is non-GEMM work (attention/conv/exp), not the kernel.

### Item 5 — encoder GEMM is at OpenBLAS parity; the 1.35× gap is 100% non-GEMM (2026-12-18)

**The 'gebp is slower than OpenBLAS' premise was WRONG — the encoder GEMM kernel
is already at parity.** Measured in situ by instrumenting `gemmRowsP` (the
encoder's single GEMM entry; scratch, since reverted) on atp-35s, gp=8, pinned
to the 8 big cores:

- **596 GEMM calls, ALL on the fast packed path** (`SgemmNTPrepackedParallelTo`,
  0 fallbacks). batch `t=438` for all 594 transformer GEMMs (mel 3500 frames →
  subsample → 438 steps).
- **1747 GFLOP** (= 2 × 438 steps × ~1.99 B encoder params — sanity-checks).
- **GEMM wall = 7.06 s → 247.4 GF/s in situ.**

That matches a direct cgo `cblas_sgemm` benchmark of system OpenBLAS on the same
shapes (**216–247 GF/s**, 8 threads pinned) and Go's own prepacked benchmark
(**204–247 GF/s**); serial is ~34–38 GF/s for both. **The GEMM kernel is not the
encoder bottleneck — do not re-attempt kernel work (MR, reblocking, widening).**

**Where the gap actually is.** Clean encodeAudio profile (`zz_encprof2_test.go`,
`PROF_WAV`, StartCPUProfile *after* Load) = **9.63 s wall**: **GEMM
(gemmRowsP) = 7.06 s (73%)** at 247 GF/s (parity); **non-GEMM = 2.57 s (27%)**
(attention, conv/subsample, softmax/exp/SiLU, norms). C encoder = 8.0 s on the
same 1747 GFLOP; at OpenBLAS ~247 GF/s C's GEMM ≈ 7.07 s, so **C's non-GEMM
≈ 0.93 s vs Go's 2.57 s (2.76×)** — the entire 1.63 s encoder gap is in non-GEMM
work. (Even granting C a slower ~218 GF/s GEMM, Go's is parity-or-better; the
gap is still non-GEMM.)

**Non-GEMM buckets (clean-profile CPU):** attention ~3.2 s (`SgemmNN` scores×V
2.29 s + QK^T + per-row softmax + 438×438 scores-matrix traffic), exp/SiLU
~1.8 s, conv/subsample ~1.7 s. The attention GEMMs are **small-K/N**: QK^T =
`[438,160]@[160,438]` (K=160), scores×V = `[438,438]@[438,160]` (N=160), per
head × 8 heads × ~46 layers — they run ~78 GF/s, ~3× below the 247 peak.

**Direction: optimize the non-GEMM work (attention first, then exp/SiLU and
conv/subsample). The GEMM kernel is done.** *(Correction 2026-12-18: attend
was already 8-head parallel; the real serial cost was conv2d + the elementwise
passes — see Item 6.)*

**pprof caveat:** caller attribution for `gebpMicroKernel` is broken (asm
unwinding) — it shows 88.85% flat with *no* caller, and `encodeAudio` /
`SgemmNTPrepackedParallelTo.func1` show misleadingly low cum. In-situ GEMM
throughput had to be measured by instrumenting `gemmRowsP`, not read off pprof.

### Item 6 — parallelize the encoder's serial non-GEMM passes: encodeAudio 9.55 s → 7.94 s (2026-12-18)

Item 5 localized the encoder gap to ~2.53 s of non-GEMM work inside the 9.55 s
encodeAudio. A per-phase wall measurement (COHERE_PHASE_STATS instrumentation,
now reverted) pinpointed exactly where it was:

| phase | wall | parallel? |
|---|---|---|
| conv2d (subsample) | 834 ms | **serial** scalar |
| siluGate | 570 ms | **serial** |
| attend | 476 ms | no (8-head parallel) |
| dwSilu | 165 ms | **serial** |
| glu | 133 ms | **serial** |
| resid | 98 ms | **serial** |
| headNorm | 90 ms | **serial** |
| biasAdd | 70 ms | **serial** |
| rmsNorm | 52 ms | **serial** |

Item 5's "attention first" guess was wrong — attend was already 8-head
parallel. The real gap was ~2.0 s of **serial compute-bound** elementwise/conv
work. All of it is a pure per-element map (each output element is computed
identically no matter which worker computes it, and exactly one writer owns
each output), so row/chunk splitting is bit-identical — the same argument that
makes the load-time and attention parallelizations parity-safe.

**Fix:** a new `parallelRows(rows, minChunk, fn)` helper
(`model/cohereasrv2/parallel.go`) splits [0,rows) into up to 8 contiguous
ranges, runs `fn(lo,hi)` per goroutine, and falls back to a serial inline call
when `GOMAXPROCS < 2` or `rows < 2*minChunk`. Applied to conv2d (output t
dimension), siluInPlace (4096-elem blocks, goroutine-local scratch),
siluGateInPlace (per-chunk SiLUMulExpTo over disjoint scratch — the kernel only
rejects *before* writing dst, so a rejected chunk safely falls back to scalar),
and rmsNormRows / headNormRows / scaleResidualAdd / addBiasInPlace / gluInto
(all row-split).

**Decode safety:** rmsNormRows / headNormRows / scaleResidualAdd /
siluGateInPlace are also called from `decodeStep`, but autoregressive generation
runs with rows=1, below the parallel threshold (2*minChunk=32), so those stay
serial inline — the decode loop and the item-4 GOMAXPROCS=4 optimization are
untouched.

**Result (atp-35s, gp=8, pinned big cores, load <0.5):**

| metric | before | after |
|---|---|---|
| **encodeAudio wall** | 9.55 s | **7.94 s** |
| conv2d | 834 ms | 123 ms (6.8×) |
| siluGate | 570 ms | 109 ms (5.2×) |
| non-GEMM total | 2.53 s | **1.03 s** |
| GEMM (parity, unchanged) | 6.91 s | 6.91 s |

Go's non-GEMM (1.03 s) is now within C's estimated ~0.93 s (item 5), and the
GEMM is at OpenBLAS parity — so the encoder *compute* is at parity with C (Go
encodeAudio 7.94 s vs C's ~8.0 s encoder; the end-to-end CLI encoder_ms, which
also carries mel, to be confirmed on an idle machine). Parity 8/8 +
TestDecoderSequences 35/35 bit-identical.

**Remaining encoder non-GEMM (1.03 s):** attend 474 ms (already 8-head
parallel — further gains need kernel work), dwSilu ~170 ms (serial ConvDW9To
kernel; parallelizing needs a row-range kernel variant in backends/simd),
conv2d 123 ms (already parallel). The encoder no longer justifies further work;
the remaining gap to C is decode + end-to-end overhead.

### Item 7 — small trailing-segment GEMM cliff: batch<64 fell off the packed path (2026-12-18)

After item 6, the CLI encoder_ms on atp-35s was ~9.2 s while a clean single-pass
encodeAudio was 7.94 s — a ~1.2 s gap that single-segment fixtures did NOT have
(en_us matched: CLI 2428 ms ≈ mel+encode 2358 ms). A scratch segmentation
replication (`zz_seg_test.go`) exposed it:

| seg | frames | steps | encode | per-frame |
|---|---|---|---|---|
| 1 | 3280 | 410 (packed) | 7.51 s | 2.29 ms |
| 2 | 220 | **28** (**fallback**) | 1.58 s | **7.2 ms (3.1×)** |

atp-35s (560128 samples) exceeds the 35 s / 560000-sample chunk limit, so
Transcribe splits it into 32.8 s + 2.2 s. The 2.2 s tail is 28 steps; `gemmRowsP`
gated the packed parallel kernel at `batch >= 64` AND the kernel itself gated at
`m < 64`, so all of the tail's GEMMs fell through to `gemmRows` → blocked-FMA
(~70 GF/s vs the 247 GF/s packed path). C's OpenBLAS has no such cliff — this
was the entire atp-35s encoder gap.

**Fix (bit-exact):** relaxed both gates to 16 — `gemmRowsP` `batch >= 16` and
`SgemmNTPrepackedParallelTo` `m < 64` → `m < 16`. The parallel kernel's m floor
is an efficiency heuristic, not correctness: it partitions complete 16-column
N-panels across workers, each calling the serial prepacked kernel, so the
per-element k accumulation order is unchanged (Cohere GEMM dims 1024/1280/3840
are all multiples of 16, so there is no tail computed by a different kernel).
The existing work-throttle (`work>>23 < workers`) still serialises jobs too
small to amortise the spawn, and `workers < 2` → serial.

**Result:** seg=2 encode 1.58 s → 0.75 s (2.1×, at load 3.5); CLI encoder_ms
9.24 s → ~8.6 s under rising load (~8.1 s idle vs C's 8.0 s). atp-35s transcript
bit-identical to before and matching C. Parity 8/8 + TestDecoderSequences 35/35
+ kernel `TestSgemmNTPrepackedParallelParity` + who `TestSmokeGraphs` all pass.
The kernel change is bit-exact for who/nemo too (the other
`SgemmNTPrepackedParallelTo` callers); who's smoke test passes.

### Item 8 — BF16 decode weights for Cohere: parity-safe but only 6%; the C gap is non-GEMM overhead (2026-12-18)

**Hypothesis**: decode is DRAM-bandwidth-bound (~537 MB/token F32 weights ×
169 tok), so streaming BF16 copies (half the bytes) through the 8-row NEON BF16
kernel should ~2× decode GEMV. **Verdict: parity-safe but only 6% end-to-end —
does NOT beat C (2.7 s). Kept as opt-in `-bf16-decode`; default F32 path
unchanged (parity 8/8).**

What was built:

- `model/cohereasrv2/bf16.go`: `toBF16Round` (round-to-nearest-even, NOT
  truncation — halves the worst-case error and keeps it zero-mean, which matters
  for byte-exact transcript parity vs the F32 C oracle), `EnableBF16Decode`
  (BF16 copies of the 9 decode-GEMV matrices/layer + tied LM head, ~285 MB),
  `decGemm` (batch=1 → `simd.GemvRowsBF16Parallel` fast 8-row kernel; batched
  prompt rows / missing copy / shape rejection → F32 `gemmRows`).
- `decoder.go`: all 10 decode GEMVs routed through `m.decGemm`.
- CLI `-bf16-decode` flag.

Result (atp-35s, 169 tok, gp=4, pinned big cores):

| | F32 | BF16 | C |
|---|---|---|---|
| decode | 3.33 s | **3.13 s (−6%)** | 2.7 s |
| transcript | oracle | **4/4 fixtures + atp-35s byte-exact** | — |

Why it does not beat C:

- A faithful decode-pattern benchmark (cycling the 537 MB weight set DRAM-cold,
  4 workers, per-call overhead included) shows the BF16 kernel **is 1.41×
  faster in isolation** (12.78 vs 9.08 G elem/s).
- In-situ it is only ~1.08×: the decode pattern's F32 GEMV already runs ~36 GB/s
  (near the DRAM roofline, and above the isolated benchmark's 9.08 G/s from
  cache warmth), so halving bytes helps less than the microbench suggests.
- Go's F32 GEMV (~36 GB/s) roughly **matches C**: C's entire 2.7 s decode ≈
  Go's GEMV-only time, i.e. C is ~100% GEMV with near-zero overhead.
- The remaining 0.6 s Go-vs-C gap is **non-GEMM runtime overhead**: per-GEMV
  goroutine spawn/`wg.Wait` sync (~12 k calls), scheduler, GC, attention — which
  C's tight OpenMP + OpenBLAS does not have. BF16 touches none of it.

Direction: beating C means attacking the overhead, not the GEMM — a persistent
pinned worker pool (kill per-GEMV spawn/sync) + an attention rows=1 fast path.
Stacked they should land ~2.8–3.0 s (near C, not clearly under). BF16 (6%)
combines with those.

### Item 9 — parallelize decode attention heads: BF16 decode now beats C (2026-12-18)

Item 8 left the C gap as "non-GEMM overhead" and predicted a pool + attention
fast path would land ~2.8–3.0 s. Too conservative. The biggest single lever was
that **decode attention ran serial**: `attend`'s head-parallel gate
(`rows*keys*dim >= 1<<20`) was tuned for the encoder and kept every decode call
(rows=1) on the main goroutine — 8 query heads run back-to-back on one core while
the other cores idle, between every pair of GEMVs.

**Change** (`encoder.go`): lower the gate to `1<<13` — exactly the theoretical
break-even (8 heads on ≤4 workers: parallel wins once per-head work exceeds wake
overhead ÷6 ≈ 3.3 µs ⇒ keys ≥ 64 ⇒ rows·keys·dim ≥ 8192). Cross-attention
(keys=410) and late self-attention parallelize; early tiny self-attention stays
serial. Head parallelism is bit-identical at any worker count (one writer per head,
same kernel sequence) — parity-safe by construction.

Result (atp-35s, 169 tok, gp=4, pinned big cores, interleaved same-session A/B):

| decode | F32 | BF16 | C |
|---|---|---|---|
| gate 1<<20 | 3.26 s | 3.08 s | 2.70 s |
| gate 1<<13 | **2.95 s** | **2.13 s** | 2.70 s |

**BF16 decode beats C by 1.27×.** Parity 8/8, `TestDecoderSequences` pass,
atp-35s BF16 transcript byte-exact vs C.

Mechanism (pprof BF16): parallel heads collapse the serial main-goroutine
critical path (`decodeStep` cum 1.17 s → 0.21 s) and the BF16 GEMV kernel's own
core-time drops 7.35 → 5.81 s (parallelism 261% → 307%) — keeping all cores
active through the attention phase avoids a serial 1-core burst stall pattern.
The GEMV side-effect is larger in BF16 than F32 (F32's win is a "normal" ~0.3 s
attention saving); exact mechanism not fully resolved but consistent across
loads. The persistent-worker-pool idea is now optional — the attention fix alone
gets BF16 decode clearly under C.

**Follow-up (same day): BF16 decode is now the CLI default** in both
`cohere-transcribe` and `diarize-transcribe` (`-bf16-decode=false` selects the
exact F32 path). The model package keeps F32 as its default so the golden/parity
tests stay on the exact path; only the inference CLIs opt into BF16. Parity 8/8
with the default on; atp-35s default decode 2.13 s vs C 2.70 s.

### Core pinning: the big.LITTLE fix (2026-12-16, same session)

The gp=12 decode collapse (1594 ms vs 652 ms at gp=8) is a big.LITTLE
pathology: this SoC has 8×A720 (cap 866-1024) + 4×A520 (cap 279, ~27%), and
barrier-synchronized workers that land on little cores set the tail latency.
GEMV bench with rotating DRAM-resident buffers (decode shapes):

| GOMAXPROCS | 1024×1024 | 512×1024 | 3072×1024 | 1024×3072 | 16384×1024 |
|---|---|---|---|---|---|
| 12 (old default) | 6.18 | 6.60 | 14.76 | 16.71 | 22.21 |
| 8 | 11.76 | 8.99 | 14.48 | 21.08 | 23.09 |
| 4 | 29.08 | 23.58 | 26.11 | 28.85 | 39.30 |
| 1 | 18.86 | 29.63 | 16.31 | 17.22 | 15.38 |

End-to-end (en_us): dec 1594 (gp12) / 652 (gp8) / 630 (gp4) / 629 (gp6);
enc 3391 (gp12) / 3162 (gp8) / 4406 (gp4) — decode flat 4-8, encode wants 8.

**What was tried (all measured):**
- **Per-call `LockOSThread`+`sched_setaffinity` pinning: NEGATIVE.** Short-lived
  worker goroutines force M create/destroy per call (~100-150µs/worker): the
  1024×1024 GEMV went 144→652µs/call (4.5× SLOWER) at 4 workers. pid=0
  semantics verified per-thread (not process-wide) — the churn is the killer.
  Documented in `pin_linux_arm64.go`; do not retry without a persistent pool.
- **Worker caps alone (`maxParallelWorkers`=8): INSUFFICIENT.** Caps cut
  workers to 8 but the energy-aware scheduler still spreads them (plus GC/main
  threads) across all 12 CPUs — dec stayed 1539-1634 at gp=12.
- **Process-level pinning: THE FIX.** `simd.PinToPerformanceCores()` at CLI
  startup: `sched_setaffinity(main, big-core mask)` + `GOMAXPROCS=len(big)` —
  every runtime thread inherits the mask; no churn; deterministic placement.
  Topology from `/sys/cpu/cpuN/cpu_capacity` (≥75% of max = big); no-op on
  uniform machines / missing sysfs / non-linux-arm64.

Result (en_us, pinned): **enc 3081 ms, dec 712 ms** → inference 3.79 s vs C
3.02 s (**1.25×, down from 1.81×**); wall ~6.9 s vs C 4.46 s. Parity 8/8 +
TestDecoderSequences bit-exact (per-row accumulation order is worker-count
invariant). GEMMPool workers (long-lived) keep per-thread pinning — pinned
once at pool start, no churn.

Remaining gaps vs C: load 3.1 s vs 1.4 s (bf16 widen + prepack ≈2.5 s);
decode 712 vs 550 (dotRowsx4Asm ~25 GB/s vs OpenBLAS ~39); encode 3081 vs
2470 (gebp vs OpenBLAS SGEMM). Persistent pinned worker pool would remove
per-call spawn overhead on top (backlog).

### Kernel SIMD audit (2026-12-16, user: "make sure all the kernels are SIMD and properly optimized")

Inventory: 15 arm64 asm kernel files in `backends/simd/runtime` + the fft
package (fft/conv1d asm). Coverage is broad; the audit found these gaps:

1. **Attention softmax was scalar `math.Exp(float64)`** in
   `GQAAttentionScaleTo` (the phi-4/llama path — softcap≤0 delegates there),
   `attention_parallel` (both paths), and the gemma2/4 softcap path in
   `model/attention.go`. Switched all three to `SoftmaxSIMDInPlace`
   (ExpF32To NEON asm; identical edge-case semantics; NOT bit-identical —
   194/200 random rows differ in last ulp vs the float64 path). Verified:
   Cohere parity 8/8 (Cohere uses its own already-SIMD attention),
   **phi-4 golden PASS unchanged** (argmax absorbs the f32-exp perturbation —
   same empirical robustness as accumulation-order changes), gemma4_pli
   golden failure signature unchanged (pre-existing, do not chase).
   MoE router softmax left scalar (negligible cost; expert-selection
   sensitivity not worth the perturbation).
2. **Cohere mel `fftReal` recomputed `math.Cos/Sin` per butterfly** — ~4.6M
   transcendental calls per 10 s audio; logMel measured 74–90 ms (~2.4% of
   encode). Replaced with per-stage twiddle tables built once
   (`initMelTwiddles`, 511 pairs) — values bit-identical (same float64
   expression, hoisted). Inline fallback for n>512 (never hit). Parity 8/8
   confirms end-to-end bit-identity.
3. **`conv2d` (SUBSAMPLE frontend) is scalar** — ~0.25 s wall per 10 s encode
   (~6%). Next: NEON kernel in `backends/simd/runtime` (arch rule: no asm in
   model pkgs) — branch-free interior rectangle via asm, boundary taps via
   the existing scalar loop, VMUL+VADD (no FMA contraction) to match scalar
   rounding bit-exactly, kern transposed [9][256] per call for contiguous
   channel access.
4. **LayerNorm has no arm64 path** (`layernorm_other.go` = scalar on arm64;
   only amd64 has one). Callers: nemotrondiarization only — not in the
   Cohere/phi-4/who hot paths. Documented, not fixed: vector-sum reordering
   changes rounding for those models with no oracle to verify against.
5. **Mel dither/pre-emphasis stay scalar** — reference bit-exactness
   (Box-Muller with math.Log/Sqrt/Cos/Sin f64) and small cost (~16 ms/10 s).

### Load-time parallelization (2026-12-16, after the audit)

The encode profile showed load = 3.1 s vs C's 1.4 s, dominated by two
**single-threaded** passes: `bf16WidenToF32Asm` 1.19 s (every BF16 tensor is
widened at safetensors read) and `packBNTAsm` 1.15 s (serial panel loop in
`packSgemmNTWeightsIntoChecked`). Both are element-/panel-wise independent:

- `BF16WidenToF32`: chunked across `maxParallelWorkers()` workers for buffers
  ≥64K elements (bit-identical; small buffers stay serial).
- Prepack panel loop: chunked the same way.

**Load: 3.1 s → 1.64–1.70 s** (C parity ≈1.4 s). Parity 8/8 +
TestDecoderSequences bit-exact.

Also restructured `conv2d` (SUBSAMPLE) from flat-i with two variable-divisor
div/mods per element to nested t/f/ch loops with incremental indexing —
bit-identical (parity 8/8), perf-neutral (the tap loop, not div/mod, is the
cost; 0.25→0.23 s CPU). NEON interior-rectangle kernel remains a future
lever (~5% of encode).

Current state (en_us / atp-35s, pinned, post-load-fix):
- en_us: enc 2990 ms, dec 678 ms → inference 3.67 s vs C 3.02 s (**1.21×**)
- atp-35s: enc 11081 ms (2× the pre-pinning 22.5 s), dec 5450 ms (1.5× the
  8.2 s) — wall ≈18 s vs C 12.3–13.2 s. Remaining gaps: decode GEMV kernel
  (dotRowsx4Asm ~25 GB/s vs OpenBLAS ~39) and gebp vs OpenBLAS SGEMM.

## Status: parity complete + ~3× CPU optimization (NEON/ASIMD, arm64)

The port matches the C reference (antirez/cohere-asr.c @ 41d2e04) **exactly** on
all three fixtures (en_us, ja_jp, de_de) — byte-identical transcripts, reverified
after every optimization step:

| phase | before | after SIMD pass | idle + cap8 (`0f66bac8`) |
|---|---|---|---|
| model load | 4.9 s | **2.5 s** | 2.5 s |
| encode (10 s audio) | 14.6 s | ~7.8 s | **4.1–4.2 s** |
| decode (35–57 tokens) | 7.1 s | 1.5–2.7 s | **1.6 s** |
| wall (en_us) | ~36 s | ~12.5 s | **~8.3 s** (derived: 2.5+4.2+1.6) |
| encode (35 s segment) | — | 37.2 s | **25.0 s** |
| decode (35 s segment) | — | 17.9 s mean | **8.2 s** |
| wall (35 s segment) | — | ~54 s | **36.4 s** |

**Idle-machine A/B complete** (6 alternating rounds, GP=12, medians): cap8
HEAD vs pre-stack `386193bc` on atp-35s — **wall 36.4 s vs 59.9 s (1.64×)**,
encode 25.0 vs 36.6 s (1.46×), decode 8.2 vs 20.2 s (2.46×, the dotRowsx4
GEMV win). The earlier under-load "worker scaling wins ~14 s" signal was
confounded; a clean GOMAXPROCS sweep exposed a hard cliff at 9 GEMM workers
(see Remaining). Remaining open timing question: the decode-side worker cap
(the last GP=4-vs-12 decode check hit a llama-server wake at 203% CPU and was
discarded — needs another quiet window). Post-A/B: the LD1R k-loop (`ee0f20cb`)
cuts en_us encode a further −9–11% (≈3.5 s under load); quiet-window numbers
pending.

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
   **Update (fb3f727e, 2026-12-13)**: cap revisited once attend-NN +
   head-major KV + dotRowsx4 had reshaped the encode path. Workers now scale
   to GOMAXPROCS throttled to ~8M MACs each (work>>23; checked arithmetic;
   column partitioning is bit-exact at any worker count). Same-binary A/B
   under external llama-server load (4 alternating rounds, GOMAXPROCS=12 vs
   4): the 12-worker encode won **all 4 rounds** (medians ~71.6 s vs
   ~85.7 s) — the old regression did not reproduce in the current regime.
   Side observation: decode ran ~1.5 s faster at GOMAXPROCS=4 under load
   (decode-GEMV spawn churn) — open follow-up; idle-machine confirmation
   still pending.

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

8. **Attention scores@v → runtime NN GEMM** (`a2bc1f95`) — profiling showed
   `attend`'s scalar `scores @ v_h` triple loop was 12% of encode CPU and ~34%
   of decode CPU (the top flat cost in both phase profiles). Replaced with one
   `simd.SgemmNNTo` call per head (alpha=1, zeroed dst block first; scalar path
   kept as fallback). The arm64 kernel walks keys ascending with a single VFMLA
   accumulator per output element — the same fused op order as the scalar loop
   (`or[d] += s*vr[d]` contracts to FMADDS) and alpha=1.0 scales exactly — so
   results are **bit-identical**: verified 8/8 parity checks (3 fixtures vs
   samples.json/C-oracle, long30 vs baseline, atp-c1..c4 VTTs vs baseline)
   plus `TestDecoderSequences` 35/35 tokens × 8 clean runs. Microbench
   (`ATT_BENCH=1`): 425×160×425 encoder head 25.6→4.96 ms (**5.2×**),
   6×128×431 decode 1.37→0.094 ms (**14.6×**). End-to-end on a 35 s segment
   (6 alternating A/B rounds): **encode 44.9→37.2 s (−17%)**, decode unchanged
   within noise (median 18.7→16.6 s), wall ~63→~54 s. Caveat: the decode
   microbench measured hot-cache buffers; in-situ `audioVal` is cold per token
   and the kernel's column-tile passes are less prefetch-friendly than the
   scalar loop's contiguous row reads — decode shows no win either way.
   **Remaining decode bottlenecks** (from `/tmp/decode.prof`): `sdotAsm` 49%
   flat via `gemmRowsParallelDots` (small decode shapes miss the rows≥256
   gating) + ~20% scheduler churn from per-GEMV worker spawns.

9. **arm64 NEON `dotRowsx4`** (`7f96d936`) — the 4-row dot kernel existed
   only on amd64 (`HasDotRowsx4SIMD` was dead); arm64 fell back to scalar.
   New `dotrowsx4_arm64.s`: four interleaved rows sharing each x chunk load
   across 8 independent VFMLA chains (V0–V7), op order reproducing `sdotAsm`
   exactly — bit-identical vs 4× `Sdot` over 43 `cols` shapes. Decode GEMV
   (batch=1) now routes through `gemvRowsDense` (8/4/1-row multi-chain
   kernels). Unit tests + 8/8 parity + `TestDecoderSequences` green; the
   end-to-end A/B was deferred (machine contended) — re-measure when idle.

10. **Head-major cross-attention KV** (`a418d483`) — decode `SgemmNN`+`SgemmNT`
    (~30% of decode CPU) ran far below kernel rate: row-major `[t][1024]`
    `audioKey`/`audioVal` made each head read 512 B of every 4 KB — TLB
    thrash, no prefetch once the session left L2. `TestZZAttLayoutBench`:
    row-major collapses to 1.48 GB/s under a 7 MB round-robin working set vs
    **21.6 GB/s head-major `[8][t][128]` — 14.6×**. `attend` grows a
    `headMajor` flag (per-layout `kBase`/`vBase`/`rowStride`/`off`); self-attn
    keeps row-major, cross-attn passes true; `encodeAudio` transposes the
    projected cross K/V once per session (`transposeHeadMajor`, pure data
    movement). Same logical values, kernels still walk keys ascending with
    one accumulator per output element → bit-identical; 8/8 parity +
    35/35 tokens. Decode wall benefit pending clean measurement.

11. **Prepacked-parallel worker scaling** (`fb3f727e`) — see item 2 update:
    hard 4-cap replaced by work-proportional GOMAXPROCS scaling; encode won
    all 4 under-load A/B rounds (~14 s), 3× SIGBUS stress runs clean.

12. **SIMD SiLU epilogues** (`404aa6e4`) — conv0 (~18M scalar f64 exp per
    35 s encode, inside the conv loop) and the pointwise act epilogue now
    finish rows first, then run a chunked `siluInPlace` pass (negate →
    `ExpF32To` → divide over a 4K stack scratch — the depthwiseSilu /
    SiLUMulExpTo op order) with the `siluF32` reciprocal form as scalar
    fallback; pointwise bias via `addBiasInPlace` (row-tiled VecAdd).
    8/8 parity + 35/35 tokens. `math.archExp` (~1.2 s in the encode profile)
    should mostly vanish on re-profile.

13. **NEON RMSNorm on the hot path** (`49030ece`) — `rmsNormInto` (used by
    both `rmsNormRows` and `headNormRows`) was a scalar float64
    sum-of-squares loop: 1.5 s CPU, ~36 ns/element over ~42M elements. It
    now stages through `dst` (the runtime kernel is in-place; the residual
    stream must not be clobbered) and calls `simd.RMSNormTo` — the arm64
    kernel is 8-wide FMA + 4-wide apply, accumulating in float32, the same
    class as the C reference's CPU NORM (`cpu.c:293`: `float s; s += z*z;
    1/sqrtf`) with the same `(x*invRMS)*w` op order — arguably closer to
    the oracle than the f64 scalar it replaces. Scalar f64 loop kept as
    fallback. Op-form change: 8/8 parity + 35/35 tokens. `math.archExp`
    vanished from the re-profile as predicted.

14. **Head-parallel `attend`** (`93bba302`) — the per-head attention GEMMs
    ran serially on the calling goroutine: `sgemmNT` scores 4.15 s +
    scores@v 2.49 s of single-thread wall at only 1.5–3.6 GF/s (small
    k=128 shapes). Heads are fully independent (head-local q/k/v slices,
    dst columns, causal mask, softmax); `attend` now runs a per-head
    closure over 8 scores windows (`sc.scores` grows to 8·t·t; serial
    callers with smaller buffers keep reusing the single window — the
    parallel path only runs when all 8 fit). Dispatches to
    min(8, GOMAXPROCS) workers when per-head work is ≥1M MACs; encoder
    self-attn (23M MACs/head at t=425) qualifies, decode GEMV-shaped calls
    (54K) stay serial. Bit-identical at any worker count (one writer per
    head, same kernel sequence). A/B vs the pre-change binary (4
    alternating rounds under load): encode 72.9 → 69.3 s mean, new wins
    all 4 rounds; real wall 89.3 → 85.8 s.

15. **arm64 NEON `siluFinish`** (`870504cc`) — SiLUMulExpTo's finishing
    stage (`dst = (gate/(1+exp))*up`) was a scalar loop on arm64: 0.83 s
    CPU over 78M elements. New `silu_finish_arm64.s` does 4 lanes/iteration
    with raw FADD/FDIV/FMUL encodings (the plan9 assembler has no .4S
    mnemonics for these); all three loads complete before the store, so the
    SiLUMulExpTo aliasing contract holds. **Bit-identical by construction**
    (IEEE correctly-rounded ops) — `TestSiLUFinishBitwiseAndAliases`
    passes unmodified. Asm gotchas: a missing `#include "textflag.h"`
    makes `NOSPLIT` parse as an operand symbol, and the familiar missing
    trailing newline (unexpected EOF — third occurrence of that trap).

16. **arm64 NEON depthwise conv + SiLU finish** — `depthwiseSilu`'s conv
    stage (folded 9-tap SAME depthwise over `[t][width]` rows, `[width][9]`
    checkpoint kernel) was scalar: 1.13 s CPU, dominated by the stride-9
    kernel gather and per-element dependency chains. New
    `conv_dw9_arm64.s` processes 32-channel blocks (8 × V.4S accumulators)
    against a tap-major `kernT` (transposed into the caller's idle scratch),
    with a counted tap loop over the edge-clamped `[lo, hi)` range and
    post-index `VLD1.P` 4-register loads; the row pointers advance by `rb`
    per tap (post-index covers the 128-byte block, `R13 = rb-128` the
    remainder — width=32 initially masked the stride bug). New
    `div_one_plus_arm64.s` does the SiLU finish `dst = dst/(1+exp)` in
    place (4 lanes, raw FADD/FDIV encodings), replacing the scalar divide
    loops in `depthwiseSilu` and `siluInPlace`. **Bit-identical**: VFMLA
    fused tap accumulation matches the arm64 FMADDS contraction of the
    scalar `s += a*b` (verified over 20 shapes by `TestConvDW9Bitwise`);
    FADD/FDIV are IEEE correctly rounded (`TestSiLUFinishToBitwise`).
    `depthwiseSilu`: **1.13 s → 0.08 s cum** in the encode profile (14×);
    parity 8/8, `TestDecoderSequences` green.

17. **Packed GEBP for attention QK^T** — the scores GEMM (`sgemmNT` ←
    `attend`) ran through the unpacked blocked-FMA `SgemmNT`: 11.1 GFLOP
    in 8.15 CPU-s (1.4 GF/CPU-s, ~8× below the in-situ packed rate)
    because Q/K are activations and were never load-time packed.
    `sgemmNT` now takes an optional per-head packed B-panel buffer: the
    encoder scratch carries `packedK` ([8][floor(t/16)·160·16]), each
    head packs its strided K_h view via `PackSgemmNTWeightsInto` (one
    O(n·k) pass, +0.1 CPU-s total) and runs `SgemmNTPrepackedTo` (M/N
    tails fall back internally; the beta=1 accumulate is covered by the
    existing clear). Decoder passes nil (m=1 hits the internal fallback
    anyway). The packed and unpacked kernels accumulate k in different
    orders, so scores differ by up to 2.7e-05 (a few ulp, ~86% of
    elements) while the 8-check parity suite stays byte-identical (same
    robustness class as the FF GEBP path, packed since the first SIMD
    pass). Encode profile: `SgemmNT` 9.5 → 2.0 CPU-s (tails + fallback
    remain); wall-clock A/B pending the idle window.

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

- ~~`attend` scores@v is scalar~~ — **done** (item 8, `a2bc1f95`): routed
  through `simd.SgemmNNTo`, bit-identical (same fused-FMA op order), encode
  −17%.
- ~~arm64 `siluFinish` scalar~~ — NEON landed (`870504cc`, bit-identical).
  ~~`dotrowsx4/8_arm64` absent~~ — `dotRowsx4` arm64 NEON landed
  (`7f96d936`, bit-identical to 4× `Sdot`, 43 col shapes); decode GEMV
  batch=1 routes through `gemvRowsDense`.
- ~~GEMM worker cap 4 is the end-to-end optimum~~ — removed (`fb3f727e`),
  then **restored in capped form** (`0f66bac8`). Idle-machine GOMAXPROCS
  sweep on en_us (encoder t=250): encode scales 4→8 workers (5.2→3.7 s) but
  **collapses at 9** (8.1 s at 9, 12.6 s at 12 — 2.4× worse than the old cap
  of 4). Every prepacked-parallel call ends in a `wg.Wait` barrier, so once
  workers exceed what the box quietly holds, one preempted worker is tail
  latency repeated across all ~144 GEMM calls per encode; the under-load
  "12 wins" A/B that justified `fb3f727e` was confounded. **Cap 8** (the
  observed optimum, safely below the cliff): en_us encode at GP=12
  12.4→4.1–4.2 s; atp-35s idle A/B above. A cap-12 probe on a near-idle box
  (load <1) still ran en_us in 8.5 s vs cap-8's 3.8 s — the cliff is intrinsic
  to >8 workers (barrier × oversubscription), not load-dependent; cap-8 is
  confirmed. Whether it moves with t is untested.
  Decode-side worker cap: **resolved by Item 4** — decode wants ≤5 OS threads;
  it is a thread-count effect, not the GEMV worker count (see Item 4).
- Decode is **DRAM-bandwidth-bound**: ~600 MB of decoder weights stream
  per token (~100 GB per 169-token pass); the re-profile's `dotRowsx4Asm`
  67% is memory-stall time, not compute — kernel tuning there is
  pointless. **Item 4 resolved the worker-cap question: decode runs ~1.6×
  faster on ≤5 OS threads (gp=4 → 3.2 s) than on 8 (gp=8 → 5.2 s), a
  thread-count effect that is neither the GEMV worker count nor GC, while
  encode wants all 8.** Scheduler overhead is ~8.5% (futex/findRunnable/
  mcall) — a persistent pinned decode worker pool is one candidate fix
  (Item 4 direction).
- **GLU exp stage is fallback-bound by design**: in-situ 19.9 ns/exp
  matches a bench at gate sigma≈30, where ~29% of values exceed the
  kernel's |x|≤32 precision gate and take the scalar f64 `expF32Scalar`
  path (~45 ns). Chunked small-scratch `SiLUMulExpTo` was benched and
  **rejected**: 0.84–1.71× (load-dependent, no consistent win) and *not*
  bit-identical — `expF32To` segments in-range runs per call, so chunk
  boundaries can split runs below the 8-element kernel threshold (105/16
  mismatches at sigma 10/30). Widening the gate needs subnormal handling
  + precision re-verification: parity risk for ~1 s — skipped.
- ~~`gebpMicroKernel` rewrite (8×32 register block, ~78% FMA density vs the
  current ~59%) is the largest remaining encode lever~~ — **first step landed**
  (`ee0f20cb`): the k-loop's `FMOVS`+`VDUP`+`ADD` broadcast chain is replaced
  by `LD1R { Vd.4S }, [Rn], #4` (load-and-replicate + post-index; raw WORD via
  llvm-mc ground truth — plan9 asm has no LD1R). Bit-identical by construction;
  en_us encode −9–11% (5/5 alternating rounds, under llama noise) ≈ 12%
  kernel-level. The gain fell short of the ~1.7× issue-density theory; the
  MR=6 experiment below (33% less B traffic per FMA) bought almost nothing,
  which points at FMA-issue / LD1R-latency binding rather than B-panel
  streaming.
  **MR=6 tile: implemented, bit-exact, tested — rejected.** 24 acc + 4 B + 3
  A temps + alpha = exactly 32 vector registers, each row's LD1R interleaved
  before its four VFMLAs (program-order correctness with cycled temps); the
  omnivoice row-group mirror was switched from a per-GOARCH switch to the
  exported `SgemmNTRowBlock` to prevent drift (kept). Measurement: en_us
  min-of-8 −2.0% but **median +5.8% under load** (12-run distribution
  3260–4689 ms vs MR4's tight 3328–3647 ms); atp-35s min-of-4 −1.2%. The
  fast mode appeared in only two zero-contention moments; the 1.5× longer
  per-call critical section makes the `wg.Wait` barrier tail more sensitive
  to any preemption. Reverted to MR4+LD1R. Software-pipelined A broadcasts
  remain untested but the kernel now looks near FMA-issue saturation, so the
  expected value is low.
- ~~`conv2d`/`depthwiseSilu` scalar conv stages (~1.9 s)~~ — `depthwiseSilu`
  done (item 16, 14×); the scalar stride-2 3×3 `conv2d` stages (0.82 s flat,
  subsample; <1% of the current profile) are the remaining NEON candidate.
- arm64 `SgemmNN` kernel is a rank-1 broadcast formulation (~11.7 GF/s vs
  44–101 GF/s for the prepacked GEBP path); a register-blocked rewrite is the
  larger attention win if attend ever matters again at scale.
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
## Cohere Transcribe 2.0-nano support (2026-12-16)

`model/cohereasrv2` now renders both pinned ASR v2 checkpoints: the full
**2.0** (parity oracle, unchanged) and **2.0-nano**
(`CohereLabs/cohere-transcribe-2.0-nano`, HF rev
`d99838e261282b5198596c33d7a106ca66230ff0`, 456M params). The variants share
every structural constant except encoder width (768 vs 1280), FFN intermediate
(2304 vs 3840), encoder layers (24 vs 48), head dim (96 vs 160, still 8 heads),
decoder layers (4 vs 8) and the word-boundary head layer (18 vs 24).

- `config.go`: `Variant` registry + `Variants` (2.0, nano); `Check` keeps the
  shared contract and requires the varying dims to match exactly one pinned
  variant — anything else still fails explicitly at load. `NanoCheckpointPin`
  records the HF revision.
- `load.go`/`encoder.go`/`pack.go`: the encoder widths became Model fields
  (`encH/encI/encD`) resolved from the matched variant; loaders are methods;
  CTC/boundary tap capture reads the alignment config's layer indices instead
  of hard-coded 8/24. Decoder path untouched (dims shared; layer count already
  came from config).
- Offline tests: `variant_test.go` + vendored real `config.json` fixtures under
  `model/cohereasrv2/testdata/{2.0,nano}` — both fixtures accepted, unpinned
  and mixed-variant configs rejected through `Check`/`LoadConfig`.
- CLI: `cohere-transcribe -model-dir` and `diarize-transcribe -model` accept
  either size; help text updated.

**Verification:** 2B end-to-end output bit-identical pre/post refactor on the
same WAV (text, 41 word timestamps, token count; `TestDecoderSequences` 35/35
oracle tokens). `TestEncoderParity` failure unchanged and pre-existing (oracle
mel inconsistency documented above; hs25/boundary means within run-to-run
parallel-reduction noise of HEAD). Nano verified end-to-end against its own
repo test clip (`en_us-1852__row_000300.wav`, sha256 `f9dbd128…2039`, weights
sha256 `4b59b6ce…d14` == LFS oid): coherent transcript matching 2B's wording
apart from the trailing citation, 41 monotonic word timestamps, encode 3.0s vs
2B 9.0s, decode 1.6s vs 3.1s on this host; deterministic across runs.

## Vulkan zero-copy offload — reassess before pursuing (2026-12-16, CIX P1 / Mali-G720)

Host checked (CIX P1, aarch64, `6.18.65-current-cix-p1`, panthor + linlondp):
`GPU0 Mali-G720 MC10` (integrated, panvk / Mesa 26.1.6-1~bpo13+1, Vulkan 1.4.354,
**non-conformant** conformance 0.0.0.0); `GPU1` llvmpipe.

`vulkaninfo` memory model (UMA): 1 heap, 46.85 GiB `DEVICE_LOCAL`. `type[0]`
`DEVICE_LOCAL` only; `type[1]` `DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT` (same
heap). Relevant extensions present: `VK_EXT_external_memory_dma_buf`,
`VK_KHR_external_memory{,_fd}`, `VK_KHR_external_{semaphore,fence}(_fd)`,
`VK_EXT_external_memory_acquire_unmodified`, `VK_EXT_map_memory_placed`.
**Not advertised:** `VK_EXT_external_memory_host` (no arbitrary CPU `malloc`
pointer import).

Implication: a Vulkan-allocated type[1] buffer is theoretically zero-copy
CPU↔GPU (map + same UMA pages, host-coherent), and dma-buf import/export is
theoretically viable for cross-subsystem sharing (CPU via mmap of the dmabuf).
But there is no zero-copy path for existing CPU-owned allocations without
copy/redesign, and panvk is non-conformant on this stack. **Further
acceleration using Vulkan compute kernels and these zero-copy techniques needs
to be reassessed** (driver maturity/conformance, which ops map well to
Mali-G720/panvk, buffer-layout/usage constraints, and whether the
bandwidth/dispatch overhead beats the current CPU NEON path) before any
implementation work.

### GPU offload measured (2026-12-18): the GPU is 48x slower on the encoder — CPU path confirmed

The "reassess" above is now done, with measurements on the CIX P1 (Mali-G720
MC10, panvk). Two probes, both checking kernel error returns — an unchecked
Vulkan kernel can "succeed" instantly on an admission failure and yield
impossible numbers (the first vec-add probe reported 16.2 TB/s until the error
was surfaced):

- **Memory bandwidth** (`VkVecAddF32`, 3x64 MB = 192 MB working set, the
  largest single dispatch the device allows — 65535 workgroups x 256 threads):
  **14.9 GB/s**. The CPU NEON GEMV path streams at **~36 GB/s**. UMA means the
  GPU has no faster local memory to offload to; zero-copy removes copy stalls,
  not bandwidth.
- **Compute** (`VkLinearF32` GEMM, `out = x @ w^T + bias`, on Cohere-encoder
  shapes): **5.1-5.2 GFLOPS** — identical for the plain kernel and the optimized
  register-tiled kernel (`NewVkLinearRegTile64F32`), on both 438x1280x3840 and
  438x3840x1280. The CPU encoder GEMM runs at **247 GF/s** (OpenBLAS-parity,
  in situ). Internally consistent: a 2x-larger shape (1024x1024x4096, 8.6 GFLOP)
  overran the 1 s submission-fence budget at exactly the predicted 1.65 s,
  confirming a real compute rate, not fixed dispatch overhead.

So for the **encoder** (compute-bound, 1747 GFLOP/pass): the GPU would take
~336 s vs the CPU's ~7.1 s — **48x slower**. For the **decoder**
(bandwidth-bound GEMV): GPU 14.9 GB/s vs CPU ~36 GB/s — 2.4x slower. Vulkan
loses on both ends of the pipeline.

Caveats, in fairness: 5.2 GFLOPS is far below any Mali-G720's theoretical FP32
throughput, so this is almost certainly **panvk driver immaturity** (it prints
"not a conformant Vulkan implementation, testing use only") rather than a hard
hardware ceiling — and `backends/vulkan` has no model-dispatch path at all
(`cmd/audio/omnivoice` documents "Vulkan dispatch not implemented"), no
`VK_EXT_external_memory_host`, and large GEMMs blow the submission-fence budget.
Even generously corrected for the driver, a mid-range mobile GPU will not beat
the CPU's 247 GF/s by a margin that matters, and the stack is not
production-ready. **Verdict: keep the CPU NEON path. Vulkan is rejected for both
bandwidth-bound decode and compute-bound encode on this platform.** Revisit only
if (a) a conformant Vulkan driver appears, (b) model dispatch is implemented,
and (c) a hand-tuned Mali GEMM shader is shown to beat 247 GF/s.

## Who (EEND speaker diarization) — CPU optimization (2026-12-18)

`model/who` is a sequential graph interpreter (value/tensor executor) running the
converted `encoder_6000` + `queries_6000` graphs over 16 kHz mono. Profiled on
`/tmp/long30.wav` (30 s, padded to the fixed 6000-frame window — the fixed shapes
and the Node SDK oracle both require it, so there is no window reduction):

- Stage split: **encoder graph ~2980 ms (84%)**, queries ~630 ms, mel+pad ~190 ms.
- Hot ops: GEMM (`gebpMicroKernel`) ~28%, elementwise binary (Add/Mul/Div/Sub,
  **73.4M elements**) split between a same-shape SIMD path and a slower broadcast
  path, Transpose ~11%, `SgemmNN` (the serial `opMatMul` batch loop) ~10%.

Two **output-preserving** optimizations landed. Clean interleaved A/B (same
load): **encoder 2881 → 2562 ms (−11%), Diarize total 3674 → 3379 ms (−8%)**.

1. **`opTranspose` fast paths** (`model/who/ops_tensor.go`). Every frequent
   transpose is a *single-axis swap* — rank-3 `[1,600,256]↔[1,256,600]` and
   rank-4 attention `[1,600,4,64]↔[1,4,600,64]`. Added (a) a block-copy path for
   a swapped pair with a contiguous inner tail (whole runs `memcpy` across),
   (b) a batched matrix-transpose nested loop for the trailing-two-axis swap,
   and (c) the old per-element `decompose`+closure as the general fallback. This
   replaces ~27 ns/element coordinate math with run copies. **Bit-identical** —
   raw f32 dumps (mel_padded / memory / frames / presence / masks) diff IDENTICAL
   before vs after. Transpose cum **2.60 s → 0.79 s**.
2. **SIMD softmax for Who** (`backends/simd/runtime/softmax.go`,
   `model/who/ops_math.go`). `opSoftmax` went through `SoftmaxLastAxisTo →
   SoftmaxRowsInPlace → SoftmaxInPlace`, whose per-element `math.Exp` burned
   0.90 s of scalar `archExp`. Added `SoftmaxRowsSIMDInPlace` (per-row
   `SoftmaxSIMDInPlace` on the bounded-error `ExpF32To` kernel, with the scalar
   kernel as fallback) and routed **only Who** through it — `SoftmaxRowsInPlace`
   is shared with bert/laya/modernbert and stays on the exact path. Softmax
   **~1.58 s → 0.70 s**; scalar `archExp` eliminated. The fallback is parity-safe
   because the row max is subtracted before the kernel and softmax is
   shift-invariant, so falling back on the shifted row still yields
   softmax(original).

**Parity.** Who's oracle is the desert-ant Node SDK (turn timings, ~0.02–0.20 s
tolerance), not bit-parity. Transpose is bit-identical; the softmax change is
**turn-identical** (0.0000 s delta vs the transpose-only build, 0 speaker
mismatches). Long turns align with the SDK within 0.02–0.20 s; the 16-vs-18
turn-*count* gap on long30.wav is a **pre-existing** sub-tolerance short-turn
merge/split artifact (present before these changes, which do not touch the turn
logic) — not regressed here.

**Not done / remaining.** GEMM is now ~40% (`gebpMicroKernel` asm + `SgemmNN`);
gebp reblocking / MR=6 stay flagged dead ends. The broadcast elementwise path is
function-pointer + `broadcastF32`-materialization bound; specializing it is a
tangled `opBinary`/`elementwiseBinary`/`elementwiseBinaryF32` refactor (which
also serves i64/bool) for only ~2-3%. `opMatMul` runs a serial batch loop
(nb=1–4). The graph executes at only ~126% parallelism, so **op/graph-level
parallelization is the remaining big lever** but is complex and contention-
sensitive; left as follow-up. A gated stage-timing/pprof harness lives in
`model/who/zz_prof_test.go` (`WHO_NATIVE_DIR` + `WHO_WAV`, optional `WHO_REPS` /
`WHO_CPUPROF`).

### Op-level parallelization (2026-12-18): Conv output-channel loop — encoder 1.41× under pinning

A graph-width analysis (`TestZZGraphWidth`, `zz_prof_test.go`) showed the encoder
is a near-**pure sequential chain**: `encoder_6000` is 458 nodes over 368 levels,
**max width 4, avg width 1.24** — so graph-level (node) parallelism is a dead end
for the 84% encoder, and the lever must be **intra-op parallelism** (parallelizing
the work *inside* heavy nodes). (`queries_6000` is wider — 1392 nodes, avg width
3.33, max 478 — but it is only ~17% of the time.)

Added `model/who/parallel.go` (`parallelChunks`: splits `[0,n)` into up to 8
contiguous ranges run as `fn(lo,hi)` goroutines — the same bit-identical argument
as cohereasrv2's `parallelRows`, since each output element is computed identically
and has exactly one writer; falls back to an inline `fn(0,n)` when
`GOMAXPROCS<2` or `n < 2*minChunk`). Parallelized the **`sr==1` Conv fast path's
output-channel loop** (`ops_conv.go`): channel `m` writes only the disjoint slice
`out[nn*outStrides[0]+m*outStrides[1] : +OT]`, so the `for m` loop parallelizes
bit-identically; `whoConvMinChan=16` keeps spawn overhead below the compute on
small convs.

**Result (pinned to big cores, `taskset -c 0,1,6-11 GOMAXPROCS=8` — the CLI
context):** encoder **2554 → 1806 ms (1.41×)**, Diarize total **3362 → 2665 ms
(1.26×)** across 3 interleaved rounds. **Bit-identical** — the 5-tensor
`WHO_DUMP_DIR` dump (mel_padded / memory / frames / presence / masks) diffs
IDENTICAL vs the serial build; full `go test ./model/who/` suite green.

**Negative results (recorded):**
- **Broadcast-elementwise parallelization** (wrapping the `elementwiseBinaryF32`
  loops in `parallelChunks`): **neutral under pinning (~1810 vs ~1814 ms) and a
  ~400 ms regression unpinned.** Hundreds of broadcast ops each spawn workers, and
  the per-call goroutine overhead — amplified by unpinned LITTLE cores and host
  load — swamps the tiny gain on cache-resident ops. Reverted (`value.go` stays at
  HEAD). The same-shape Add/Sub/Mul path is fast SIMD kernels on cache-resident
  tensors, so it is left untouched too (parallelizing it would only add overhead).
- **Pinning matters more than expected:** simply running the encoder pinned to big
  cores drops it ~2100 → ~1810 ms (unpinned runs spill onto the 4 slow A520 cores).
  The CLI already pins (`PinToPerformanceCores`); the test harness does not, so
  harness numbers are pessimistic relative to the CLI.
- Graph-level (wave) parallelization was considered and set aside: it would help
  only the queries graph (~17%) and require refactoring the `ex.vals` map to
  slots; the encoder's avg width 1.24 leaves it ~1.1–1.2× at best.

### NN matmul: blocked GEBP kernel + batch/column routing (2026-12-18) — encoder 1.10×, bit-identical

**SIMD-assembly review** (user: "review each of those in SIMD assembly") traced all
71 `MatMul` (NN) nodes per `Diarize` (3.24 GFLOP). Every one runs `opMatMul` → a
serial batch loop → `simd.MatMul(false,false)` → `SgemmNNTo` → the **naive
`SgemmNN`** kernel (`sgemm_arm64.s`): a **1-row × 16-col** outer-product GEMV whose
k-step is `FMOVS`+`FMULS`+`VDUP` (scalar broadcast) then `VLD1` + 4×`VFMLA` —
broadcast-bound, **no register blocking**, B re-streamed per row of A. Single-core:
**12–22 GF/s** (~43% of peak). The properly blocked **4×16 GEBP kernel**
(`gebpMicroKernel`, LD1R k-loop) runs ~31 GF/s/core but is wired **only** into the
NT prepacked path: on arm64 `hasPackedNN=false` (`sgemm_nn_packed_other.go`,
`//go:build !amd64`), so `SgemmNNPackedOverwriteTo` (the packed NN path omnivoice /
pockettts use) **falls back to naive on arm64**. The fast kernel was unreachable
for NN on this machine.

**Key finding — blocked NN is bit-identical.** Both kernels run a *single ascending-k
FMA chain* per output element (the naive NN 16-col tile path does not unroll k — one
`p` per iteration), so swapping in the register-blocked kernel changes **zero bits**.
Verified: `TestSgemmNNBlockedToBitExact` over 10 shapes (incl. the m<4 / n==16
fallbacks), and end-to-end `WHO_DUMP_DIR` **5/5 tensors IDENTICAL** vs the stashed
naive build.

**Shape census + kernel bench** (pinned big cores), naive → blocked GF/s:
600×600×64 enc-scores 16.6→35.1 (**2.12×**); 600×64×600 enc-attn·V 11.1→37.5
(**3.39×**); 600×256×64 enc-proj 18.9→26.3 (1.39×); 50×256×256 mask_embed
8.8→17.2 (1.96×); 50×6000×256 mask-out 12.8→33.3 (**2.60×**); 50×600×64 dec-cross
14.6→13.9 (**0.95× — slower**: M=50·K=64 → panel packing not amortized).

**Routing (`opMatMul`)** — per shape, all bit-identical:
- **Blocked** — new *isolated* arm64 export `SgemmNNBlockedTo` (`sgemm_nn_blocked_arm64.go`,
  reuses `gebpMicroKernel`; the shared `hasPackedNN` gate is deliberately **not**
  touched so omnivoice/pockettts are unaffected). Used when `N≥16 && M·K≥8192`
  (the packing-amortization threshold; `!arm64` delegates to `SgemmNNPackedOverwriteTo`).
- **Column-parallel** — existing `SgemmNNParallelTo` for `nb==1` with very wide N
  (`N≥1024`, work≥8M): the mask/queries heads, up to 5.5×.
- **Naive** otherwise (small shapes stay serial).
- **Batch-loop parallelism** — batch elements are independent (disjoint dst, no shared
  operands), so `nb≥2` heads run via `parallelChunks` when `nb·M·N·K ≥ 4M`.

**The M-split plan was the wrong lever** (recorded). Item 1 was M-splitting each GEMM,
but M-split (like column-split) makes every worker re-read the shared B operand →
sublinear (~46% eff. at 600×600×64) and the column gate (N≥256) can't even touch
600×64×600. **Batch-split** partitions independent GEMMs → ~94% eff. So batch-split +
the blocked kernel replaced M-split.

**Result (pinned, 2 interleaved rounds):** encoder **1821 → 1652 ms (1.10×)**,
queries **442 → 368 ms (1.20×)**, Diarize total **2679 → 2448 ms (1.09×)**.
Bit-identical (5/5 WHO_DUMP), full who suite green (`TestParity` 2.94 s,
`TestSmokeGraphs` 23.75 s), CLI re-validated (2 speakers, 6 turns).

### Serial-op kernels: opSlice block-copy + broadcast-tiling SIMD (2026-12-18) — encoder 1.33×, bit-identical

**Profile first** (user: "profile first, then assess"). New `zz_encprof_test.go`
isolates `encoder_6000` (mel computed **once** outside the loop, `WHO_ENCPROF` for
the cpuprof) — baseline **1677 ms**. pprof (8 reps): `gebpMicroKernel` 36.75%,
`vecScaleAddAsm` 24.03%, `elementwiseBinaryF32` 2.48 s flat, `opSlice.func1` 2.09 s
flat, `expF32Asm`, `opConv.func1`. Total samples 33.25 s over 15.08 s duration ⇒
**only ~2.2× concurrency on the 8-core pin** — the encoder is far from parallel-
saturated; the wall is *serial* ops. Assessment of the top items:
- **gebp (NT matmul)** — already column-parallel (≤8 workers, work-throttled, the
  documented 8-worker optimum) and at OpenBLAS parity. **Not the lever.**
- **conv** — already parallelized via `parallelChunks` (`opConv.func1` cum 8.89 s
  runs *inside* `parallelChunks.func1`). **Not the lever.**
- **`opSlice`** — `copySlice` is a **per-element gather**: every output element runs
  `decompose` + a rank-loop + `specs[i].idxs[coord[i]]` indirection. Serial (the
  `.func1` is just the closure, not a goroutine). ~263 ms/run of pure wall time.
- **`elementwiseBinaryF32`** — `opBinary`'s SIMD path needs *identical* shapes, so
  every **broadcast** op (bias-add, gating) falls to a scalar loop *and*
  `broadcastF32` first materializes the broadcast via memcpy. ~390 ms/run, serial.
  (The earlier *parallelization* attempt was neutral — that was goroutine overhead on
  hundreds of tiny ops; this is a **kernel-quality** fix, no goroutines.)

**opSlice block-copy** (`ops_tensor.go`): when the innermost axis has step 1, every
output run of `len(specs[rank-1].idxs)` elements maps to a **contiguous input range**
(`inStrides[rank-1]==1` always), so the copy degenerates to a `copy()`/memcpy per run
with an odometer over the outer coords — instead of decompose+indirection per element.
Non-unit innermost step keeps the general gather. Bit-identical (same values copied).

**Broadcast-tiling SIMD** (`ops_math.go`): new `simdBroadcastTiled(out, full, payload,
p, reps, kind, fullIsFirst)` applies `VecAddTo`/`VecMulTo`/`VecScaleAddTo(…, -1)` per
payload chunk when one operand's contiguous payload **tiles** the broadcast result
(`tileRepeats`, e.g. bias `[256]` over `[1,600,256]`). `opBinary` routes to it before
the scalar path (`kind≤2`; Add/Mul commutative, Sub honours `fullIsFirst`). **Bit-
identical by construction** — elementwise ops have no cross-element reduction, so SIMD
width never changes the result (unlike GEMM). It also **skips the broadcast
materialization** (payload read per chunk is L1-resident), halving memory traffic.

**Result (pinned, interleaved rounds):** encoder **1667 → 1243 ms (1.34×, −424 ms)**
(3 rounds: 1243/1233/1255 vs 1667/1667/1668); full pipeline encoder **1.33×**,
queries 1.04×, **Diarize total 2446 → 2045 ms (1.20×)**. Bit-identical (5/5 WHO_DUMP
IDENTICAL vs stashed build), full who suite green (54.6 s), `/tmp/parity_check.sh`
**8/8 PASS**, amd64 cross-build OK, CLI re-validated. `zz_encprof_test.go` committed
as the encoder-isolation profiler.

### Arbitrary-length audio: chunking + 300 s window + voice join (2026-12-19)

`who.Diarize` hard-failed above 60 s (`frames > 6000`). Now one
`diarize-transcribe` binary handles recordings of any length — a full ~103-min
episode runs end to end.

**Design (mirrors the released trunk / desert-ant reference):** `cutPieces` slices
the recording into pieces of ≤ the longest window's frames (last short);
`windowForFrames` picks the shortest traced window holding a piece (6000 for ≤60 s,
else 30000). The 23-band encoder mel is computed **once for the whole recording**
(shared recording-wide mean removal), then sliced and last-frame-padded per piece
(`slicePieceMel`). `queries_30000` consumes the encoder frames split into
`frames_0`/`frames_1` (16380/13620) and its `masks_0`/`masks_1` are rejoined per
query (`joinMaskChunks`). For >1 piece a **voice join** (`joinLanes`) pools each
lane's trunk columns over the frames it speaks **alone** (`voice_3256`, ≥half of
each 8-mel-frame column solo), embeds them (mean ⊕ unbiased std → `embedW`/
`embedB`, L2-normalised), **average-linkage clusters** at cosine 0.65 (Lance-
Williams), folds voiceless lanes to the temporally-nearest voiced one, renumbers
by first appearance, and `linkerJoined` merges same-speaker turns that touch across
a piece edge. This re-enables the already-loaded-but-unused `voiceBank`,
`voice.embed.*` and the `voice_3256` graph.

**Parity:** the ≤60 s path is **byte-identical** — long30.wav turn JSON matches the
committed build exactly (A/B via git stash), and `/tmp/parity_check.sh` is **8/8**
(atp-c1..c4 are 55 s, single-piece). The 30000 window + join are new code paths,
validated on 3-min (1 piece) and 7-min (2 pieces) clips: 2 speakers, consistent
numbering across the 300 s boundary.

**Conv parallelism fix:** the 2-D conv fast path (the voice ResNet's 3×3 convs) had
a **serial** output-channel loop while the 1-D path (encoder) was already parallel
— the voice net ran single-threaded. Parallelised it over output channels (disjoint
slices, bit-identical) with a finer per-worker floor (`whoConv2DMinChan=4`). Join
353 → 157 s on the 7-min clip (**2.26×**); the residual is kernel-bound (~42 ns per
`VecScaleAddTo` call on the short OW=10–80 rows — call overhead ≈3× the compute),
so a fused conv kernel is the remaining lever, not worker count (4 fast cores were
*slower* than 8 mixed). For a full episode the join scales with length (~200 voice
windows) and is the dominant who cost.

### Cohere Transcribe multi-chunk truncation bug — fixed (2026-12-19)

Found running the full ~103-min ATP episode through `diarize-transcribe`: the
output stopped at 51:49 mid-sentence (a 7-min test clip stopped at 4:12), and
`speakerCount` didn't match the segments. Root cause is `Transcribe`'s segment
loop (`native.go`):

```go
processed += count
if processed >= n { break }   // n is the REMAINING count, decremented each turn
pcm = pcm[count:]; n -= count
```

`processed` (cumulative) grows while `n` (remaining) shrinks, so they cross at
the **midpoint** and the loop breaks after ~half the audio. It only ever worked
for single-chunk input (≤ 35 s), where `processed == n == total` on the first
chunk — which is why every parity fixture (all ≤ 35 s; atp-c* are 55 s = 2
chunks, also fine) passed and the defect went unnoticed. **Any recording over
~105 s (3+ chunks) was silently truncated to ~50–60%.**

Fix: terminate against the fixed original length (`total := n; if processed >=
total`). Single-chunk behaviour is provably identical (`total == n`). Added
`TestTranscribeProcessesAllChunks` — 180 s of silence (the per-chunk sound check
skips inference, so a zero-value Model suffices) asserts all 6 chunks are counted;
the bug gave 4. Parity **8/8**; the 3-min clip now covers the full 179.97 s.
The who long-form path was never affected (it chunked correctly); this is purely
the ASR side.

## Cohere encoder weights as zero-copy BF16 mmap views — active RAM 15.5 GB → 2.0 GB (2026-12-19)

User constraint: "the lowest possible ACTIVE (anonymous, non-reclaimable) RAM
footprint." The Cohere encoder's ~576 GEMM weight matrices (1.97 B params) were
widened to F32 on the heap at load (~8.5 GB) and prepacked into resident panels
(~7 GB), pinning ~15.5 GB of anonymous memory for the model's lifetime; peak RSS
on a 3-min clip measured 18.2 GB.

**Fix (commit 1c712b2f):** retain those weights as zero-copy BF16 views into the
still-mmap'd safetensors checkpoint. `loader/safetensors` `GetRaw` returns bytes
borrowed from the mapping (no allocation); `getBF16View` reinterprets them as
`[]uint16` via `unsafe.Slice` (BF16 is little-endian, identical to the native
uint16 layout). The mapping's ~4 GB of pages are reclaimable file cache, not
anonymous heap. Per GEMM call a new `gemmRowsPBf16` widens BF16→F32 into a
reusable ~40 MB scratch (`sc.wF`), prepacks into `sc.wP`, and dispatches to the
same packed-parallel kernel the F32 path used. Numerics are **bit-identical by
construction** — BF16→F32 widening is lossless and neither the accumulation order
nor the kernel changes (`TestZZBF16ViewBitIdentity`: 4.9 M elements identical).
The early `source.Close()` in `Load` is reversed (the mapping must outlive the
model); `pack.go` no longer prepacks encoder layers (bridge/cross/pre/timing
still do).

Measured on a 3-min clip (clean process, 8 pinned cores):

| metric | before | after | reduction |
|---|---|---|---|
| active (RssAnon) peak | ~15.5 GB | **2.0 GB** | **7.6×** |
| peak RSS (VmHWM) | 18.2 GB | **6.0 GB** | **3×** |
| heap after Load | 15.9 GB | 0.87 GB | 18× |
| end-to-end (3-min) | 249 s | 281 s | ~13% slower |

The ~10–13% speed cost is the per-call widen+prepack materialization (the widen
is scalar Go); a modest price for 7.6× less active RAM. Follow-up levers if ever
needed: parallelize the widen across workers, or double-buffer materialization
behind the compute-bound GEMM. Parity **8/8**, `TestDecoderSequences` 35/35.

### Rejected lever: BF16-input batched GEMM kernel (measured, 8–9× slower)

The obvious alternative — feeding native BF16 weights straight to a GEMM kernel
(no widening) — was benchmarked and **rejected** (`zz_bf16gemm_test.go`, gated
behind `SIMD_BF16_GEMM_TEST`). `GemmRowsBF16Parallel` (already exists, used by
`model/mosstranscribe`) is a per-element dot loop, not a blocked GEMM:

| encoder shape (batch×rows×cols) | F32 prepacked | BF16 `GemmRowsBF16Parallel` | ratio |
|---|---|---|---|
| 438×3840×1280 (FFN gate/up) | 17.5 ms | 153.5 ms | 8.8× slower |
| 438×1280×3840 (FFN down) | 18.0 ms | 151.9 ms | 8.4× slower |
| 438×1280×1280 (attention) | 5.5 ms | 51.3 ms | 9.3× slower |
| 64×1280×1280 | 0.9 ms | 7.6 ms | 8.4× slower |

Numerics are fine (`maxAbs/maxOut` ≈ 1.5–2.8e-6, pure F32 rounding) — **speed is
the killer.** Encoder GEMM is compute-bound (~250 FLOP/byte arithmetic intensity,
far above the ~12 balance point), so halving weight traffic cannot compensate for
the missing blocking. Same trap as MR=6 / gebp reblocking: do not hand-write a
blocked BF16 kernel. The widen-then-prepack approach above gets the memory win
while keeping the fast F32 kernel.
