# Pocket TTS BF16 eight-row candidate — 30 September 2026

The amd64 eight-row BF16 GEMV candidate improves the recorded kernel microbenchmarks, while matched full-request timings show no clear gain in the 1.2-second emitted-audio case. The implementation is staged but uncommitted. Commit/publication and the next optimisation slice await Rui's listening and acceptance disposition. No general end-to-end speedup or audio-quality acceptance has been established.

## Source and workload

Baseline: `a90aec30567d485784f2e04d1803c543c9f2817f`, synced by fast-forward from origin. Candidate: `gemv.go` plus architecture-specific eight-row BF16/F32 dot leaf, portable fallback and tests. Native ARM64 four-row and scalar paths are unchanged. The shared BF16 GEMV API also serves DiffusionGemma and the batched BF16 GEMM wrapper. Row/column tails, the batched wrapper and scalar fallback have bounded kernel tests; no released DiffusionGemma workload was run.

Host: Intel i7-12700, Linux/amd64, Go 1.26.3, `GOMAXPROCS=2`, `nice -n 10`. All approved runs use fresh `env -i`, both GPU loader disable flags and pinned public English model/tokenizer/Alba voice assets. The shared Go build cache had been cleared earlier; rebuild and model setup are outside warm benchmark measurement. The host is shared with other work; every timing sample and contention metadata is preserved.

The deterministic benchmark uses token IDs `[2994,578,682]`, fixed caller noise, one LSD step and EOS threshold -4. Capacity 25 emits 15 frames / 28,800 samples / 1.2 seconds; throughput uses emitted audio, not capacity.

## Numerical evidence

The exact 16-name CPU-only gate passed at 22:09:27.463082766–22:09:36.123015243 UTC, exit 0. It covers new row/column tails, scalar fallback, malformed inputs, released upstream FlowLM/flow/Mimi/end-to-end fixture checks, streaming equivalence and zero-warm-allocation tests. Existing tolerances are unchanged.

Independent F64 comparison over 2,448 deterministic non-dyadic/dynamic-range outputs measured max absolute error `7.89331175155894e-4`, RMS `7.880922585391383e-5` and max scaled/clamped-relative error `2.59830781033088e-5`. Each comparison uses a sum-of-absolute-products F32 error bound scaled by eight-lane accumulation depth. The x4 schedule identity counter was zero; exact bits are diagnostic only. GNU disassembly shows per-row FMA accumulation and horizontal reduction order unchanged. Write canaries do not prove absence of read-overrun. A subsequent reviewed Linux/amd64 guard-page test passed for rows 1–17, vector/scalar column tails through 119, both input/output boundary placements and 4 KiB middle-page storage. It does not cover every alignment or interior row boundary.

## Timing

Kernel medians, five samples per mode (microbenchmark order x4 then dispatch):

| Shape | x4 | x8 dispatch | Median reduction |
|---|---:|---:|---:|
| 512×512 | 9.887 µs | 8.259 µs | 16.5% |
| 1024×1024 | 43.635 µs | 39.324 µs | 9.9% |
| 3072×1024 | 135.830 µs | 130.315 µs | 4.1% |
| 4096×1024 | 210.901 µs | 176.606 µs | 16.3% |
| 1024×4096 | 166.529 µs | 153.884 µs | 7.6% |

The initial unmatched model batches overlapped substantially. Five later alternating pairs use preserved baseline/candidate binaries, order AB, BA, AB, BA, AB, three iterations each. They ran 22:16:23.257839316–22:16:56.338540383 UTC, all exit 0, 30 named samples:

| Workload | Baseline range / median | Candidate range / median | B/A paired ratios |
|---|---:|---:|---|
| First 80 ms chunk | 48.769–57.141 / 49.890 ms | 46.829–52.913 / 48.609 ms | 1.0159, 0.8195, 0.9967, 0.9500, 1.0563 |
| Five frames / 400 ms | 142.418–154.010 / 145.326 ms | 137.471–146.965 / 139.595 ms | 1.0151, 0.9064, 0.9473, 0.9474, 0.9803 |
| 25-frame capacity / 1.2 s emitted | 389.538–438.012 / 403.969 ms | 385.500–422.360 / 404.038 ms | 1.0843, 0.9406, 0.8801, 1.0002, 1.0147 |

First/five-frame medians are modestly lower, with visible order/load effects. The long case is effectively unchanged. One candidate five-frame sample (pair 1B) reports 1,773 B/op and two allocations; the other 29 samples report zero. Its cause is unverified. Earlier allocation gates passed, but AllocsPerRun temporarily uses one CPU and integer-averages totals. A separate reviewed ten-call aggregate MemStats window with GOMAXPROCS=2 measured zero total mallocs and zero allocated bytes at 22:27:38.327029793–22:27:41.722362601 UTC; this bounds that window only. The 1B outlier is retained and unexplained.

An initial direct-binary invocation used the repository-root working directory and failed to find relative `testdata/english-upstream.yaml`. It produced no timing sample and stopped the sequence. Its evidence is preserved separately in `paired/`; only the corrected package-CWD sequence is included above.

Separate CPU sampling moved BF16 dot flat share from x4 38.99% to x8 36.38%; profile shares are not timing evidence. Baseline/candidate CPU and memory profiles, matching binaries, exact command/UTC metadata, raw timing samples, capture sources and failure evidence are preserved under `/workspace/exports/pocket-opt-20260930/` (original working copies: `/workspace/tmp/pocket-opt-20260930/`). Model assets stay outside Git.

## Generated audio

Four reviewed captures compare the frozen baseline/candidate with seed 0, temperature 0.3, one LSD step, 64-frame capacity and EOS -4. Before WAV conversion, F32 PCM is checked for finite values, range [-1,1], audible RMS, emitted count and capacity. All four preflights passed.

- `The train arrives at seven thirty five.` emits 32 frames / 61,440 samples / 2.56 seconds, RMS 0.0671941, peak 0.494234.
- `Hello world!` emits 14 frames / 26,880 samples / 1.12 seconds, RMS 0.0616627, peak 0.325472.

Both same-host F32 error distributions (max absolute, RMS, relative RMS, p50/p95/p99) measured zero across emitted samples. Generated outputs are not hash-compared. Existing 4e-5/5e-5 same-host bounds are regression limits, not perceptual qualification. Paired WAVs are attached to the project chat and await Rui's listening feedback.

A distinct longer numbers prompt (`The answer is forty two. One, two, three, four, five.`) filled the 64-frame / 5.12-second baseline capacity and stopped capture before writing audio. The failure remains separate evidence that this prompt did not finish within that bound; changing to known prompts does not resolve it.

Compile-only `go vet ./...`, `go build ./...`, and Linux arm64/riscv64 builds of SIMD and Pocket TTS passed. No candidate race run or whole-tree test suite was executed. Direct source review by `@default` covered the bounded execution paths and evidence; a separate delegated source review timed out.

Native ARM64/RVV execution on the candidate, wider shared-kernel impact, long soak, allocation-outlier cause and broader perceptual quality are open. No GPU/recovery operation was performed or authorised.
