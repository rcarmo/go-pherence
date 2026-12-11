# Cohere Transcribe 2.0 — native Go port plan

Goal: full go-pherence port of `CohereLabs/cohere-transcribe-2.0` (ASR v2, 2B) with ARMv9 SIMD,
reusing existing kernels and repo structure. CPU-only target (aarch64, 12 cores).

## Reference material (done)

- [x] Clone repo `~/go-pherence` (HEAD 99ac9cd9) + HF model `~/scratch/cohere-model` (sha `48365bd7`)
- [x] `~/.venv-ref` with torch 2.15 cpu + transformers 5.27.0 (`cohere_asr_v2` class)
- [x] Read all modeling/processing/feature-extraction reference code
- [x] HF parity oracle outputs saved: `/tmp/{en_us,ja_jp,de_de}_out.pt`, `/tmp/en_us_enc.pt`
      (sequences, wts/wbl logits, encoder hs9/hs25, input_features, masks, texts)
- [x] Tokenizer contract fully characterized:
  - [x] main `tokenizer.json`: BPE vocab 16384, 23069 merges, 255 special added tokens (ids 0–254),
        `▁`=13764 (=decoder_start), byte-fallback `<0xNN>` tokens, normalizer =
        `Precompiled(charsmap) → Prepend("▁") → Replace(" "→"▁")`
  - [x] Precompiled charsmap ≈ NFKC + removes some chars (e.g. U+0748); verified NFKC matches all
        3 fixture texts; 217/≈exotic divergence chars documented (random-unicode audit)
  - [x] Verified: `repo.Encode('▁'+NFKC(text).replace(' ','▁')) == HF.Encode(text)` for en/ja
  - [x] Repo tokenizer gaps found: (a) no NFKC/prepend normalization (detectNormalizer→None),
        (b) unknown runes DROPPED instead of byte-fallback (`ÿ`→`[]` vs HF `[▁,<0xC3>,<0xBF>]`),
        (c) Decode doesn't handle `<0xNN>` byte tokens, (d) no special-token skipping
        (HF `tokenizer.decode` defaults skip_special_tokens=True; unk/pad/eos→'')
  - [x] HF decode chain: Replace(▁→space), ByteFallback, Fuse, Strip(" ",1,0); skip specials
  - [x] alignment tokenizer: vocab 14716, ids 0..14964 (249 gaps), blank `▁`=14964, CTC head
        vocab 14965; normalizer = Replace(\s+→' '), Replace(٬→.), Remove [C,P,S]&&!.[^] (dots
        kept only adjacent to Nd/No), Strip, Precompiled, Prepend(▁), Replace(' '→'▁');
        labels = encode(NFKC(word).casefold()), drop blank
- [x] Feature extractor contract: preemphasis 0.97 (first sample kept, rest y[n]-0.97y[n-1],
      masked), torch.stft n_fft=512 win=400 hop=160 **symmetric (periodic=False) Hann**,
      power spectrum, checkpoint mel fb `[128,257]` = slaney mel filterbank (verified == 
      `mel_filter_bank(...).T` up to bf16 rounding), log(x+2^-24), then per-utterance mean/var
      normalization over valid frames (var over frames-1, +1e-5 eps), mask applied
- [x] Encoder graph: subsampler (conv2d 1→256 k3 s2 p1, silu, 3× [depthwise k3 s2 p1 + pointwise
      1×1 + silu], linear 256·(128/8)→1280+bias, channel masking), RoPE theta 1e4, 48 macaron
      blocks (pre-RMSNorm; ff1 0.5-residual; self-attn w/ per-head QK-RMSNorm(160)+RoPE; conv
      module GLU→depthwise k9 SAME→BatchNorm→silu→pointwise; ff2 0.5-residual), out_norm RMSNorm;
      alignment heads read hidden_states[9] and [25] (block outputs before final norm)
- [x] Decoder graph: embed 16384×1024, 8 layers (self-attn GQA 8/4 heads head_dim 128 + per-head
      QK-norm + RoPE; cross-attn 8/8 no RoPE; SwiGLU ffn), final RMSNorm, encoder_bridge
      `[1024,1280]` = multi_modal_projector applied to encoder last_hidden, proj_out tied to
      embeddings; greedy decode; prompt = [▁, <|startofcontext|>, <|startoftranscript|>, <|pnc|>,
      <|mode|>, <|lang|>] (decoder prepends DecoderStartID=13764 itself)
- [x] Alignment heads: CTC head conv1x1 `[14965,1280]` on hs[9]; boundary head projector
      (enc_proj 1280→256 + subframe_embeddings [8,256] + mel_proj conv1d k5 p2 on log-mels) +
      4× dilated [1,2,4,8] blocks (masked GroupNorm(1 group) + conv k5 dil + silu + pointwise,
      residual) + classifier conv1x1 →2; word times via CTC forced-align + boundary DP placement
- [x] Tensor inventory confirmed (see summary); decoder names `transf_decoder._decoder.*` with
      `self_norm/cross_norm/ffn_norm`, `self_attention/cross_attention.{q,k,v,o}_proj,q_norm,k_norm`,
      `ffn.{gate,up,down}_proj`; pre_encode conv indices {0,2,5} depthwise / {3,6} pointwise;
      no `pre_encode.norm.weight`
- [x] Surveyed reusable kernels: runtime SgemmNT/GemvRows(Parallel)/GemmRows(Parallel)/RMSNorm/
      SiLU/Softmax/GQAAttention(+Parallel)/Sdot/Saxpy, fft ForwardRealInto/PowerSpectrumSIMD/
      PrecomputeMelFilters, kernels GELU/LayerNorm/ApplyRoPE, weights.OpenSafetensors,
      safetensors GetFloat32/GetBF16, audio WAV/media.OpenCanonicalPCM, half

## Code written (in progress, needs fixes)

- [x] `model/cohereasrv2/config.go` — pinned contract + Check()
- [x] `model/cohereasrv2/tokenizer.go` — Processor wrapper (needs: normalization + byte-fallback
      encode/decode per gaps above; currently uses basetokenizer directly)
- [x] `model/cohereasrv2/mel.go` — logMelFrames (needs: symmetric Hann not periodic; preemphasis
      masking; per-utterance mean/var normalization; use checkpoint fb; verify vs HF oracle)
- [x] `model/cohereasrv2/simd.go` — kernel wrappers
- [x] `model/cohereasrv2/load.go` — weight loading (needs: fix decoder names/shapes, pre_encode
      conv indices, q_norm/k_norm shapes [160])

## TODO

- [ ] Fix `load.go` tensor names/shapes vs actual checkpoint inventory
- [ ] `model/cohereasrv2/mel.go`: rewrite front-end to match HF exactly (symmetric hann,
      preemphasis, mean/var norm, checkpoint fb); parity-test vs `/tmp/en_us_mel.npy`
- [ ] `model/cohereasrv2/tokenizer.go`: add Cohere normalizer (NFKC+prepend+space→▁), byte-fallback
      encode (unknown rune → UTF-8 bytes → `<0xNN>` tokens), decode with `<0xNN>` handling +
      special-token skip + Strip(" ",1,0); parity-test vs HF on fixtures
- [ ] `model/cohereasrv2/encoder.go`: subsampler + 48 conformer blocks + RoPE + attention
      (reuse kernels.GQAAttention / runtime SgemmNTPackedTo / GemmRowsParallel); capture hs[9], hs[25]
- [ ] `model/cohereasrv2/decoder.go`: embeddings, 8 decoder layers, cross-attention, greedy decode,
      KV cache; proj_out tied
- [ ] `model/cohereasrv2/alignment.go`: CTC head + boundary head + forced-align (port torchaudio
      `forced_align`/`merge_tokens` or use model/whisper ForceAlign pattern) + boundary DP placement
      (`_place_word_boundaries` port); word timestamps
- [ ] `model/cohereasrv2/native.go`: top-level Model (Load, Transcribe, Close), mirroring
      mosstranscribe NativeModel; long-audio chunking (35s clips, energy-based split) if feasible
- [ ] ARMv9 SIMD: verify existing arm64 asm coverage (sgemm/gebp/vec/fft NEON) for the ops used;
      add NEON-specific paths only where measured gaps exist; 5 required tests/benchmarks per op
- [ ] `cmd/audio/cohere-transcribe/main.go` CLI (mirror moss-transcribe: -model-dir, -audio,
      formats, -capabilities, backend print)
- [ ] Tests: unit (scalar oracle, randomized, edge/tail), parity vs HF oracle fixtures
      (opt-in via env var like moss-transcribe-parity), mel parity, tokenizer parity
- [ ] `model/cohereasrv2/README.md` + `docs/speech/cohere-transcribe-2.md` (pinned refs, license,
      payload sizes, native graph contract)
- [ ] Register in `docs/model-coverage-manifest.json`, `docs/models/supported-models.md`,
      Makefile targets; pass `docs/model_layout_test.go`
- [ ] Run `go test ./...`, `go vet`, pre-release profiling per AGENTS.md, delete captures
- [ ] Cleanup: stray JSON files in `/home/me` from early curl chain

## Key numbers

- Model: 2B params, BF16 checkpoint 4,294,823,566 B, 1827 tensors, sha256 blob
  `5e01a045ead950252eae3d10a7984d4da102e625`, repo sha `48365bd792a8542f8a833ee468c261106a9dc80d`
- Encoder: 48 layers × 1280 hidden, 8 heads (head_dim 160), inter 3840, conv k9, subsume 8×
- Decoder: 8 layers × 1024 hidden, 8 heads head_dim 128, 4 KV heads, inter 3072, vocab 16384 tied
- Alignment: CTC vocab 14965 (blank=14964=`▁`), boundary hidden 256, dilations [1,2,4,8]
- Prompt IDs example (en/verbatim): [13764, 7, 4, 5, 221, 62]; ja: [..., 98]; de: [..., 76]
- Fixtures: en_us 160320 samples → 1003 mel frames → 126 encoder frames; texts saved in /tmp
