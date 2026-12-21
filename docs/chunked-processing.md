# Experimental chunked diarization/transcription

`diarize-transcribe` has an opt-in chunked mode intended for experiments with
resident-memory pressure on long recordings. It is **not a parity-preserving
replacement** for the default pipeline and it does not provide a hard RAM
limit.

```bash
diarize-transcribe \
  -who /path/to/who-native \
  -model /path/to/cohere-model \
  -audio long-recording.wav \
  -chunked -mem-cap 4 \
  -out long-recording
```

## What it does

The mode samples Linux process RSS from `/proc/self/statm` and begins with
five-minute outer chunks. Who processes those chunks first, then Cohere
processes them after a forced GC. If current RSS is above 90% of the configured
target, the next chunk is halved, with a one-minute floor. The target affects
chunk selection and logging; it is not an enforced cgroup or address-space cap.

Non-Linux platforms fall back to Go `HeapInuse`, which excludes mmap-backed file
pages. The run-time memory figure therefore represents process RSS on Linux and
Go heap use elsewhere.

The flag accepts a zero or positive target. With chunking enabled, `-mem-cap 0`
selects the default four-GiB target; a negative value is rejected.
The user must ensure that the system can reserve the model mappings. In
particular, `ulimit -v 4GB` is not an equivalent resident-memory constraint:
the 4.29 GB Cohere safetensors mapping plus Go and thread allocations require
more virtual address space even when resident working pages are lower.

## Correctness status

This mode currently does **not preserve sequential diarization behavior**.
The outer chunks are separate Who runs. Speaker IDs are offset per chunk, but
there is no voice-embedding join or identity reconciliation across chunk
boundaries. A single-speaker 26.5-minute recording produced:

| Output | Sequential | `-chunked` |
|---|---:|---:|
| speaker count | 1 | 6 |
| Who turns | 73 | 84 |
| ASR tokens | 6,969 | 6,950 |
| ASR words | 5,118 | 5,117 |
| rendered segments | 55 | 60 |

Only five of the 55/60 rendered segment tuples were shared exactly between
those two JSON outputs. The normalized word stream had 99.736% sequence
similarity across 19 edit blocks; it still differed by one word plus several
substitutions and insertions. The transcript's global speaker alignment is
therefore not equivalent. Do not compare chunked output to the
parity-tested default mode until a cross-chunk speaker join and a parity suite
are implemented.

Cohere already chunks transcription internally into at most 35-second ASR
segments. The outer chunking additionally changes the language-model boundaries,
and Who's outer boundaries may split utterances and speaker turns.

The chunk join formerly concatenated complete per-chunk transcript strings
without separating them (`accountThis`, `skillMD`, and similar artifacts).
`appendChunkText` now inserts one separating space at a chunk boundary unless
one is already present; the corrected long pass showed no known concatenated
boundary artifacts.

## Timing observations

A single non-isolated local run on a 1,590.357-second podcast recorded:

| Mode | Wall time | Processing ratio |
|---|---:|---:|
| sequential | 1,170.7 s (19m31s) | 0.736 seconds of wall per second of audio |
| experimental chunked (after space fix) | 624.1 s (10m24s) | 0.392 seconds of wall per second of audio |

That is 1.88x faster in that run, or 2.55x real-time throughput. It is **not** a
controlled A/B result: the runs occurred at different times, host contention
was not normalized, and the outputs were not equivalent. Treat the timing as a
measurement to investigate, not as a product performance guarantee.

## Memory observations

The original logged “2.9 GB RSS” value came from `runtime.MemStats.HeapInuse`,
which is a Go-heap estimate and is not process RSS. The implementation now reads
Linux process RSS from `/proc/self/statm`.

A corrected 11-second smoke run with `-mem-cap 4` sampled 474–494 MiB during
Who and 5.30–5.32 GiB peak during Cohere. The corrected 26.5-minute pass peaked
at 7,005 MiB. The resident peak exceeds the four-GiB target because the
mapped/full-decode working set is itself above the target. Chunk
shrinking affects the incremental audio buffers, not the model floor. The mode
therefore must not be advertised as capable of guaranteeing a four-GiB resident
ceiling with the full 4.29 GB Cohere checkpoint.

The earlier long-form HeapInuse figures (1.54 GB during Who and 2.96 GB peak
during Cohere) are retained only as historical implementation telemetry, not as
RSS evidence.

## Tests and follow-up work

The command package has unit coverage for adaptive chunk boundaries, chunk-size
reduction, chunk-text joining, and Linux RSS sampling. Missing integration gates
are:

1. Cross-chunk Who identity reconciliation and parity with `joinLanes`.
2. ASR transcript and timestamp parity, or a documented tolerance at boundaries.
3. A controlled long-form A/B benchmark with `/proc` RSS and peak sampling.
4. A smaller/quantized checkpoint if the process must stay below four GiB RSS;
   adaptive audio chunking alone cannot lower the full model's resident floor.
5. A hard resident-memory mechanism if a true cap is required (for example,
   cgroup limits rather than a monitor-only CLI flag).
6. Failure-path coverage around long model runs.

The default, sequential CLI remains the behaviorally validated path. See
[Native Cohere Transcribe 2.0 + who diarization](speech/cohere-transcribe-diarize.md)
for the supported pipeline.

## Implementation references

- `cmd/audio/diarize-transcribe/chunked.go`
- `cmd/audio/diarize-transcribe/rss_linux.go`
- `cmd/audio/diarize-transcribe/rss_other.go`
- `cmd/audio/diarize-transcribe/chunked_test.go`
