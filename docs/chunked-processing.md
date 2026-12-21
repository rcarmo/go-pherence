# Monitored native chunking for diarize-transcribe

`diarize-transcribe -chunked` runs the same Who and Cohere calls as the default
pipeline while reporting process memory from a background monitor. Who and
Cohere already own their parity-preserving chunk boundaries, so the mode does
not add outer chunks:

- Who divides long recordings into 60/300-second pieces and performs its global
  voice-embedding join across all pieces.
- Cohere processes its native 35-second ASR segments.

This corrected design preserves the default transcript, timestamps, speaker
labels, and output serialization. It does not provide a hard RAM cap and does
not make a 4.29 GB model fit below four GiB RSS.

```bash
diarize-transcribe \
  -who /path/to/who-native \
  -model /path/to/cohere-model \
  -audio long-recording.wav \
  -chunked -mem-cap 4 \
  -out long-recording
```

## Memory target

On Linux, memory is sampled from `/proc/self/statm`, so it includes resident Go
heap and file-backed mmap pages. Other platforms fall back to Go `HeapInuse`,
which excludes mmap-backed model pages.

`-mem-cap N` is an advisory GiB reporting target. A zero value selects four GiB
when `-chunked` is enabled; a negative value is rejected. The program reports
when the observed peak exceeds the target, but does not enforce it. Use a cgroup
or another external process limit for an actual hard ceiling. `ulimit -v 4GB`
is not equivalent to four GiB RSS: the model mapping and process virtual-memory
overhead require more address space even before all pages are resident.

## Correctness validation

A 1,590.357-second podcast was run with the current binary in both default and
`-chunked` modes. The structured JSON objects were exactly equal, including:

- full transcript text;
- all 5,118 word records and timestamps;
- all 50 rendered segments;
- one speaker and 73 turns;
- 6,969 tokens; and
- duration.

The emitted VTT files were also byte-identical (29,207 bytes,
SHA-256 `0bc600409aca3de54f231bc2030b3125a818695b701b1c360c66bd2859020be7`).

This replaces the earlier experimental outer-chunk implementation, which ran
independent Who calls per chunk and did not preserve speaker identity. The old
implementation also changed Cohere decoder boundaries and had transcript join
artifacts such as `accountThis`; those paths have been removed.

## Performance and memory observations

The non-isolated long-form runs recorded:

| Mode | Wall time | Processing ratio |
|---|---:|---:|
| default | 1,170.7 s (19m31s) | 0.736 wall seconds per audio second |
| monitored native chunking | 1,212.9 s (20m13s) | 0.763 wall seconds per audio second |

The modes do the same inference work, so no speed guarantee is expected from
`-chunked`; its value is telemetry around the native pipeline. Runs occurred at
different times on a shared host and are not a controlled performance A/B.

Observed process RSS for the monitored long run peaked at 7,096 MiB, with a
1,703 MiB Who peak before the inter-phase GC. The process reported that this
exceeded the four-GiB advisory target. The result demonstrates why an RSS limit
cannot be achieved by audio chunking alone while the full Cohere checkpoint is
resident. A smaller/quantized checkpoint and, for hard enforcement, an external
memory limit are required.

## Tests

`cmd/audio/diarize-transcribe/chunked_test.go` verifies Linux RSS sampling. The
long-form equality above is an integration validation performed with real model
assets; it is intentionally not a normal unit test because the assets are not in
the repository.

The default, sequential CLI and the monitored `-chunked` path now produce the
same behavior. See
[Native Cohere Transcribe 2.0 + who diarization](speech/cohere-transcribe-diarize.md)
for the supported pipeline and model requirements.
