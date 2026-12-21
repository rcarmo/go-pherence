// Command diarize-transcribe combines speaker diarization (desert-ant Who)
// and transcription (Cohere Transcribe 2.0) into one speaker-labeled
// transcript. It reads a PCM WAV directly or decodes compressed audio (MP3,
// M4A/MP4/MOV, FLAC, OGG/OPUS) via the system ffmpeg, runs Who to get speaker
// turns and Cohere to get word-timestamped text, aligns each word to the turn
// that covers it, and writes a WebVTT caption file plus a JSON document.
package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"runtime/debug"
	"strings"
	"time"

	simd "github.com/rcarmo/go-pherence/backends/simd/runtime"

	"github.com/rcarmo/go-pherence/loader/audio"
	"github.com/rcarmo/go-pherence/loader/audio/media"
	"github.com/rcarmo/go-pherence/model/cohereasrv2"
	"github.com/rcarmo/go-pherence/model/who"
)

type options struct {
	whoDir     string
	modelDir   string
	audioPath  string
	out        string
	language   string
	silent     bool
	bf16Decode bool
	memCapGB   int  // Memory cap in GB (0 = unlimited)
	useChunked bool // Use chunked processing mode
}

func main() {
	if n, ok := simd.PinToPerformanceCores(); ok {
		fmt.Fprintf(os.Stderr, "diarize-transcribe: pinned to %d performance cores\n", n)
	}
	if err := run(os.Args[1:], os.Stdout, os.Stderr); err != nil {
		fmt.Fprintln(os.Stderr, "diarize-transcribe:", err)
		os.Exit(1)
	}
}

func run(args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("diarize-transcribe", flag.ContinueOnError)
	fs.SetOutput(stderr)
	var opts options
	fs.StringVar(&opts.whoDir, "who", "", "Who native model directory (who-convert output)")
	fs.StringVar(&opts.modelDir, "model", "", "Cohere Transcribe 2.0 model directory (2.0 or 2.0-nano)")
	fs.StringVar(&opts.audioPath, "audio", "", "Input audio: PCM WAV, or MP3/M4A/MP4/MOV/FLAC/OGG/OPUS decoded via ffmpeg")
	fs.StringVar(&opts.out, "out", "", "Output base path; writes <out>.vtt and <out>.json (default: audio stem)")
	fs.StringVar(&opts.language, "language", "auto", "Transcription language (code, name, or auto)")
	fs.BoolVar(&opts.silent, "silent", false, "Suppress progress output on stderr")
	fs.BoolVar(&opts.bf16Decode, "bf16-decode", true, "Run Cohere decode GEMVs on BF16 round-to-nearest weight copies (default on: ~1.27x faster decode than the C reference, transcript byte-identical on every fixture; -bf16-decode=false selects the exact F32 path)")
	fs.IntVar(&opts.memCapGB, "mem-cap", 0, "Resident-memory target in GiB for adaptive chunking (0 uses 4 GiB with -chunked; advisory, not a hard cap)")
	fs.BoolVar(&opts.useChunked, "chunked", false, "Use memory-monitored adaptive chunked processing (recommended for long audio on memory-constrained systems)")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() != 0 {
		return fmt.Errorf("unexpected positional arguments: %v", fs.Args())
	}
	if opts.whoDir == "" || opts.modelDir == "" || opts.audioPath == "" {
		return errors.New("-who, -model and -audio are required")
	}
	if opts.memCapGB < 0 {
		return errors.New("-mem-cap must be non-negative")
	}
	started := time.Now()
	samples, rate, err := loadAudio(context.Background(), opts.audioPath)
	if err != nil {
		return err
	}
	if rate != cohereasrv2.AudioSampleRate {
		samples = audio.ResampleSinc(samples, rate, cohereasrv2.AudioSampleRate)
		rate = cohereasrv2.AudioSampleRate
	}

	// Use chunked processing if requested or if memory cap is set
	if opts.useChunked || opts.memCapGB > 0 {
		memCap := opts.memCapGB
		if memCap == 0 {
			memCap = 4 // Default to 4GB if chunked but no cap specified
		}

		processor := newChunkedProcessor(
			opts.whoDir,
			opts.modelDir,
			opts.language,
			opts.bf16Decode,
			opts.silent,
			memCap,
		)
		if !opts.silent {
			fmt.Fprintln(stderr, "chunked: EXPERIMENTAL; speaker identity is not joined across chunks and the RSS target is not a hard limit")
		}

		diar, text, stats, words, err := processor.processAudio(context.Background(), samples, rate)
		if err != nil {
			return err
		}

		if !opts.silent {
			fmt.Fprintf(stderr, "diarized %d speakers / %d turns\n", diar.SpeakerCount, len(diar.Turns))
			fmt.Fprintf(stderr, "transcribed %d tokens / %d segments\n", stats.Tokens, stats.Segments)
		}

		segments := align(words, diar.Turns)

		outBase := opts.out
		if outBase == "" {
			outBase = strings.TrimSuffix(opts.audioPath, filepath.Ext(opts.audioPath))
		}
		vtt := renderVTT(segments)
		if err := os.WriteFile(outBase+".vtt", []byte(vtt), 0o644); err != nil {
			return fmt.Errorf("write vtt: %w", err)
		}
		doc := document{
			File:         opts.audioPath,
			Duration:     diar.Duration,
			SpeakerCount: diar.SpeakerCount,
			Text:         text,
			Segments:     segments,
			Words:        words,
		}
		b, err := json.MarshalIndent(doc, "", "  ")
		if err != nil {
			return fmt.Errorf("json: %w", err)
		}
		if err := os.WriteFile(outBase+".json", append(b, '\n'), 0o644); err != nil {
			return fmt.Errorf("write json: %w", err)
		}
		if !opts.silent {
			fmt.Fprintf(stderr, "wrote %s.vtt and %s.json\n", outBase, outBase)
		}
		return nil
	}

	whoModel, err := who.Load(opts.whoDir)
	if err != nil {
		return fmt.Errorf("who: %w", err)
	}
	diar, err := whoModel.Diarize(samples)
	if err != nil {
		return fmt.Errorf("who: diarize: %w", err)
	}
	if !opts.silent {
		fmt.Fprintf(stderr, "diarized %d speakers / %d turns in %s\n", diar.SpeakerCount, len(diar.Turns), time.Since(started).Round(time.Millisecond))
	}

	// Who's graph runs leave a multi-GB transient heap (mel/conv intermediates
	// computed over the whole recording). The Cohere model then maps ~16 GB of
	// F32 weights plus prepacked panels. Go does not return Who's idle pages to
	// the OS on its own and Cohere's allocations do not reuse them, so without
	// this the two heaps coexist and peak RSS is roughly their sum (~27 GB on a
	// 103-minute episode). Releasing Who's memory first keeps the peak at the
	// larger single model (~18 GB).
	whoModel = nil
	runtime.GC()
	debug.FreeOSMemory()

	asr, err := cohereasrv2.Load(opts.modelDir, true)
	if err != nil {
		return fmt.Errorf("cohere: %w", err)
	}
	defer asr.Close()
	if opts.bf16Decode {
		asr.EnableBF16Decode()
	}
	var words []word
	text, st, err := asr.Transcribe(samples, &cohereasrv2.Options{
		Language: opts.language,
		Word: func(w string, start, end float64) {
			words = append(words, word{Text: w, Start: start, End: end})
		},
	})
	if err != nil {
		return fmt.Errorf("cohere: %w", err)
	}
	if !opts.silent {
		fmt.Fprintf(stderr, "transcribed %d tokens / %d segments\n", st.Tokens, st.Segments)
	}

	segments := align(words, diar.Turns)

	outBase := opts.out
	if outBase == "" {
		outBase = strings.TrimSuffix(opts.audioPath, filepath.Ext(opts.audioPath))
	}
	vtt := renderVTT(segments)
	if err := os.WriteFile(outBase+".vtt", []byte(vtt), 0o644); err != nil {
		return fmt.Errorf("write vtt: %w", err)
	}
	doc := document{
		File:         opts.audioPath,
		Duration:     diar.Duration,
		SpeakerCount: diar.SpeakerCount,
		Text:         text,
		Segments:     segments,
		Words:        words,
	}
	b, err := json.MarshalIndent(doc, "", "  ")
	if err != nil {
		return fmt.Errorf("json: %w", err)
	}
	if err := os.WriteFile(outBase+".json", append(b, '\n'), 0o644); err != nil {
		return fmt.Errorf("write json: %w", err)
	}
	if !opts.silent {
		fmt.Fprintf(stderr, "wrote %s.vtt and %s.json\n", outBase, outBase)
	}
	fmt.Fprint(stdout, vtt)
	return nil
}

// loadAudio reads mono samples from path. PCM WAV is read directly; other
// supported formats are decoded to the canonical 16 kHz mono WAV with the
// system ffmpeg/ffprobe via the media adapter, then read from the temp file.
func loadAudio(ctx context.Context, path string) ([]float32, int, error) {
	if strings.ToLower(filepath.Ext(path)) == ".wav" {
		samples, rate, err := audio.WAV(path)
		if err != nil {
			return nil, 0, fmt.Errorf("%s: %w", path, err)
		}
		return samples, rate, nil
	}
	ffmpeg, err := exec.LookPath("ffmpeg")
	if err != nil {
		return nil, 0, fmt.Errorf("decode %s: ffmpeg not found in PATH: %w", path, err)
	}
	ffprobe, err := exec.LookPath("ffprobe")
	if err != nil {
		return nil, 0, fmt.Errorf("decode %s: ffprobe not found in PATH: %w", path, err)
	}
	adapter, err := media.NewFFmpeg(media.Config{
		FFmpegPath:    ffmpeg,
		FFprobePath:   ffprobe,
		MaxInputBytes: 2 << 30, // long-form episodes; duration cap stays at the 4 h default
	})
	if err != nil {
		return nil, 0, fmt.Errorf("decode %s: %w", path, err)
	}
	tmpDir, err := os.MkdirTemp("", "diarize-transcribe-*")
	if err != nil {
		return nil, 0, fmt.Errorf("temp dir: %w", err)
	}
	defer os.RemoveAll(tmpDir)
	decoded := filepath.Join(tmpDir, "input.wav")
	if _, err := adapter.DecodeToFile(ctx, path, decoded); err != nil {
		return nil, 0, fmt.Errorf("decode %s: %w", path, err)
	}
	samples, rate, err := audio.WAV(decoded)
	if err != nil {
		return nil, 0, fmt.Errorf("decode %s: %w", path, err)
	}
	return samples, rate, nil
}

// word is one transcribed token with its timestamp and assigned speaker.
type word struct {
	Text    string  `json:"text"`
	Start   float64 `json:"start"`
	End     float64 `json:"end"`
	Speaker int     `json:"speaker"`
}

// segment is a run of consecutive words spoken by one speaker.
type segment struct {
	Speaker int     `json:"speaker"`
	Start   float64 `json:"start"`
	End     float64 `json:"end"`
	Text    string  `json:"text"`
}

// document is the JSON form of a transcript.
type document struct {
	File         string    `json:"file"`
	Duration     float64   `json:"duration"`
	SpeakerCount int       `json:"speakerCount"`
	Text         string    `json:"text"`
	Segments     []segment `json:"segments"`
	Words        []word    `json:"words"`
}

// align labels each word with the speaker of the Who turn that best covers it
// and groups consecutive same-speaker words into segments, splitting on speaker
// changes and on pauses longer than half a second.
func align(words []word, turns []who.Turn) []segment {
	const gapSplit = 0.5
	var segs []segment
	for i := range words {
		w := &words[i]
		w.Speaker = speakerFor(w.Start, w.End, turns)
		if len(segs) == 0 {
			segs = append(segs, segment{Speaker: w.Speaker, Start: w.Start, End: w.End, Text: w.Text})
			continue
		}
		last := &segs[len(segs)-1]
		if w.Speaker != last.Speaker || w.Start-last.End > gapSplit {
			segs = append(segs, segment{Speaker: w.Speaker, Start: w.Start, End: w.End, Text: w.Text})
			continue
		}
		last.End = w.End
		if strings.HasPrefix(w.Text, " ") {
			last.Text += w.Text
		} else {
			last.Text += " " + w.Text
		}
	}
	return segs
}

// speakerFor returns the speaker of the turn with the greatest overlap with
// [start, end), falling back to the nearest turn when nothing overlaps.
func speakerFor(start, end float64, turns []who.Turn) int {
	if len(turns) == 0 {
		return 0
	}
	mid := (start + end) / 2
	bestOverlap, overlapSpeaker := 0.0, turns[0].Speaker
	bestDist, distSpeaker := math.MaxFloat64, turns[0].Speaker
	for _, t := range turns {
		lo, hi := max(start, t.Start), min(end, t.End)
		if hi > lo && hi-lo > bestOverlap {
			bestOverlap, overlapSpeaker = hi-lo, t.Speaker
		}
		d := 0.0
		if mid < t.Start {
			d = t.Start - mid
		} else if mid > t.End {
			d = mid - t.End
		}
		if d < bestDist {
			bestDist, distSpeaker = d, t.Speaker
		}
	}
	if bestOverlap > 0 {
		return overlapSpeaker
	}
	return distSpeaker
}

// renderVTT formats segments as a WebVTT document with a "Speaker N:" label.
func renderVTT(segs []segment) string {
	var b strings.Builder
	b.WriteString("WEBVTT\n\n")
	for _, s := range segs {
		b.WriteString(vttTime(s.Start))
		b.WriteString(" --> ")
		b.WriteString(vttTime(s.End))
		fmt.Fprintf(&b, "\nSpeaker %d: %s\n\n", s.Speaker, s.Text)
	}
	return b.String()
}

// vttTime renders t as HH:MM:SS.mmm.
func vttTime(t float64) string {
	if t < 0 {
		t = 0
	}
	ms := int(t*1000 + 0.5)
	return fmt.Sprintf("%02d:%02d:%02d.%03d", ms/3600000, ms/60000%60, ms/1000%60, ms%1000)
}
