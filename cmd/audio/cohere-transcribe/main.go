// Command cohere-transcribe runs Cohere Transcribe 2.0 (cohere_asr_v2)
// entirely in native Go: log-mel frontend, subsampled Conformer encoder,
// CTC/boundary heads and the cross-attention decoder, with optional word
// timestamps. Both pinned sizes (2.0 and 2.0-nano) are accepted via -model-dir.
package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"time"

	simd "github.com/rcarmo/go-pherence/backends/simd/runtime"
	"github.com/rcarmo/go-pherence/loader/audio"
	"github.com/rcarmo/go-pherence/model/cohereasrv2"
)

type options struct {
	modelDir     string
	audios       stringSlice
	language     string
	clean        bool
	segmentSec   float64
	searchSec    float64
	timestamps   bool
	jsonOutput   bool
	silent       bool
	listLangs    bool
	capabilities bool
	bf16Decode   bool
}

type stringSlice []string

func (s *stringSlice) String() string     { return strings.Join(*s, ",") }
func (s *stringSlice) Set(v string) error { *s = append(*s, v); return nil }

func main() {
	if n, ok := simd.PinToPerformanceCores(); ok {
		fmt.Fprintf(os.Stderr, "cohere-transcribe: pinned to %d performance cores\n", n)
	}
	if err := run(os.Args[1:], os.Stdout, os.Stderr); err != nil {
		fmt.Fprintln(os.Stderr, "cohere-transcribe:", err)
		os.Exit(1)
	}
}

func run(args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("cohere-transcribe", flag.ContinueOnError)
	fs.SetOutput(stderr)
	var opts options
	fs.StringVar(&opts.modelDir, "model-dir", "", "Hugging Face Cohere Transcribe 2.0 model directory (2.0 or 2.0-nano)")
	fs.Var(&opts.audios, "audio", "Input mono/stereo PCM WAV (resampled natively to 16 kHz); repeatable")
	fs.StringVar(&opts.language, "language", "auto", "Language code or name (ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt, vi, zh, auto)")
	fs.BoolVar(&opts.clean, "clean", false, "Clean transcript mode (default verbatim)")
	fs.Float64Var(&opts.segmentSec, "segment-sec", 35, "Maximum decoder segment length in seconds (1..35)")
	fs.Float64Var(&opts.searchSec, "search-sec", 5, "Quiet-region search window in seconds (0..35)")
	fs.BoolVar(&opts.timestamps, "timestamps", false, "Emit per-word timestamps (requires alignment tokenizer)")
	fs.BoolVar(&opts.jsonOutput, "json", false, "Emit JSON instead of plain text")
	fs.BoolVar(&opts.silent, "silent", false, "Suppress progress output on stderr")
	fs.BoolVar(&opts.listLangs, "list-languages", false, "Print supported languages and exit")
	fs.BoolVar(&opts.capabilities, "capabilities", false, "Print native CPU/SIMD capabilities and exit")
	fs.BoolVar(&opts.bf16Decode, "bf16-decode", true, "Run decode GEMVs on BF16 round-to-nearest weight copies (default on: halves decode weight bandwidth, ~1.27x faster decode than the C reference, transcript byte-identical on every fixture; -bf16-decode=false selects the exact F32 path)")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() != 0 {
		return fmt.Errorf("unexpected positional arguments: %v", fs.Args())
	}
	if opts.capabilities {
		fmt.Fprintf(stdout, "goarch=%s simd=%v native=true sampling=false formats=text,json\n", simdName(), simd.HasVecAsm)
		return nil
	}
	if opts.listLangs {
		fmt.Fprintln(stdout, "auto, Arabic (ar), German (de), Greek (el), English (en), Spanish (es), French (fr), Italian (it), Japanese (ja), Korean (ko), Dutch (nl), Polish (pl), Portuguese (pt), Vietnamese (vi), Chinese (zh)")
		return nil
	}
	if opts.modelDir == "" || len(opts.audios) == 0 {
		return errors.New("-model-dir and at least one -audio are required")
	}
	for _, path := range opts.audios {
		if ext := strings.ToLower(filepath.Ext(path)); ext != ".wav" {
			return fmt.Errorf("unsupported audio %q: native CLI currently accepts PCM WAV only", ext)
		}
	}

	timed := opts.timestamps
	started := time.Now()
	if !opts.silent {
		fmt.Fprintf(stderr, "loading native model from %s\n", opts.modelDir)
	}
	model, err := cohereasrv2.Load(opts.modelDir, timed)
	if err != nil {
		return err
	}
	defer model.Close()
	if opts.bf16Decode {
		model.EnableBF16Decode()
	}
	if !opts.silent {
		fmt.Fprintf(stderr, "loaded in %s\n", time.Since(started).Round(time.Millisecond))
	}

	var results []segmentResult
	var combined strings.Builder
	for _, path := range opts.audios {
		samples, rate, err := audio.WAV(path)
		if err != nil {
			return fmt.Errorf("%s: %w", path, err)
		}
		if rate != cohereasrv2.AudioSampleRate {
			samples = audio.ResampleSinc(samples, rate, cohereasrv2.AudioSampleRate)
		}
		if !opts.silent {
			fmt.Fprintf(stderr, "transcribing %s (%.1fs)\n", path, float64(len(samples))/16000)
		}
		var words []word
		opts2 := cohereasrv2.Options{
			Language:   opts.language,
			Clean:      opts.clean,
			SegmentSec: opts.segmentSec,
			SearchSec:  opts.searchSec,
		}
		if timed {
			opts2.Word = func(w string, start, end float64) {
				words = append(words, word{Text: w, Start: start, End: end})
			}
		}
		text, st, err := model.Transcribe(samples, &opts2)
		if err != nil {
			return fmt.Errorf("%s: %w", path, err)
		}
		results = append(results, segmentResult{
			File:  path,
			Text:  text,
			Words: words,
			Stats: stats{AudioSec: st.AudioSec, Segments: st.Segments, EncodeMS: st.EncodeMS, DecodeMS: st.DecodeMS, Tokens: st.Tokens},
		})
		if combined.Len() > 0 {
			combined.WriteByte('\n')
		}
		combined.WriteString(text)
		if !opts.silent {
			fmt.Fprintf(stderr, "  %d tokens, encode %.0fms, decode %.0fms\n", st.Tokens, st.EncodeMS, st.DecodeMS)
		}
	}

	if opts.jsonOutput {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		return enc.Encode(results)
	}
	fmt.Fprintln(stdout, combined.String())
	return nil
}

type segmentResult struct {
	File  string `json:"file"`
	Text  string `json:"text"`
	Words []word `json:"words,omitempty"`
	Stats stats  `json:"stats"`
}

type stats struct {
	AudioSec float64 `json:"audio_sec"`
	Segments int     `json:"segments"`
	EncodeMS float64 `json:"encode_ms"`
	DecodeMS float64 `json:"decode_ms"`
	Tokens   int     `json:"tokens"`
}

type word struct {
	Text  string  `json:"text"`
	Start float64 `json:"start"`
	End   float64 `json:"end"`
}

func simdName() string {
	if simd.HasVecAsm {
		return "arm64-neon"
	}
	return "scalar"
}
