// chunked.go implements memory monitoring around Who and Cohere's native,
// parity-preserving chunk loops. The resident-memory target is advisory: model
// residency can exceed it, and it is not a substitute for a cgroup limit.
package main

import (
	"context"
	"fmt"
	"os"
	"runtime"
	"runtime/debug"
	"sync"
	"time"

	"github.com/rcarmo/go-pherence/model/cohereasrv2"
	"github.com/rcarmo/go-pherence/model/who"
)

// memoryMonitor continuously tracks process RSS on supported platforms and
// provides a high-water signal when the configured target is nearly exhausted.
type memoryMonitor struct {
	capBytes      int64 // Memory cap in bytes
	checkInterval time.Duration

	mu         sync.RWMutex
	currentRSS int64
	peakRSS    int64

	stopCh  chan struct{}
	stopped bool
}

func newMemoryMonitor(capGB int, checkInterval time.Duration) *memoryMonitor {
	return &memoryMonitor{
		capBytes:      int64(capGB) * 1024 * 1024 * 1024,
		checkInterval: checkInterval,
		stopCh:        make(chan struct{}),
	}
}

// start begins monitoring in a background goroutine.
func (m *memoryMonitor) start() {
	go func() {
		ticker := time.NewTicker(m.checkInterval)
		defer ticker.Stop()

		for {
			select {
			case <-ticker.C:
				m.updateRSS()
			case <-m.stopCh:
				return
			}
		}
	}()
}

// stop halts the monitoring goroutine.
func (m *memoryMonitor) stop() {
	m.mu.Lock()
	defer m.mu.Unlock()
	if !m.stopped {
		close(m.stopCh)
		m.stopped = true
	}
}

// updateRSS reads current resident memory and updates internal state.
func (m *memoryMonitor) updateRSS() {
	rss, err := processRSSBytes()
	if err != nil {
		// Non-Linux fallback: this still measures Go-managed resident heap,
		// although it cannot account for mmap-backed model pages.
		var ms runtime.MemStats
		runtime.ReadMemStats(&ms)
		rss = int64(ms.HeapInuse)
	}

	m.mu.Lock()
	m.currentRSS = rss
	if rss > m.peakRSS {
		m.peakRSS = rss
	}
	m.mu.Unlock()
}

// currentRSSBytes returns the current RSS estimate.
func (m *memoryMonitor) currentRSSBytes() int64 {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.currentRSS
}

// peakRSSBytes returns the peak RSS observed.
func (m *memoryMonitor) peakRSSBytes() int64 {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.peakRSS
}

// chunkedProcessor adds memory monitoring around the models' native chunks.
type chunkedProcessor struct {
	whoDir     string
	modelDir   string
	language   string
	bf16Decode bool
	silent     bool

	memMon *memoryMonitor
}

func newChunkedProcessor(whoDir, modelDir, language string, bf16Decode, silent bool, memCapGB int) *chunkedProcessor {
	return &chunkedProcessor{
		whoDir:     whoDir,
		modelDir:   modelDir,
		language:   language,
		bf16Decode: bf16Decode,
		silent:     silent,
		memMon:     newMemoryMonitor(memCapGB, 100*time.Millisecond),
	}
}

// processAudio runs the full, parity-preserving Who and Cohere pipelines with
// process-memory telemetry around the two phases.
func (cp *chunkedProcessor) processAudio(ctx context.Context, samples []float32, sampleRate int) (*who.Result, string, cohereasrv2.Stats, []word, error) {
	cp.memMon.start()
	defer cp.memMon.stop()

	totalSamples := len(samples)
	totalSec := totalSamples / sampleRate

	if !cp.silent {
		fmt.Fprintf(os.Stderr, "chunked: processing %d seconds of audio with %d GiB RSS target\n",
			totalSec, int(cp.memMon.capBytes/(1024*1024*1024)))
	}

	// Phase 1: Process Who diarization in chunks
	diarResult, err := cp.processWhoChunked(ctx, samples, sampleRate)
	if err != nil {
		return nil, "", cohereasrv2.Stats{}, nil, fmt.Errorf("who chunked: %w", err)
	}

	if !cp.silent {
		fmt.Fprintf(os.Stderr, "chunked: who complete, peak memory %d MB\n",
			cp.memMon.peakRSSBytes()/(1024*1024))
	}

	// Force GC and free OS memory before loading Cohere.
	runtime.GC()
	debug.FreeOSMemory()
	cp.memMon.updateRSS()

	if !cp.silent {
		fmt.Fprintf(os.Stderr, "chunked: after GC, memory %d MB\n",
			cp.memMon.currentRSSBytes()/(1024*1024))
	}

	// Phase 2: Process Cohere transcription in chunks
	text, stats, words, err := cp.processCohereChunked(ctx, samples, sampleRate)
	if err != nil {
		return nil, "", cohereasrv2.Stats{}, nil, fmt.Errorf("cohere chunked: %w", err)
	}

	if !cp.silent {
		peak := cp.memMon.peakRSSBytes()
		fmt.Fprintf(os.Stderr, "chunked: complete, peak memory %d MB\n", peak/(1024*1024))
		if peak > cp.memMon.capBytes {
			fmt.Fprintf(os.Stderr, "chunked: memory target exceeded: peak %d MB > target %d MB\n",
				peak/(1024*1024), cp.memMon.capBytes/(1024*1024))
		}
	}

	return diarResult, text, stats, words, nil
}

// processWhoChunked delegates to Who's parity-preserving internal 60/300-second
// piece handling and global voice join. Splitting the call into independent
// Diarize invocations loses recording-wide normalization and speaker identity.
func (cp *chunkedProcessor) processWhoChunked(ctx context.Context, samples []float32, _ int) (*who.Result, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	whoModel, err := who.Load(cp.whoDir)
	if err != nil {
		return nil, fmt.Errorf("load who: %w", err)
	}
	return whoModel.Diarize(samples)
}

// processCohereChunked delegates to Cohere's native 35-second segmentation.
// A second outer chunk boundary changes decoder context and therefore changes
// the transcript. The native loop already bounds encoder/decoder scratch.
func (cp *chunkedProcessor) processCohereChunked(ctx context.Context, samples []float32, _ int) (string, cohereasrv2.Stats, []word, error) {
	if err := ctx.Err(); err != nil {
		return "", cohereasrv2.Stats{}, nil, err
	}
	asrModel, err := cohereasrv2.Load(cp.modelDir, true)
	if err != nil {
		return "", cohereasrv2.Stats{}, nil, fmt.Errorf("load cohere: %w", err)
	}
	defer asrModel.Close()

	if cp.bf16Decode {
		asrModel.EnableBF16Decode()
	}

	var words []word
	text, stats, err := asrModel.Transcribe(samples, &cohereasrv2.Options{
		Language: cp.language,
		Word: func(w string, start, end float64) {
			words = append(words, word{Text: w, Start: start, End: end})
		},
	})
	return text, stats, words, err
}
