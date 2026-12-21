// chunked.go implements the experimental memory-targeted chunked path for
// diarize-transcribe. The target affects adaptive chunk sizing; it is not a hard
// memory limit, and this path does not yet preserve cross-chunk speaker identity.
package main

import (
	"context"
	"fmt"
	"os"
	"runtime"
	"runtime/debug"
	"strings"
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

	mu            sync.RWMutex
	currentRSS    int64
	peakRSS       int64
	highWaterMark bool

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
	m.highWaterMark = rss > (m.capBytes * 9 / 10) // 90% threshold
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

// isHighWaterMark returns true if RSS exceeds 90% of cap.
func (m *memoryMonitor) isHighWaterMark() bool {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.highWaterMark
}

// availableBytes returns remaining memory before hitting cap.
func (m *memoryMonitor) availableBytes() int64 {
	m.mu.RLock()
	defer m.mu.RUnlock()
	avail := m.capBytes - m.currentRSS
	if avail < 0 {
		return 0
	}
	return avail
}

// chunkedProcessor implements memory-monitored adaptive chunking.
type chunkedProcessor struct {
	whoDir     string
	modelDir   string
	language   string
	bf16Decode bool
	silent     bool

	memMon      *memoryMonitor
	chunkSec    int // Current chunk size in seconds (dynamically adjusted)
	minChunkSec int // Minimum chunk size
}

func newChunkedProcessor(whoDir, modelDir, language string, bf16Decode, silent bool, memCapGB int) *chunkedProcessor {
	return &chunkedProcessor{
		whoDir:      whoDir,
		modelDir:    modelDir,
		language:    language,
		bf16Decode:  bf16Decode,
		silent:      silent,
		memMon:      newMemoryMonitor(memCapGB, 100*time.Millisecond),
		chunkSec:    300, // Start with 5-minute chunks
		minChunkSec: 60,  // Don't go below 1 minute
	}
}

// processAudio processes the entire audio file using adaptive chunking.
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
		fmt.Fprintf(os.Stderr, "chunked: complete, peak memory %d MB\n",
			cp.memMon.peakRSSBytes()/(1024*1024))
	}

	return diarResult, text, stats, words, nil
}

// processWhoChunked runs Who diarization on audio chunks.
func (cp *chunkedProcessor) processWhoChunked(ctx context.Context, samples []float32, sampleRate int) (*who.Result, error) {
	// Load Who model once
	whoModel, err := who.Load(cp.whoDir)
	if err != nil {
		return nil, fmt.Errorf("load who: %w", err)
	}

	totalSamples := len(samples)

	var allTurns []who.Turn
	speakerOffset := 0

	for start := 0; start < totalSamples; {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		if cp.memMon.isHighWaterMark() {
			cp.reduceChunkSize()
			if !cp.silent {
				fmt.Fprintf(os.Stderr, "chunked: high water mark, reducing chunk to %ds\n", cp.chunkSec)
			}
		}

		end := chunkEnd(start, totalSamples, sampleRate, cp.chunkSec)
		chunk := samples[start:end]
		chunkDuration := float64(end-start) / float64(sampleRate)

		if !cp.silent {
			fmt.Fprintf(os.Stderr, "chunked: who chunk %d-%ds (%.1fs), memory %d MB\n",
				start/sampleRate, end/sampleRate, chunkDuration,
				cp.memMon.currentRSSBytes()/(1024*1024))
		}

		// Process this chunk.
		result, err := whoModel.Diarize(chunk)
		if err != nil {
			return nil, fmt.Errorf("diarize chunk %d-%d: %w", start/sampleRate, end/sampleRate, err)
		}

		// Adjust turn timestamps to global time and offset speaker IDs
		for _, turn := range result.Turns {
			adjustedTurn := turn
			adjustedTurn.Start += float64(start) / float64(sampleRate)
			adjustedTurn.End += float64(start) / float64(sampleRate)
			adjustedTurn.Speaker += speakerOffset
			allTurns = append(allTurns, adjustedTurn)
		}
		speakerOffset += result.SpeakerCount

		// Free chunk-specific memory before selecting the next chunk size.
		runtime.GC()
		cp.memMon.updateRSS()
		start = end
	}

	// Merge results into final output
	finalResult := &who.Result{
		Duration:     float64(totalSamples) / float64(sampleRate),
		SpeakerCount: speakerOffset,
		Turns:        allTurns,
	}

	return finalResult, nil
}

// processCohereChunked runs Cohere transcription on audio chunks.
func (cp *chunkedProcessor) processCohereChunked(ctx context.Context, samples []float32, sampleRate int) (string, cohereasrv2.Stats, []word, error) {
	// Load Cohere model once
	asrModel, err := cohereasrv2.Load(cp.modelDir, true)
	if err != nil {
		return "", cohereasrv2.Stats{}, nil, fmt.Errorf("load cohere: %w", err)
	}
	defer asrModel.Close()

	if cp.bf16Decode {
		asrModel.EnableBF16Decode()
	}

	totalSamples := len(samples)

	var allText strings.Builder
	var allWords []word
	combinedStats := cohereasrv2.Stats{}

	for start := 0; start < totalSamples; {
		if err := ctx.Err(); err != nil {
			return "", cohereasrv2.Stats{}, nil, err
		}
		if cp.memMon.isHighWaterMark() {
			cp.reduceChunkSize()
			if !cp.silent {
				fmt.Fprintf(os.Stderr, "chunked: high water mark, reducing chunk to %ds\n", cp.chunkSec)
			}
		}

		end := chunkEnd(start, totalSamples, sampleRate, cp.chunkSec)
		chunk := samples[start:end]
		chunkDuration := float64(end-start) / float64(sampleRate)

		if !cp.silent {
			fmt.Fprintf(os.Stderr, "chunked: cohere chunk %d-%ds (%.1fs), memory %d MB\n",
				start/sampleRate, end/sampleRate, chunkDuration,
				cp.memMon.currentRSSBytes()/(1024*1024))
		}

		// Process this chunk.
		var words []word
		text, stats, err := asrModel.Transcribe(chunk, &cohereasrv2.Options{
			Language: cp.language,
			Word: func(w string, startTime, endTime float64) {
				// Adjust word timestamps to global time
				globalStart := startTime + float64(start)/float64(sampleRate)
				globalEnd := endTime + float64(start)/float64(sampleRate)
				words = append(words, word{Text: w, Start: globalStart, End: globalEnd})
			},
		})
		if err != nil {
			return "", cohereasrv2.Stats{}, nil, fmt.Errorf("transcribe chunk %d-%d: %w", start/sampleRate, end/sampleRate, err)
		}

		appendChunkText(&allText, text)
		allWords = append(allWords, words...)

		// Accumulate stats
		combinedStats.AudioSec += stats.AudioSec
		combinedStats.Tokens += stats.Tokens
		combinedStats.Segments += stats.Segments

		// Free chunk-specific memory before selecting the next chunk size.
		runtime.GC()
		cp.memMon.updateRSS()
		start = end
	}

	return allText.String(), combinedStats, allWords, nil
}

// reduceChunkSize decreases the chunk size when memory pressure is high.
func (cp *chunkedProcessor) reduceChunkSize() {
	newSize := cp.chunkSec / 2
	if newSize < cp.minChunkSec {
		newSize = cp.minChunkSec
	}
	cp.chunkSec = newSize
}

func chunkEnd(start, total, sampleRate, chunkSec int) int {
	end := start + sampleRate*chunkSec
	if end > total {
		return total
	}
	return end
}

func appendChunkText(out *strings.Builder, chunk string) {
	if chunk == "" {
		return
	}
	current := out.String()
	if current != "" && !strings.HasSuffix(current, " ") && !strings.HasPrefix(chunk, " ") {
		out.WriteByte(' ')
	}
	out.WriteString(chunk)
}
