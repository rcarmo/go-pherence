package main

import (
	"strings"
	"testing"
)

func TestChunkedProcessorReducesChunkSize(t *testing.T) {
	p := &chunkedProcessor{chunkSec: 300, minChunkSec: 60}
	p.reduceChunkSize()
	if p.chunkSec != 150 {
		t.Fatalf("chunkSec=%d, want 150", p.chunkSec)
	}
	p.chunkSec = 90
	p.reduceChunkSize()
	if p.chunkSec != 60 {
		t.Fatalf("chunkSec=%d, want floor 60", p.chunkSec)
	}
}

func TestChunkEndUsesCurrentChunkSize(t *testing.T) {
	const (
		total = 1000 * 16000
		rate  = 16000
	)
	if got := chunkEnd(0, total, rate, 300); got != 4800000 {
		t.Fatalf("300s end=%d, want 4800000", got)
	}
	if got := chunkEnd(4800000, total, rate, 150); got != 7200000 {
		t.Fatalf("150s adaptive end=%d, want 7200000", got)
	}
	if got := chunkEnd(7200000, total, rate, 600); got != total {
		t.Fatalf("tail end=%d, want %d", got, total)
	}
}

func TestAppendChunkTextSeparatesChunks(t *testing.T) {
	var b strings.Builder
	appendChunkText(&b, "first")
	appendChunkText(&b, "second")
	appendChunkText(&b, " third")
	if got, want := b.String(), "first second third"; got != want {
		t.Fatalf("joined text=%q, want %q", got, want)
	}
}

func TestMemoryMonitorReadsResidentMemory(t *testing.T) {
	m := newMemoryMonitor(4, 0)
	m.updateRSS()
	if got := m.currentRSSBytes(); got <= 0 {
		t.Fatalf("current RSS=%d, want positive", got)
	}
}
