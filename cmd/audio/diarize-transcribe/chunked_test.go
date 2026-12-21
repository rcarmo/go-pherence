package main

import "testing"

func TestMemoryMonitorReadsResidentMemory(t *testing.T) {
	m := newMemoryMonitor(4, 0)
	m.updateRSS()
	if got := m.currentRSSBytes(); got <= 0 {
		t.Fatalf("current RSS=%d, want positive", got)
	}
}
