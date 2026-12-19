package cohereasrv2

import (
	"os"
	"runtime"
	"sync"
	"testing"
	"time"

	"github.com/rcarmo/go-pherence/loader/audio"
)

func zzMemMB() (alloc, sys, idle, released uint64) {
	var ms runtime.MemStats
	runtime.ReadMemStats(&ms)
	return ms.HeapAlloc >> 20, ms.HeapSys >> 20, ms.HeapIdle >> 20, ms.HeapReleased >> 20
}

func zzLog(t *testing.T, label string) {
	a, s, i, r := zzMemMB()
	t.Logf("%-18s HeapAlloc=%5d MiB  HeapSys=%5d MiB  HeapIdle=%5d MiB  HeapReleased=%5d MiB", label, a, s, i, r)
}

// zzMemDir skips unless COHERE_MEM_TEST is set, keeping the default offline
// suite free of model-weight dependencies (mirrors the PROF_WAV gating used by
// the other zz_ diagnostics).
func zzMemDir(t *testing.T) string {
	if os.Getenv("COHERE_MEM_TEST") == "" {
		t.Skip("COHERE_MEM_TEST not set")
	}
	dir := os.Getenv("COHERE_MODEL_DIR")
	if dir == "" {
		dir = "/home/me/scratch/cohere-model"
	}
	return dir
}

// TestZZMemReport measures where Cohere memory goes: F32 weight widening,
// prepacked panel duplication, and the BF16 decode copies. Opt-in
// (COHERE_MEM_TEST=1).
func TestZZMemReport(t *testing.T) {
	dir := zzMemDir(t)
	zzLog(t, "baseline")
	m, err := Load(dir, true)
	if err != nil {
		t.Fatal(err)
	}
	zzLog(t, "after Load")
	m.EnableBF16Decode()
	zzLog(t, "after BF16")
	m.Close()
	runtime.GC()
	zzLog(t, "after Close+GC")
}

// TestZZTranscribeMem samples peak heap during a real Transcribe run to tell
// live activation memory from Go heap churn/idle. Opt-in (COHERE_MEM_TEST=1 and
// MEM_WAV=<path>).
func TestZZTranscribeMem(t *testing.T) {
	dir := zzMemDir(t)
	wav := os.Getenv("MEM_WAV")
	if wav == "" {
		t.Skip("MEM_WAV not set")
	}
	m, err := Load(dir, true)
	if err != nil {
		t.Fatal(err)
	}
	m.EnableBF16Decode()
	zzLog(t, "after Load+BF16")
	pcm, _, err := audio.WAV(wav)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("audio: %d samples (%.1fs)", len(pcm), float64(len(pcm))/16000)

	stop := make(chan struct{})
	var peakAlloc, peakSys uint64
	var wg sync.WaitGroup
	wg.Add(1)
	go func() {
		defer wg.Done()
		for {
			select {
			case <-stop:
				return
			default:
				var ms runtime.MemStats
				runtime.ReadMemStats(&ms)
				if ms.HeapAlloc > peakAlloc {
					peakAlloc = ms.HeapAlloc
				}
				if ms.HeapSys > peakSys {
					peakSys = ms.HeapSys
				}
				time.Sleep(100 * time.Millisecond)
			}
		}
	}()
	_, st, err := m.Transcribe(pcm, nil)
	close(stop)
	wg.Wait()
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("transcribed tokens=%d segments=%d", st.Tokens, st.Segments)
	t.Logf("PEAK during transcribe: HeapAlloc=%d MiB  HeapSys=%d MiB", peakAlloc>>20, peakSys>>20)
	zzLog(t, "after transcribe")
	m.Close()
	runtime.GC()
	zzLog(t, "after Close+GC")
}
