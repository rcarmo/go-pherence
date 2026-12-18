package who

import (
	"os"
	"runtime/pprof"
	"strconv"
	"testing"
	"time"

	"github.com/rcarmo/go-pherence/loader/audio"
)

// TestZZProfile times each stage of the Diarize pipeline (mel, encoder graph,
// queries graph) on a real WAV and optionally writes a CPU profile. Gated on
// WHO_NATIVE_DIR and WHO_WAV; WHO_CPUPROF writes the pprof path.
func TestZZProfile(t *testing.T) {
	dir := os.Getenv("WHO_NATIVE_DIR")
	wav := os.Getenv("WHO_WAV")
	if dir == "" || wav == "" {
		t.Skip("set WHO_NATIVE_DIR and WHO_WAV to run")
	}
	start := time.Now()
	m, err := Load(dir)
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	t.Logf("load: %v", time.Since(start))

	samples, rate, err := audio.WAV(wav)
	if err != nil {
		t.Fatalf("wav: %v", err)
	}
	if rate != 16000 {
		t.Fatalf("want 16 kHz, got %d", rate)
	}
	t.Logf("samples: %d (%.2f s)", len(samples), float64(len(samples))/16000)

	// Repeat so per-stage timings are stable and pprof has samples.
	reps := 5
	if v := os.Getenv("WHO_REPS"); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n > 0 {
			reps = n
		}
	}

	var cpu *os.File
	if p := os.Getenv("WHO_CPUPROF"); p != "" {
		cpu, err = os.Create(p)
		if err != nil {
			t.Fatalf("cpuprof: %v", err)
		}
		defer cpu.Close()
		if err := pprof.StartCPUProfile(cpu); err != nil {
			t.Fatalf("start: %v", err)
		}
		defer pprof.StopCPUProfile()
	}

	var melTime, encTime, qTime, totTime time.Duration
	for i := 0; i < reps; i++ {
		t0 := time.Now()
		frames := melFrameCount(len(samples))
		const winFrames = 6000
		encFE := newMelFrontend(m.melBank, 23)
		encMel := encFE.compute(samples)
		padded := make([]float32, winFrames*23)
		copy(padded, encMel)
		if frames < winFrames {
			last := encMel[(frames-1)*23 : frames*23]
			for tt := frames; tt < winFrames; tt++ {
				copy(padded[tt*23:], last)
			}
		}
		t1 := time.Now()
		encG, _ := m.Graph("encoder_6000")
		encOut, err := encG.Run(map[string]*value{"mel": f32Value([]int{1, winFrames, 23}, padded)})
		if err != nil {
			t.Fatalf("encoder: %v", err)
		}
		t2 := time.Now()
		qG, _ := m.Graph("queries_6000")
		_, err = qG.Run(map[string]*value{"memory": encOut["memory"], "frames_0": encOut["frames"]})
		if err != nil {
			t.Fatalf("queries: %v", err)
		}
		t3 := time.Now()
		melTime += t1.Sub(t0)
		encTime += t2.Sub(t1)
		qTime += t3.Sub(t2)
		totTime += t3.Sub(t0)
	}
	n := float64(reps)
	t.Logf("AVG over %d reps:", reps)
	t.Logf("  mel+pad : %8.1f ms", float64(melTime.Microseconds())/1000/n)
	t.Logf("  encoder : %8.1f ms", float64(encTime.Microseconds())/1000/n)
	t.Logf("  queries : %8.1f ms", float64(qTime.Microseconds())/1000/n)
	t.Logf("  graphs  : %8.1f ms", float64((encTime+qTime).Microseconds())/1000/n)
	t.Logf("  total   : %8.1f ms", float64(totTime.Microseconds())/1000/n)
}
