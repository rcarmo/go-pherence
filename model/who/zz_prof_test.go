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

// TestZZGraphWidth analyzes each Who graph's dependency structure: it computes
// every node's level (longest path from a graph input/constant) and reports the
// level count and per-level node counts. A graph with many nodes spread over
// few levels (high width) has headroom for graph-level (node) parallelism; a
// narrow deep chain does not.
func TestZZGraphWidth(t *testing.T) {
	dir := os.Getenv("WHO_NATIVE_DIR")
	if dir == "" {
		t.Skip("set WHO_NATIVE_DIR to run")
	}
	m, err := Load(dir)
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	for _, gname := range []string{"encoder_6000", "queries_6000"} {
		g, ok := m.Graph(gname)
		if !ok {
			t.Logf("%s: absent", gname)
			continue
		}
		producedBy := make(map[string]int, len(g.Nodes))
		for i, n := range g.Nodes {
			for _, o := range n.Outputs {
				producedBy[o] = i
			}
		}
		inputSet := make(map[string]bool, len(g.Inputs))
		for _, in := range g.Inputs {
			inputSet[in.Name] = true
		}
		order, err := g.topoSort()
		if err != nil {
			t.Fatalf("%s topoSort: %v", gname, err)
		}
		level := make([]int, len(g.Nodes))
		for _, i := range order {
			maxIn := -1
			for _, in := range g.Nodes[i].Inputs {
				if in == "" || inputSet[in] {
					continue
				}
				if _, isInit := g.tensors[in]; isInit {
					continue
				}
				if pi, ok := producedBy[in]; ok && level[pi] > maxIn {
					maxIn = level[pi]
				}
			}
			level[i] = maxIn + 1
		}
		hist := make(map[int]int)
		maxLevel := 0
		for _, l := range level {
			hist[l]++
			if l > maxLevel {
				maxLevel = l
			}
		}
		maxWidth, numLevels, sumWidth := 0, 0, 0
		for l := 0; l <= maxLevel; l++ {
			if hist[l] > 0 {
				numLevels++
				sumWidth += hist[l]
				if hist[l] > maxWidth {
					maxWidth = hist[l]
				}
			}
		}
		t.Logf("%s: %d nodes, %d levels, max width %d, avg width %.2f",
			gname, len(g.Nodes), numLevels, maxWidth, float64(sumWidth)/float64(numLevels))
	}
}
