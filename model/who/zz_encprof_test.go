package who

// Scratch: profile ONLY the encoder_6000 graph. mel is computed once outside
// the profiled loop so the profile is pure encoder.
//   WHO_NATIVE_DIR=... WHO_WAV=... WHO_ENCPROF=/tmp/enc.prof WHO_REPS=8 \
//     go test ./model/who/ -run TestZZEncProfile -count=1

import (
	"os"
	"runtime/pprof"
	"strconv"
	"testing"
	"time"

	"github.com/rcarmo/go-pherence/loader/audio"
)

func TestZZEncProfile(t *testing.T) {
	dir := os.Getenv("WHO_NATIVE_DIR")
	wav := os.Getenv("WHO_WAV")
	if dir == "" || wav == "" {
		t.Skip("set WHO_NATIVE_DIR and WHO_WAV")
	}
	m, err := Load(dir)
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	samples, rate, err := audio.WAV(wav)
	if err != nil {
		t.Fatalf("wav: %v", err)
	}
	if rate != 16000 {
		t.Fatalf("want 16 kHz, got %d", rate)
	}
	const winFrames = 6000
	fe := newMelFrontend(m.melBank, 23)
	encMel := fe.compute(samples)
	frames := melFrameCount(len(samples))
	padded := make([]float32, winFrames*23)
	copy(padded, encMel)
	if frames < winFrames {
		last := encMel[(frames-1)*23 : frames*23]
		for tt := frames; tt < winFrames; tt++ {
			copy(padded[tt*23:], last)
		}
	}
	encG, ok := m.Graph("encoder_6000")
	if !ok {
		t.Skip("encoder_6000 absent")
	}
	reps := 8
	if v := os.Getenv("WHO_REPS"); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n > 0 {
			reps = n
		}
	}
	var cpu *os.File
	if p := os.Getenv("WHO_ENCPROF"); p != "" {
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
	in := func() map[string]*value {
		return map[string]*value{"mel": f32Value([]int{1, winFrames, 23}, padded)}
	}
	encG.Run(in()) // warm (lazy init / packing)
	start := time.Now()
	for i := 0; i < reps; i++ {
		encG.Run(in())
	}
	t.Logf("encoder avg over %d reps: %.1f ms", reps, float64(time.Since(start).Microseconds())/1000/float64(reps))
}
