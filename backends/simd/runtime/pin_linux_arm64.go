//go:build linux && arm64

package simd

import (
	"os"
	"runtime"
	"strconv"
	"strings"
	"sync"

	"golang.org/x/sys/unix"
)

// Big-core topology detection and worker-cap support.
//
// This SoC (CIX P1) is big.LITTLE: 8× Cortex-A720 performance cores plus
// 4× Cortex-A520 efficiency cores at ~27% of the big cores' capacity. Every
// parallel kernel here synchronizes workers with a WaitGroup barrier, so the
// slowest worker sets the latency: letting the OS place a worker on a little
// core collapses throughput. Measured on the Cohere decode shapes:
//
//	GEMV 1024×1024:  6.2 GB/s at GOMAXPROCS=12 unpinned
//	                 29.1 GB/s with 4 workers (all big cores)
//	end-to-end decode (35 tok): 1594 ms at gp=12, 652 ms at gp=8
//
// maxParallelWorkers caps barrier-synchronized worker pools at the number of
// performance cores. Topology is detected at init from
// /sys/devices/system/cpu/cpuN/cpu_capacity (cores with capacity ≥ 75% of the
// maximum are "big"); machines without capacity sysfs entries fall back to
// treating every CPU as a performance core.
//
// IMPORTANT — do NOT call pinWorker from short-lived per-call worker
// goroutines: runtime.LockOSThread on a goroutine that exits forces the Go
// runtime to create/destroy an OS thread each time (clone + stack setup,
// ~100-150µs per worker per call). Measured: per-call pinning made the
// 1024×1024 GEMV 4.5× SLOWER (144µs → 652µs/call at 4 workers) — the churn
// dominates small calls. pinWorker is therefore only for long-lived pool
// workers (pinned once at pool start, e.g. GEMMPool.worker). Per-call kernels
// get the cap alone; real per-call pinning requires a persistent pinned
// worker pool (backlog).
var (
	bigCoresOnce sync.Once
	bigCores     []int
)

func initBigCores() {
	type capEntry struct{ cpu, cap int }
	maxCap := 0
	var entries []capEntry
	for cpu := 0; cpu < 256; cpu++ {
		data, err := os.ReadFile("/sys/devices/system/cpu/cpu" + strconv.Itoa(cpu) + "/cpu_capacity")
		if err != nil {
			continue
		}
		c, err := strconv.Atoi(strings.TrimSpace(string(data)))
		if err != nil || c <= 0 {
			continue
		}
		entries = append(entries, capEntry{cpu, c})
		if c > maxCap {
			maxCap = c
		}
	}
	if len(entries) == 0 {
		// No topology information: every CPU is a performance core.
		for cpu := 0; cpu < runtime.NumCPU(); cpu++ {
			bigCores = append(bigCores, cpu)
		}
		return
	}
	threshold := maxCap * 3 / 4
	for _, e := range entries {
		if e.cap >= threshold {
			bigCores = append(bigCores, e.cpu)
		}
	}
}

// pinWorker pins the calling goroutine's OS thread to one performance core
// (worker idx maps to bigCores[idx % len(bigCores)]).
//
// ONLY call this from long-lived goroutines (persistent pool workers), never
// from short-lived per-call worker goroutines — see the M-churn warning above.
// The thread keeps its LockOSThread binding for the goroutine's lifetime; on
// exit the affinity is restored to the full big-core mask so the thread, when
// returned to the runtime pool, is never stranded on a little core.
func pinWorker(idx int) {
	bigCoresOnce.Do(initBigCores)
	if len(bigCores) == 0 {
		return
	}
	runtime.LockOSThread()
	var one unix.CPUSet
	one.Set(bigCores[idx%len(bigCores)])
	_ = unix.SchedSetaffinity(0, &one)
	defer func() {
		var full unix.CPUSet
		for _, c := range bigCores {
			full.Set(c)
		}
		_ = unix.SchedSetaffinity(0, &full)
	}()
}

// maxParallelWorkers is the recommended cap for barrier-synchronized worker
// pools: one worker per performance core, and never more than GOMAXPROCS.
func maxParallelWorkers() int {
	bigCoresOnce.Do(initBigCores)
	n := runtime.GOMAXPROCS(0)
	if len(bigCores) > 0 && len(bigCores) < n {
		n = len(bigCores)
	}
	return n
}

// PinToPerformanceCores restricts the whole process to the performance cores
// of a big.LITTLE SoC and caps GOMAXPROCS to that count. It is the effective
// form of core pinning for barrier-synchronized kernels: process-level
// affinity makes every runtime thread (workers, GC, sysmon) inherit a
// big-core mask, so the OS can never place a barrier participant on a little
// core — which per-worker pinning cannot guarantee (caps alone still let the
// energy-aware scheduler spread workers) and per-call LockOSThread pinning
// cannot afford (M-churn, see above).
//
// Call it once at program start, before spawning workers. It is a no-op on
// uniform-topology machines, when cpu_capacity sysfs entries are missing,
// and off linux/arm64. Returns the number of performance cores pinned, and
// whether pinning was applied.
func PinToPerformanceCores() (int, bool) {
	bigCoresOnce.Do(initBigCores)
	if len(bigCores) == 0 || len(bigCores) >= runtime.NumCPU() {
		return 0, false
	}
	var mask unix.CPUSet
	for _, c := range bigCores {
		mask.Set(c)
	}
	if err := unix.SchedSetaffinity(0, &mask); err != nil {
		return 0, false
	}
	if g := runtime.GOMAXPROCS(0); g > len(bigCores) {
		runtime.GOMAXPROCS(len(bigCores))
	}
	return len(bigCores), true
}
