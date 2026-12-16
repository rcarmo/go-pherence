//go:build !linux || !arm64

package simd

import "runtime"

// pinWorker is a no-op off linux/arm64: core pinning exists for the
// big.LITTLE scheduling pathology on the CIX P1 and other asymmetric arm64
// SoCs; elsewhere the default OS scheduler is left alone.
func pinWorker(int) {}

// maxParallelWorkers mirrors GOMAXPROCS where there is no big-core topology
// to cap against.
func maxParallelWorkers() int { return runtime.GOMAXPROCS(0) }

// PinToPerformanceCores is a no-op off linux/arm64 (see the linux/arm64
// implementation for why process-level big-core pinning matters there).
func PinToPerformanceCores() (int, bool) { return 0, false }
