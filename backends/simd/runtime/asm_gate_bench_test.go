//go:build arm64

package simd

import "testing"

// BenchmarkArm64AsmGateAudit measures the same kernels with their runtime gate
// enabled and disabled. It exists to document that arm64 ASIMD assembly is
// gated and faster than the scalar fallback; it is not part of normal tests.
// See docs/validation/arm64-asm-cpu-gate-audit-20261220.md.
func BenchmarkArm64AsmGateAudit(b *testing.B) {
	benchGate := func(name string, gate *bool, enabled bool, bytes int64, fn func()) {
		old := *gate
		*gate = enabled
		b.Run(name, func(b *testing.B) {
			b.SetBytes(bytes)
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				fn()
			}
		})
		*gate = old
	}
	const n = 1 << 20
	a, bb, dst := make([]float32, n), make([]float32, n), make([]float32, n)
	for i := range a {
		a[i] = float32(i%17)*0.001 - 0.5
		bb[i] = float32(i%13)*0.002 - 0.4
	}
	benchGate("vecadd", &HasVecAsm, true, int64(n*12), func() { VecAdd(dst, a, bb) })
	benchGate("vecadd_scalar", &HasVecAsm, false, int64(n*12), func() { VecAdd(dst, a, bb) })

	const dotN = 4096
	x, y := a[:dotN], bb[:dotN]
	var dot float32
	benchGate("sdot", &HasDotAsm, true, int64(dotN*8), func() { dot = Sdot(x, y) })
	benchGate("sdot_scalar", &HasDotAsm, false, int64(dotN*8), func() { dot = Sdot(x, y) })
	_ = dot

	const m, nn, k = 126, 1280, 1280
	cm, am, wm := make([]float32, m*nn), make([]float32, m*k), make([]float32, nn*k)
	for i := range am {
		am[i] = float32(i%11) * 0.001
	}
	for i := range wm {
		wm[i] = float32(i%7) * 0.002
	}
	bytes := int64((m*k + nn*k + m*nn) * 4)
	benchGate("sgemm", &HasSgemmAsm, true, bytes, func() {
		SgemmNTTo(cm, am, wm, m, nn, k, 1, k, k, nn)
	})
	benchGate("sgemm_scalar", &HasSgemmAsm, false, bytes, func() {
		SgemmNTTo(cm, am, wm, m, nn, k, 1, k, k, nn)
	})

	w := make([]uint16, n)
	for i := range w {
		w[i] = uint16(i & 0xffff)
	}
	f := make([]float32, n)
	benchGate("bf16_widen", &HasVecAsm, true, int64(n*6), func() { BF16WidenToF32(f, w) })
	benchGate("bf16_widen_scalar", &HasVecAsm, false, int64(n*6), func() { BF16WidenToF32(f, w) })

	const expN = 4096
	src := a[:expN]
	benchGate("exp", &HasVecAsm, true, int64(expN*8), func() { expF32To(dst[:expN], src) })
	benchGate("exp_scalar", &HasVecAsm, false, int64(expN*8), func() { expF32To(dst[:expN], src) })
}
