//go:build linux && amd64

package simd

import (
	"math"
	"syscall"
	"testing"
	"unsafe"

	"github.com/rcarmo/go-pherence/half"
)

// Guard both ends of input/output storage. This checks vector and scalar
// overreads/overwrites for bounded rows/columns, not every address alignment.
func TestGemvBF16EightRowGuardPages(t *testing.T) {
	if !HasVecAsm {
		t.Skip("AVX2/FMA unavailable")
	}
	page := syscall.Getpagesize()
	alloc := func() []byte {
		mem, err := syscall.Mmap(-1, 0, 3*page, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_ANON|syscall.MAP_PRIVATE)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := syscall.Munmap(mem); err != nil {
				t.Error(err)
			}
		})
		for _, guard := range [][]byte{mem[:page], mem[2*page:]} {
			if err := syscall.Mprotect(guard, syscall.PROT_NONE); err != nil {
				t.Fatal(err)
			}
		}
		return mem
	}
	wm, xm, om := alloc(), alloc(), alloc()
	for rows := 1; rows <= 17; rows++ {
		for _, cols := range []int{1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 119} {
			for _, end := range []bool{false, true} {
				start := func(bytes int) int {
					if end {
						return 2*page - bytes
					}
					return page
				}
				w := unsafe.Slice((*uint16)(unsafe.Pointer(&wm[start(2*rows*cols)])), rows*cols)
				x := unsafe.Slice((*float32)(unsafe.Pointer(&xm[start(4*cols)])), cols)
				out := unsafe.Slice((*float32)(unsafe.Pointer(&om[start(4*rows)])), rows)
				for i := range w {
					w[i] = half.F32ToBF16(float32(math.Cos(float64(i) * .19)))
				}
				for i := range x {
					x[i] = float32(math.Sin(float64(i+1) * .37))
				}
				if !GemvRowsBF16(out, x, w, rows, cols) {
					t.Fatal("valid guarded shape rejected")
				}
				for r, got := range out {
					var want, sumAbs float64
					for k, xv := range x {
						p := float64(half.BF16ToF32(w[r*cols+k])) * float64(xv)
						want += p
						sumAbs += math.Abs(p)
					}
					tol := 1e-6 + (float64(cols)/8+4)*math.Ldexp(1, -24)*sumAbs
					if math.IsNaN(float64(got)) || math.IsInf(float64(got), 0) || math.Abs(float64(got)-want) > tol {
						t.Fatalf("rows=%d cols=%d end=%t row=%d got=%g want=%g", rows, cols, end, r, got, want)
					}
				}
			}
		}
	}
}
