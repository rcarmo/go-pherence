//go:build arm64

package simd

const HasDivOnePlusAsm = true

//go:noescape
func divOnePlusAsm(dst, exp []float32, n int)
