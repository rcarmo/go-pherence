package simd

import "testing"

func TestRuntimeCapabilities(t *testing.T) {
	c := RuntimeCapabilities()
	if c.Arch == "" {
		t.Fatal("empty architecture")
	}
	if HasSgemmAsm != c.HasSGEMM {
		t.Fatalf("HasSgemmAsm=%v, RuntimeCapabilities.HasSGEMM=%v", HasSgemmAsm, c.HasSGEMM)
	}
	if HasVecAsm != c.HasVec {
		t.Fatalf("HasVecAsm=%v, RuntimeCapabilities.HasVec=%v", HasVecAsm, c.HasVec)
	}
	if HasDotAsm != c.HasDot {
		t.Fatalf("HasDotAsm=%v, RuntimeCapabilities.HasDot=%v", HasDotAsm, c.HasDot)
	}
	wantRoPE := hasRoPEAsm && c.HasVec
	if c.Arch == "riscv64" {
		wantRoPE = c.HasRVV
	}
	if c.HasRoPE != wantRoPE {
		t.Fatalf("HasRoPE=%v want %v arch=%s hasRoPEAsm=%v HasVec=%v HasRVV=%v", c.HasRoPE, wantRoPE, c.Arch, hasRoPEAsm, c.HasVec, c.HasRVV)
	}
	if c.HasActivation != (hasActivationAsm && c.HasVec) {
		t.Fatalf("HasActivation=%v, hasActivationAsm=%v HasVec=%v", c.HasActivation, hasActivationAsm, c.HasVec)
	}
	if c.HasActivation {
		t.Fatal("activation asm capability unexpectedly enabled before AVX2/NEON kernels land")
	}
	t.Logf("SIMD capabilities: arch=%s avx2=%v fma=%v f16c=%v neon=%v sve2=%v i8mm=%v asimddp=%v rvv=%v vec=%v dot=%v sgemm=%v bf16=%v pack=%v rope=%v activation=%v",
		c.Arch, c.HasAVX2, c.HasFMA, c.HasF16C, c.HasNEON, c.HasSVE2, c.HasI8MM, c.HasASIMDDP, c.HasRVV, c.HasVec, c.HasDot, c.HasSGEMM, c.HasBF16, c.HasPack, c.HasRoPE, c.HasActivation)
}

func TestSdotLengthMismatch(t *testing.T) {
	x := []float32{1, 2, 3, 4}
	y := []float32{10, 20}
	got := Sdot(x, y)
	want := float32(50)
	if got != want {
		t.Fatalf("Sdot length mismatch=%v want %v", got, want)
	}
}
