package simd

// SiLUFinishTo completes a SiLU activation in place: given exp holding
// exp(-x) for the original values x now stored in dst, it computes
// dst[i] = dst[i] / (1 + exp[i]). FADD and FDIV are IEEE 754 correctly
// rounded, so the vector kernel is bit-identical to the scalar loop
// d[i] = d[i] / (1 + exp[i]) (verified by TestSiLUFinishToBitwise).
//
// It returns false when len(dst) != len(exp) or no kernel is available, so
// the caller keeps its scalar path. dst and exp must be distinct buffers
// only in the sense that exp is read-only; dst is written in place.
func SiLUFinishTo(dst, exp []float32) bool {
	if len(dst) != len(exp) {
		return false
	}
	if len(dst) == 0 {
		return true
	}
	if !HasDivOnePlusAsm {
		return false
	}
	divOnePlusAsm(dst, exp, len(dst))
	return true
}
