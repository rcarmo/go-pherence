//go:build arm64

package cohereasrv2

// applyRoPEInPlaceT_NEON rotates x in place using the precomputed table.
// This version unrolls the loop for better performance on arm64.
func applyRoPEInPlaceT_NEON(x, table []float32, pos, dim int) {
	half := dim / 2
	if (pos+1)*half*2 > len(table) {
		applyRoPEInPlace(x, pos, dim)
		return
	}
	
	base := pos * half * 2
	
	// Unroll by 4 for better instruction-level parallelism
	j := 0
	for ; j+4 <= half; j += 4 {
		c0 := table[base+j*2]
		s0 := table[base+j*2+1]
		c1 := table[base+(j+1)*2]
		s1 := table[base+(j+1)*2+1]
		c2 := table[base+(j+2)*2]
		s2 := table[base+(j+2)*2+1]
		c3 := table[base+(j+3)*2]
		s3 := table[base+(j+3)*2+1]
		
		a0 := x[j]
		b0 := x[j+half]
		a1 := x[j+1]
		b1 := x[j+1+half]
		a2 := x[j+2]
		b2 := x[j+2+half]
		a3 := x[j+3]
		b3 := x[j+3+half]
		
		x[j] = a0*c0 - b0*s0
		x[j+half] = a0*s0 + b0*c0
		x[j+1] = a1*c1 - b1*s1
		x[j+1+half] = a1*s1 + b1*c1
		x[j+2] = a2*c2 - b2*s2
		x[j+2+half] = a2*s2 + b2*c2
		x[j+3] = a3*c3 - b3*s3
		x[j+3+half] = a3*s3 + b3*c3
	}
	
	// Handle remainder
	for ; j < half; j++ {
		c := table[base+j*2]
		s := table[base+j*2+1]
		a := x[j]
		b := x[j+half]
		x[j] = a*c - b*s
		x[j+half] = a*s + b*c
	}
}