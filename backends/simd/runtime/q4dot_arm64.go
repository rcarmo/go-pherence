//go:build arm64

package simd

const HasDotU4F32SIMD = true

//go:noescape
func dotU4F32LowAndSumAsm(q []byte, x []float32) (dot float32, sum float32)

//go:noescape
func dotU4F32HighAndSumAsm(q []byte, x []float32) (dot float32, sum float32)



func dotU4F32LowAndSum(q []byte, x []float32) (float32, float32) {
	if len(q)%8 != 0 {
		return dotU4F32LowAndSumScalar(q, x)
	}
	return dotU4F32LowAndSumAsm(q, x)
}

func dotU4F32HighAndSum(q []byte, x []float32) (float32, float32) {
	if len(q)%8 != 0 {
		return dotU4F32HighAndSumScalar(q, x)
	}
	return dotU4F32HighAndSumAsm(q, x)
}

func dotU4F32LowAndSumx4(q []byte, x []float32, stride int) (float32, float32, float32, float32, float32, float32, float32, float32) {
	// NOTE: x4 variants use scalar fallback for now. Full NEON implementation deferred.
	return dotU4F32LowAndSumx4Scalar(q, x, stride)
}

func dotU4F32HighAndSumx4(q []byte, x []float32, stride int) (float32, float32, float32, float32, float32, float32, float32, float32) {
	// NOTE: x4 variants use scalar fallback for now. Full NEON implementation deferred.
	return dotU4F32HighAndSumx4Scalar(q, x, stride)
}