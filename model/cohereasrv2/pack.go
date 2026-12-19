package cohereasrv2

import (
	"fmt"

	simd "github.com/rcarmo/go-pherence/backends/simd/runtime"
)

// packOne packs the full 16-column panels of a contiguous row-major
// [rows, cols] NT weight matrix for simd.SgemmNTPrepackedParallelTo.
// Matrices narrower than the kernel's 256-column threshold are left unpacked
// (nil result); gemmRowsP then routes them through the generic path.
func packOne(w []float32, rows, cols int) ([]float32, error) {
	if rows < 256 || cols < 256 {
		return nil, nil
	}
	packed, err := simd.PackSgemmNTWeights(w, rows, cols, cols)
	if err != nil {
		return nil, fmt.Errorf("cohereasrv2: pack %dx%d weight: %w", rows, cols, err)
	}
	return packed, nil
}

// packExecutionWeights pre-packs every weight matrix that participates in a
// batch>=64 GEMM — the encoder stack, the encoder bridge, the cross-attention
// key/value projections, the CTC head and the alignment head — so encoding
// dispatches to the packed parallel GEBP kernel instead of the blocked-FMA
// path. Decoder-only weights (used at batch < 64 during autoregressive decode)
// and sub-threshold matrices such as the 2-row boundary classifier are
// deliberately left unpacked.
//
// Packing is a load-time cost paid once; the packed buffers are read-only
// afterwards. When the runtime has no SGEMM assembly the step is a no-op and
// gemmRowsP keeps using the generic kernels.
func packExecutionWeights(m *Model) error {
	if !simd.HasSgemmAsm {
		return nil
	}
	var err error
	// The encoder stack's GEMM weights are BF16 mmap views materialized per call
	// (gemmRowsPBf16), so they are deliberately NOT prepacked here. Only the F32
	// weights that run at batch>=64 still get load-time panels: the bridge,
	// cross-attention K/V, the pre-encode output/conv heads and the timing heads.
	if m.bridgeP, err = packOne(m.bridge, DecHidden, m.encH); err != nil {
		return err
	}
	for i := range m.dec {
		l := &m.dec[i]
		if l.crossKP, err = packOne(l.crossKW, DecHidden, DecHidden); err != nil {
			return err
		}
		if l.crossVP, err = packOne(l.crossVW, DecHidden, DecHidden); err != nil {
			return err
		}
	}
	if m.pre.outP, err = packOne(m.pre.outW, m.encH, 4096); err != nil {
		return err
	}
	if m.pre.conv3P, err = packOne(m.pre.conv3W, WordWidth, WordWidth); err != nil {
		return err
	}
	if m.pre.conv6P, err = packOne(m.pre.conv6W, WordWidth, WordWidth); err != nil {
		return err
	}
	if tw := m.timing; tw != nil {
		if tw.ctcP, err = packOne(tw.ctcW, BlankID+1, m.encH); err != nil {
			return err
		}
		if tw.encWP, err = packOne(tw.encW, WordWidth, m.encH); err != nil {
			return err
		}
		if tw.melP, err = packOne(tw.melW, WordWidth, MelBands*5); err != nil {
			return err
		}
		for bi := range tw.blocks {
			if tw.blocks[bi].convP, err = packOne(tw.blocks[bi].convW, WordWidth, WordWidth*5); err != nil {
				return err
			}
			if tw.blocks[bi].pwP, err = packOne(tw.blocks[bi].pwW, WordWidth, WordWidth); err != nil {
				return err
			}
		}
	}
	return nil
}
