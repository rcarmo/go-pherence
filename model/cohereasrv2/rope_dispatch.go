package cohereasrv2

// applyRoPEInPlaceTDispatch rotates x in place using the precomputed table.
// On arm64, this uses an optimized unrolled version; otherwise it falls back
// to the standard scalar implementation.
func applyRoPEInPlaceTDispatch(x, table []float32, pos, dim int) {
	if useROPENEON {
		applyRoPEInPlaceT_NEON(x, table, pos, dim)
	} else {
		applyRoPEInPlaceT(x, table, pos, dim)
	}
}