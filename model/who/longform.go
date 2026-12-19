package who

// Long-form diarization: recordings longer than one window are cut into
// pieces of the longest window's frames, each piece is diarized on its own,
// and the per-piece speaker lanes are joined across pieces by voice — the
// released trunk's columns pooled over the frames where a lane speaks alone,
// through the embedding sidecar, then average-linkage clustered at a cosine
// cut. This mirrors the reference runtime (desert-ant who) so a full-length
// recording comes out as one consistent speaker numbering.
//
// All parameters are the who.json sidecar's; the decision rule (mask alone over
// a threshold, no pooling) and the frame clock (centre = 0.005 + 0.01·f, so a
// stretch's bounds are 0.01·first .. 0.01·end) reduce to what the single-window
// path already did, so recordings that fit one piece are unchanged.

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"time"
)

const (
	whoNumQ         = 50    // model.queries: speaker query slots
	whoDim          = 256   // model.dim
	whoMinWinFrames = 6000  // 60 s window
	whoMaxWinFrames = 30000 // 300 s window; also the piece size

	// queries_30000 splits the encoder's frames into these chunks.
	whoChunk0 = 16380
	whoChunk1 = 13620

	// voice_3256 trunk.
	whoVoiceMelFrames  = 3256 // mel frames the voice graph reads per window
	whoVoicePerColumn  = 8    // mel frames per output column
	whoVoiceColumnsDim = 2560 // dims per column
	whoVoiceMargin     = 128  // window overlap, mel frames, a side
	whoVoiceMels       = 80   // voice filterbank bands

	// join.
	whoJoinCosine   = 0.65 // average-linkage cosine cut
	whoJoinMinSoloS = 1.0  // a lane needs this much solo speech to have a voice
)

// whoPiece is a half-open range of 10 ms frames.
type whoPiece struct{ first, end int }

func (p whoPiece) frames() int { return p.end - p.first }

// cutPieces lays pieces of at most window frames end to end, the last short.
func cutPieces(frames, window int) []whoPiece {
	if frames <= window {
		return []whoPiece{{0, frames}}
	}
	var out []whoPiece
	for s := 0; s < frames; s += window {
		e := s + window
		if e > frames {
			e = frames
		}
		out = append(out, whoPiece{s, e})
	}
	return out
}

// windowForFrames is the shortest traced window that holds frames.
func windowForFrames(frames int) int {
	if frames <= whoMinWinFrames {
		return whoMinWinFrames
	}
	return whoMaxWinFrames
}

// slicePieceMel copies one piece's mel frames out of the full-recording mel and
// pads up to winFrames by repeating the piece's last frame, as the fixed-shape
// graphs require.
func slicePieceMel(fullMel []float32, p whoPiece, winFrames int) []float32 {
	const mels = 23
	out := make([]float32, winFrames*mels)
	n := p.frames()
	copy(out[:n*mels], fullMel[p.first*mels:p.end*mels])
	if n < winFrames {
		last := fullMel[(p.end-1)*mels : p.end*mels]
		for t := n; t < winFrames; t++ {
			copy(out[t*mels:], last)
		}
	}
	return out
}

// pieceOut is one piece's decoder output plus the tensors the parity dump needs.
type pieceOut struct {
	presence, masks        []float32 // masks is [numQ·pieceFrames], chunks joined per query
	mel, memory, framesF32 []float32
}

// runPiece runs the encoder and query graphs for one piece at the chosen window
// and returns presence [numQ] and masks [numQ·pieceFrames]. For the 30000 window
// the encoder's frames are split into the two chunk inputs and the two mask
// outputs are rejoined per query.
func (m *model) runPiece(winFrames int, mel []float32, pieceFrames int) (pieceOut, error) {
	var out pieceOut
	encName, qName := "encoder_6000", "queries_6000"
	if winFrames == whoMaxWinFrames {
		encName, qName = "encoder_30000", "queries_30000"
	}
	encG, ok := m.Graph(encName)
	if !ok {
		return out, fmt.Errorf("who: no %s graph", encName)
	}
	tEnc := time.Now()
	encOut, err := encG.Run(map[string]*value{"mel": f32Value([]int{1, winFrames, 23}, mel)})
	whoLogPhase(encName+"-run", tEnc)
	if err != nil {
		return out, fmt.Errorf("who: encoder: %w", err)
	}
	framesV := encOut["frames"]
	framesF32, err := framesV.toF32()
	if err != nil {
		return out, err
	}
	qG, ok := m.Graph(qName)
	if !ok {
		return out, fmt.Errorf("who: no %s graph", qName)
	}
	inputs := map[string]*value{"memory": encOut["memory"]}
	if winFrames == whoMaxWinFrames {
		inputs["frames_0"] = f32Value([]int{1, whoChunk0, whoDim}, framesF32[:whoChunk0*whoDim])
		inputs["frames_1"] = f32Value([]int{1, whoChunk1, whoDim}, framesF32[whoChunk0*whoDim:])
	} else {
		inputs["frames_0"] = f32Value([]int{1, winFrames, whoDim}, framesF32)
	}
	tQ := time.Now()
	qOut, err := qG.Run(inputs)
	whoLogPhase(qName+"-run", tQ)
	if err != nil {
		return out, fmt.Errorf("who: queries: %w", err)
	}
	pres, err := qOut["presence"].toF32()
	if err != nil {
		return out, err
	}
	m0, err := qOut["masks_0"].toF32()
	if err != nil {
		return out, err
	}
	if winFrames == whoMaxWinFrames {
		m1, err := qOut["masks_1"].toF32()
		if err != nil {
			return out, err
		}
		out.masks = joinMaskChunks([][]float32{m0, m1}, []int{whoChunk0, whoChunk1}, pieceFrames)
	} else {
		out.masks = joinMaskChunks([][]float32{m0}, []int{winFrames}, pieceFrames)
	}
	out.presence = pres
	out.mel = mel
	out.memory, _ = encOut["memory"].toF32()
	out.framesF32 = framesF32

	// Parity dump (single-window recordings): identical files to the old path.
	if dir := os.Getenv("WHO_DUMP_DIR"); dir != "" {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return out, err
		}
		for _, d := range []struct {
			name string
			v    []float32
		}{
			{"mel_padded.f32", mel},
			{"memory.f32", out.memory},
			{"frames.f32", framesF32},
			{"presence.f32", pres},
			{"masks.f32", out.masks},
		} {
			if err := writeRawF32(filepath.Join(dir, d.name), d.v); err != nil {
				return out, err
			}
		}
	}
	return out, nil
}

// joinMaskChunks rejoins per-query mask chunk outputs into one [numQ·frames]
// matrix, dropping the padding beyond frames. chunk i's row for query q lands at
// out[q·frames+at .. +keep].
func joinMaskChunks(chunks [][]float32, sizes []int, frames int) []float32 {
	out := make([]float32, whoNumQ*frames)
	at := 0
	for i := range chunks {
		c := sizes[i]
		keep := c
		if at+keep > frames {
			keep = frames - at
		}
		if keep <= 0 {
			break
		}
		chunk := chunks[i]
		for q := 0; q < whoNumQ; q++ {
			copy(out[q*frames+at:q*frames+at+keep], chunk[q*c:q*c+keep])
		}
		at += c
	}
	return out
}

// whoLabelledTurn is one stretch of one lane's speech, in recording seconds,
// with the lane's provisional label.
type whoLabelledTurn struct {
	start, end float64
	label      int
}

// whoLane is one decided query of one piece: its turns on the recording clock
// and the frames where it speaks alone (for the voice join).
type whoLane struct {
	piece  int
	query  int
	turns  []whoLabelledTurn
	solo   []float32
	offset int // the piece's first frame
}

// decideLanes turns one piece's presence/masks into lanes: each query whose
// presence clears the threshold and that speaks at least one frame becomes a
// lane, with its speech runs as turns and a solo flag per frame (alone among the
// decided queries).
func decideLanes(pieceIdx int, p whoPiece, presence, masks []float32) []whoLane {
	pf := p.frames()
	var presentQ []int
	for q := 0; q < whoNumQ; q++ {
		if whoSigmoid(presence[q]) > whoPresenceThreshold {
			presentQ = append(presentQ, q)
		}
	}
	onRow := make([][]bool, whoNumQ)
	stretches := make([][][2]int, whoNumQ)
	var decidedQ []int
	for _, q := range presentQ {
		row := make([]bool, pf)
		for t := 0; t < pf; t++ {
			row[t] = whoSigmoid(masks[q*pf+t]) > whoMaskThreshold
		}
		onRow[q] = row
		inRun := false
		var start int
		for t := 0; t < pf; t++ {
			if row[t] && !inRun {
				inRun, start = true, t
			} else if !row[t] && inRun {
				inRun = false
				stretches[q] = append(stretches[q], [2]int{start, t})
			}
		}
		if inRun {
			stretches[q] = append(stretches[q], [2]int{start, pf})
		}
		if len(stretches[q]) > 0 {
			decidedQ = append(decidedQ, q)
		}
	}
	offsetS := float64(p.first) * whoStepS
	var lanes []whoLane
	for _, q := range decidedQ {
		row := onRow[q]
		solo := make([]float32, pf)
		for t := 0; t < pf; t++ {
			if !row[t] {
				continue
			}
			alone := true
			for _, q2 := range decidedQ {
				if q2 != q && onRow[q2][t] {
					alone = false
					break
				}
			}
			if alone {
				solo[t] = 1
			}
		}
		var turns []whoLabelledTurn
		for _, r := range stretches[q] {
			turns = append(turns, whoLabelledTurn{
				start: float64(r[0])*whoStepS + offsetS,
				end:   float64(r[1])*whoStepS + offsetS,
				label: pieceIdx*whoNumQ + q,
			})
		}
		lanes = append(lanes, whoLane{piece: pieceIdx, query: q, turns: turns, solo: solo, offset: p.first})
	}
	return lanes
}

// whoVoiceWindow is one read of the voice trunk: where it reads from and which
// of its output columns are kept.
type whoVoiceWindow struct{ start, keepLow, keepHigh, placeLow int }

// voiceWindows tiles melFrames into width-frame windows overlapping by margin a
// side, the first at the start and the last ending at the end.
func voiceWindows(melFrames, width, margin, perColumn int) []whoVoiceWindow {
	columns := melFrames / perColumn
	if melFrames <= width {
		return []whoVoiceWindow{{0, 0, columns, 0}}
	}
	var out []whoVoiceWindow
	kept, start := 0, 0
	for kept < columns {
		last := start+width >= melFrames
		if last {
			start = melFrames - width
		}
		var end int
		if last {
			end = columns
		} else {
			end = (start + width - margin) / perColumn
		}
		out = append(out, whoVoiceWindow{start, kept - start/perColumn, end - start/perColumn, kept})
		kept = end
		start += width - 2*margin
	}
	return out
}

// columnMask places a lane's solo frames onto the recording's columns: a column
// is the lane's when at least half its frames are solo.
func columnMask(solo []float32, offset, columns, perColumn int) []bool {
	out := make([]bool, columns)
	first := offset / perColumn
	if first < 0 {
		first = 0
	}
	last := (offset + len(solo) + perColumn - 1) / perColumn
	if last > columns {
		last = columns
	}
	for c := first; c < last; c++ {
		on := 0
		for f := 0; f < perColumn; f++ {
			t := c*perColumn + f - offset
			if t >= 0 && t < len(solo) && solo[t] > 0 {
				on++
			}
		}
		out[c] = 2*on >= perColumn
	}
	return out
}

// whoPool accumulates sum and sum-of-squares over a lane's solo columns.
type whoPool struct {
	sum, squares []float64
	count        int
}

func (p *whoPool) add(values []float32, offset int) {
	for c := range p.sum {
		x := float64(values[offset+c])
		p.sum[c] += x
		p.squares[c] += x * x
	}
	p.count++
}

// embedVoice turns a pool into a unit speaker embedding: mean and unbiased
// standard deviation per column, through the embedding layer, L2-normalised.
func (m *model) embedVoice(p *whoPool) ([]float32, bool) {
	if p.count < 2 {
		return nil, false
	}
	n := float64(p.count)
	cols := whoVoiceColumnsDim
	stats := make([]float32, 2*cols)
	for c := 0; c < cols; c++ {
		mean := p.sum[c] / n
		variance := (p.squares[c] - n*mean*mean) / (n - 1)
		if variance < 0 {
			variance = 0
		}
		stats[c] = float32(mean)
		stats[cols+c] = float32(math.Sqrt(variance))
	}
	res := make([]float32, whoDim)
	copy(res, m.embedB)
	in := 2 * cols
	for o := 0; o < whoDim; o++ {
		row := m.embedW[o*in : (o+1)*in]
		var acc float32
		for i := 0; i < in; i++ {
			acc += row[i] * stats[i]
		}
		res[o] += acc
	}
	var norm float64
	for _, v := range res {
		norm += float64(v) * float64(v)
	}
	norm = math.Sqrt(norm) + 1e-8
	for i := range res {
		res[i] = float32(float64(res[i]) / norm)
	}
	return res, true
}

func whoDot(a, b []float32) float64 {
	var s float64
	for i := range a {
		s += float64(a[i]) * float64(b[i])
	}
	return s
}

// averageLinkageCluster clusters unit vectors by average-linkage agglomeration
// on cosine distance, merging the closest pair while their mean pairwise
// distance stays under 1-cosine (Lance-Williams updates). Labels are numbered
// in order of first appearance.
func averageLinkageCluster(unit [][]float32, cosine float32) []int {
	n := len(unit)
	if n <= 1 {
		return make([]int, n)
	}
	threshold := 1.0 - float64(cosine)
	dist := make([]float64, n*n)
	for i := 0; i < n; i++ {
		for j := i + 1; j < n; j++ {
			d := 1 - whoDot(unit[i], unit[j])
			dist[i*n+j] = d
			dist[j*n+i] = d
		}
	}
	size := make([]int, n)
	alive := make([]bool, n)
	member := make([]int, n)
	for i := 0; i < n; i++ {
		size[i], alive[i], member[i] = 1, true, i
	}
	for {
		best := math.Inf(1)
		pa, pb := -1, -1
		for a := 0; a < n; a++ {
			if !alive[a] {
				continue
			}
			for b := a + 1; b < n; b++ {
				if alive[b] && dist[a*n+b] < best {
					best, pa, pb = dist[a*n+b], a, b
				}
			}
		}
		if pa < 0 || best >= threshold {
			break
		}
		sa, sb := float64(size[pa]), float64(size[pb])
		for c := 0; c < n; c++ {
			if !alive[c] || c == pa || c == pb {
				continue
			}
			merged := (sa*dist[pa*n+c] + sb*dist[pb*n+c]) / (sa + sb)
			dist[pa*n+c], dist[c*n+pa] = merged, merged
		}
		size[pa] += size[pb]
		alive[pb] = false
		for i := 0; i < n; i++ {
			if member[i] == pb {
				member[i] = pa
			}
		}
	}
	labels := make([]int, n)
	numbered := map[int]int{}
	next := 0
	for i := 0; i < n; i++ {
		if _, ok := numbered[member[i]]; !ok {
			numbered[member[i]] = next
			next++
		}
		labels[i] = numbered[member[i]]
	}
	return labels
}

// nearestVoiceless finds the voiced lane whose turns are temporally nearest
// turns: smallest gap (an overlap counting as no gap), most overlap breaking
// ties. Returns the lane index.
func nearestVoiceless(turns []whoLabelledTurn, lanes []whoLane, voiced []int) int {
	best := voiced[0]
	bestGap, bestOverlap := math.Inf(1), 0.0
	for _, cand := range voiced {
		gap, overlap := math.Inf(1), 0.0
		for _, a := range turns {
			for _, b := range lanes[cand].turns {
				shared := math.Min(a.end, b.end) - math.Max(a.start, b.start)
				if g := math.Max(0, -shared); g < gap {
					gap = g
				}
				overlap += math.Max(0, shared)
			}
		}
		if gap < bestGap || (gap == bestGap && overlap > bestOverlap) {
			best, bestGap, bestOverlap = cand, gap, overlap
		}
	}
	return best
}

// joinLanes assigns every lane a global speaker label via the voice join: pool
// each lane's trunk columns over its solo frames, embed, cluster, and fold
// voiceless lanes into the nearest voiced one.
func (m *model) joinLanes(lanes []whoLane, samples []float32, melFrames int) ([]int, error) {
	tVM := time.Now()
	voiceFE := newMelFrontend(m.voiceBank, whoVoiceMels)
	voiceMel := voiceFE.compute(samples) // [voiceFrames·80], recording-wide means
	whoLogPhase("join-voicemel", tVM)
	voiceFrames := melFrameCount(len(samples))

	perColumn := whoVoicePerColumn
	used := melFrames
	if voiceFrames < used {
		used = voiceFrames
	}
	used = used / perColumn * perColumn
	columns := used / perColumn
	minSoloFrames := whoJoinMinSoloS / whoStepS // runtime float, so the rounding below is not a constant conversion
	minimum := int(minSoloFrames + 0.5)

	colMasks := make([][]bool, len(lanes))
	pools := make([]*whoPool, len(lanes))
	for g := range lanes {
		soloCount := 0
		for _, s := range lanes[g].solo {
			soloCount += int(s)
		}
		if soloCount >= minimum {
			colMasks[g] = columnMask(lanes[g].solo, lanes[g].offset, columns, perColumn)
			pools[g] = &whoPool{sum: make([]float64, whoVoiceColumnsDim), squares: make([]float64, whoVoiceColumnsDim)}
		}
	}

	var needed []whoVoiceWindow
	for _, w := range voiceWindows(used, whoVoiceMelFrames, whoVoiceMargin, perColumn) {
		lo, hi := w.placeLow, w.placeLow+(w.keepHigh-w.keepLow)
		useful := false
		for g := range colMasks {
			if colMasks[g] == nil {
				continue
			}
			for c := lo; c < hi && c < len(colMasks[g]); c++ {
				if colMasks[g][c] {
					useful = true
					break
				}
			}
			if useful {
				break
			}
		}
		if useful {
			needed = append(needed, w)
		}
	}

	tVW := time.Now()
	if len(needed) > 0 {
		voiceG, ok := m.Graph("voice_3256")
		if !ok {
			return nil, fmt.Errorf("who: no voice_3256 graph")
		}
		width := whoVoiceMelFrames
		for _, w := range needed {
			in := make([]float32, width*whoVoiceMels)
			available := width
			if used-w.start < available {
				available = used - w.start
			}
			if available > 0 {
				copy(in[:available*whoVoiceMels], voiceMel[w.start*whoVoiceMels:(w.start+available)*whoVoiceMels])
			}
			vOut, err := voiceG.Run(map[string]*value{"mel": f32Value([]int{1, width, whoVoiceMels}, in)})
			if err != nil {
				return nil, fmt.Errorf("who: voice: %w", err)
			}
			colsV, err := vOut["columns"].toF32()
			if err != nil {
				return nil, err
			}
			for row := w.keepLow; row < w.keepHigh; row++ {
				col := w.placeLow + (row - w.keepLow)
				if col < 0 || col >= columns {
					continue
				}
				for g := range lanes {
					if colMasks[g] != nil && col < len(colMasks[g]) && colMasks[g][col] {
						pools[g].add(colsV, row*whoVoiceColumnsDim)
					}
				}
			}
		}
	}

	whoLogPhase(fmt.Sprintf("join-voicewin(%d)", len(needed)), tVW)

	var voices [][]float32
	var voiced []int
	for g := range lanes {
		if pools[g] != nil {
			if v, ok := m.embedVoice(pools[g]); ok {
				voices = append(voices, v)
				voiced = append(voiced, g)
			}
		}
	}

	clustered := averageLinkageCluster(voices, whoJoinCosine)
	labels := make([]int, len(lanes))
	for i := range labels {
		labels[i] = -1
	}
	for i, g := range voiced {
		labels[g] = clustered[i]
	}
	if len(voiced) > 0 {
		for g := range lanes {
			if labels[g] < 0 {
				labels[g] = labels[nearestVoiceless(lanes[g].turns, lanes, voiced)]
			}
		}
	} else {
		next := 0
		for g := range lanes {
			if labels[g] < 0 {
				labels[g] = next
				next++
			}
		}
	}
	return labels, nil
}

// linkerJoined merges same-label turns that touch (or overlap) into one, so a
// turn cut at a piece edge reads as a single turn.
func linkerJoined(turns []whoLabelledTurn) []whoLabelledTurn {
	sorted := make([]whoLabelledTurn, len(turns))
	copy(sorted, turns)
	sort.Slice(sorted, func(i, j int) bool {
		if sorted[i].label != sorted[j].label {
			return sorted[i].label < sorted[j].label
		}
		return sorted[i].start < sorted[j].start
	})
	var out []whoLabelledTurn
	for _, t := range sorted {
		if n := len(out); n > 0 && out[n-1].label == t.label && t.start <= out[n-1].end+1e-6 {
			if t.end > out[n-1].end {
				out[n-1].end = t.end
			}
		} else {
			out = append(out, t)
		}
	}
	return out
}

// renumberFirstAppearance numbers speakers by when each is first heard.
func renumberFirstAppearance(turns []whoLabelledTurn) []Turn {
	ordered := make([]whoLabelledTurn, len(turns))
	copy(ordered, turns)
	sort.Slice(ordered, func(i, j int) bool {
		if ordered[i].start != ordered[j].start {
			return ordered[i].start < ordered[j].start
		}
		return ordered[i].label < ordered[j].label
	})
	numbered := map[int]int{}
	var out []Turn
	for _, t := range ordered {
		id, ok := numbered[t.label]
		if !ok {
			id = len(numbered)
			numbered[t.label] = id
		}
		out = append(out, Turn{Speaker: id, Start: t.start, End: t.end})
	}
	return out
}
