package cohereasrv2

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"unicode"
)

// alignBPE is the alignment tokenizer's ranked BPE: a vocab of strings and
// merge pairs with ranks. Merges are stored as rank+1 so zero means absent,
// mirroring the reference table exactly.
type alignBPE struct {
	toID  map[string]int
	pairs map[[2]int]bpeMerge
}

type bpeMerge struct {
	id, rank int // rank stored as rank+1; 0 = absent
}

func loadAlignBPE(path string) (*alignBPE, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("cohereasrv2: read alignment tokenizer: %w", err)
	}
	var raw struct {
		Model struct {
			Vocab  map[string]int `json:"vocab"`
			Merges [][]string     `json:"merges"`
		} `json:"model"`
	}
	if err := json.Unmarshal(data, &raw); err != nil {
		return nil, fmt.Errorf("cohereasrv2: decode alignment tokenizer: %w", err)
	}
	b := &alignBPE{toID: make(map[string]int, len(raw.Model.Vocab))}
	for word, id := range raw.Model.Vocab {
		if id > BlankID {
			return nil, fmt.Errorf("cohereasrv2: alignment vocab id %d exceeds blank", id)
		}
		if _, dup := b.toID[word]; dup {
			return nil, fmt.Errorf("cohereasrv2: duplicate alignment token %q", word)
		}
		b.toID[word] = id
	}
	// Track assigned ids to reject duplicates the way the reference does.
	seen := make(map[int]bool, len(raw.Model.Vocab))
	for _, id := range b.toID {
		if seen[id] {
			return nil, fmt.Errorf("cohereasrv2: duplicate alignment id %d", id)
		}
		seen[id] = true
	}
	b.pairs = make(map[[2]int]bpeMerge, len(raw.Model.Merges))
	for rank, m := range raw.Model.Merges {
		if len(m) != 2 {
			return nil, fmt.Errorf("cohereasrv2: malformed merge at rank %d", rank)
		}
		if rank >= 30000 {
			return nil, fmt.Errorf("cohereasrv2: merge rank %d exceeds contract", rank)
		}
		x, okX := b.toID[m[0]]
		y, okY := b.toID[m[1]]
		z, okZ := b.toID[m[0]+m[1]]
		if !okX || !okY || !okZ {
			return nil, fmt.Errorf("cohereasrv2: merge %q %q references unknown token", m[0], m[1])
		}
		b.pairs[[2]int{x, y}] = bpeMerge{id: z, rank: rank + 1}
	}
	if len(raw.Model.Merges) != 21107 {
		return nil, fmt.Errorf("cohereasrv2: alignment merges %d, want 21107", len(raw.Model.Merges))
	}
	return b, nil
}

// labels case-folds a word, drops punctuation except decimal points, and
// applies ranked BPE merges. It returns the emitted label count, or -1 when
// the word cannot be encoded within the given capacity.
func (b *alignBPE) labels(word string, out []int, capacity int) int {
	seq := make([]int, 4096)
	seq[0] = BlankID
	n := 1
	var prev rune
	runes := []rune(word)
	for idx := 0; idx < len(runes); idx++ {
		u := runes[idx]
		if u >= 0xff01 && u <= 0xff5e {
			u -= 0xfee0
		}
		u = unicode.ToLower(u)
		if u == 0x3c2 {
			u = 0x3c3
		}
		if (u == '.' || u == 0x66b) && isWordDigit(prev) && idx+1 < len(runes) && isWordDigit(runes[idx+1]) {
			u = '.'
		} else if !isWordAlnum(u) && !(u >= 0x300 && u < 0x370) && !(u >= 0x64b && u <= 0x65f) {
			continue
		}
		prev = u
		if n > 4090 {
			return -1
		}
		if u == 0xdf {
			seq[n] = b.token("s")
			n++
			seq[n] = b.token("s")
			n++
			continue
		}
		var buf [4]byte
		length := utf8Encode(buf[:], u)
		id, ok := b.toID[string(buf[:length])]
		if ok {
			seq[n] = id
			n++
		} else {
			for j := 0; j < length; j++ {
				seq[n] = 1 + int(buf[j])
				n++
			}
		}
	}
	for n > 1 {
		at, rank, replacement := -1, math.MaxInt32, 0
		for i := 1; i < n; i++ {
			if m, ok := b.pairs[[2]int{seq[i-1], seq[i]}]; ok && m.rank < rank {
				rank = m.rank
				at = i
				replacement = m.id
			}
		}
		if at < 0 {
			break
		}
		seq[at-1] = replacement
		copy(seq[at:], seq[at+1:n])
		n--
	}
	used := 0
	for i := 0; i < n; i++ {
		if seq[i] != BlankID {
			if used == capacity || seq[i] < 0 {
				return -1
			}
			out[used] = seq[i]
			used++
		}
	}
	return used
}

func (b *alignBPE) token(s string) int {
	if id, ok := b.toID[s]; ok {
		return id
	}
	return -1
}

func isWordDigit(r rune) bool { return unicode.IsDigit(r) }

func isWordAlnum(r rune) bool { return unicode.IsLetter(r) || unicode.IsDigit(r) }

func utf8Encode(buf []byte, u rune) int {
	switch {
	case u < 0x80:
		buf[0] = byte(u)
		return 1
	case u < 0x800:
		buf[0] = byte(0xc0 | u>>6)
		buf[1] = byte(0x80 | u&63)
		return 2
	case u < 0x10000:
		buf[0] = byte(0xe0 | u>>12)
		buf[1] = byte(0x80 | (u>>6)&63)
		buf[2] = byte(0x80 | u&63)
		return 3
	default:
		buf[0] = byte(0xf0 | u>>18)
		buf[1] = byte(0x80 | (u>>12)&63)
		buf[2] = byte(0x80 | (u>>6)&63)
		buf[3] = byte(0x80 | u&63)
		return 4
	}
}

// mostlyCJK reports whether CJK script dominates the text, mirroring the
// reference piece-level alignment switch.
func mostlyCJK(text string) bool {
	script, other := 0, 0
	for _, u := range text {
		if (u >= 0x3040 && u <= 0x30ff) || (u >= 0x3400 && u <= 0x9fff) || (u >= 0x20000 && u <= 0x2ffff) {
			script++
		} else if (u >= 'A' && u <= 'Z') || (u >= 'a' && u <= 'z') || u >= 0xa0 {
			other++
		}
	}
	return script > other
}

// wordSpan tracks one recognized word: its label range and refined boundaries
// in 10 ms units.
type wordSpan struct {
	name        string
	first, last int
	start, end  int
}

// anchors runs the CTC two-bit path tracker over the label sequence and
// produces initial word boundaries in 10 ms units.
func anchors(ids []int, scores []float32, ctcBias []float32, frames8 int, words []wordSpan) bool {
	count := len(ids)
	if count == 0 {
		return true
	}
	needed := count
	for i := 1; i < count; i++ {
		if ids[i] == ids[i-1] {
			needed++
		}
	}
	split := 1
	if needed > frames8 {
		split = 2
	}
	time := frames8 * split
	if needed > time {
		return false
	}
	states := 2*count + 1
	path := make([]byte, time*states)
	table := [2][]float32{make([]float32, states), make([]float32, states)}
	for j := 0; j < states; j++ {
		table[0][j] = float32(math.Inf(-1))
	}
	table[0][0] = 0
	for t := 0; t < time; t++ {
		prev := table[t%2]
		cur := table[(t+1)%2]
		logits := scores[(t/split)*(BlankID+1) : (t/split+1)*(BlankID+1)]
		for j := 0; j < states; j++ {
			id := BlankID
			if j%2 == 1 {
				id = ids[j/2]
			}
			move := 0
			if j > 0 && prev[j-1] > prev[j] {
				move = 1
			}
			if j >= 3 && j%2 == 1 && id != ids[j/2-1] && prev[j-2] > prev[j-move] {
				move = 2
			}
			path[t*states+j] = byte(move)
			cur[j] = prev[j-move] + logits[id] + ctcBias[id]
		}
	}
	end := table[time%2]
	state := states - 1
	if end[state-1] > end[state] {
		state--
	}
	start := make([]int, count)
	stop := make([]int, count)
	for t := time - 1; t >= 0; t-- {
		if state%2 == 1 {
			i := state / 2
			start[i] = t * (8 / split)
			if stop[i] == 0 {
				stop[i] = (t + 1) * (8 / split)
			}
		}
		state -= int(path[t*states+state])
	}
	for i := range words {
		words[i].start = start[words[i].first]
		words[i].end = stop[words[i].last]
	}
	return true
}

// refine snaps word boundaries to the 10 ms grid with a constrained
// maximum-score path search around the CTC anchors.
func refine(boundaries []float32, outBias [2]float32, frames int, words []wordSpan) {
	const radius = 48
	const rangeN = 2*radius + 1
	nw := len(words)
	if nw == 0 {
		return
	}
	trace := make([]int, 2*nw*rangeN)
	var scores [2][rangeN]float64
	low := make([]int, 2*nw)
	last := -1
	winning := -1
	for i := 0; i < 2*nw; i++ {
		anchor := words[i/2].end
		if i%2 == 0 {
			anchor = words[i/2].start
		}
		left := anchor - radius
		if left < 0 {
			left = 0
		}
		right := anchor + radius
		if right > frames {
			right = frames
		}
		low[i] = left
		best := math.Inf(-1)
		if i == 0 {
			best = 0
		}
		top := math.Inf(-1)
		at := -1
		j := 0
		if i > 0 {
			j = low[i-1]
		}
		for t := left; t <= right; t++ {
			if i > 0 {
				limit := t - 6
				if i%2 == 0 {
					limit = t
				}
				for ; j <= last && j <= limit; j++ {
					v := scores[(i-1)%2][j-low[i-1]]
					if v >= best {
						best = v
						at = j
					}
				}
			}
			pos := t
			if pos == frames {
				pos = frames - 1
			}
			logit := float64(boundaries[pos*2+i%2]) + float64(outBias[i%2])
			val := best - math.Log1p(math.Exp(-logit)) - 0.05*math.Abs(float64(t-anchor))
			scores[i%2][t-left] = val
			trace[i*rangeN+t-left] = at
			if val > top {
				top = val
				winning = t
			}
		}
		if math.IsInf(top, 0) || math.IsNaN(top) {
			return
		}
		last = right
	}
	for i := 2*nw - 1; i >= 0; i-- {
		if i%2 == 1 {
			words[i/2].end = winning
		} else {
			words[i/2].start = winning
		}
		winning = trace[i*rangeN+winning-low[i]]
	}
}

// alignWords maps the recognized transcript onto the audio timeline and emits
// word timestamps in seconds (including offset). pieces carries per-token
// end offsets in text bytes; negative values mark byte-fallback tokens.
func (m *Model) alignWords(text string, pieces []int, taps *encodeTaps, lang, frames int, offset float64, emit func(word string, start, end float64)) error {
	if text == "" {
		return nil
	}
	if m.timing == nil {
		return fmt.Errorf("cohereasrv2: timing heads not loaded")
	}
	cjk := lang == 50 || lang == 98 || (lang == 21 && mostlyCJK(text))
	ids := make([]int, 2*438) // MAX_LABELS = 2*MAX_STEPS
	words := make([]wordSpan, 0, 256)
	n, idx, pos := 0, 0, 0
	textBytes := []byte(text)
	for pos < len(textBytes) {
		for pos < len(textBytes) && textBytes[pos] == ' ' {
			pos++
		}
		if pos >= len(textBytes) {
			break
		}
		end := pos
		skip := false
		if cjk {
			for idx < len(pieces) && end <= pos {
				boundary := pieces[idx]
				idx++
				skip = boundary < 0
				if skip {
					end = -1 - boundary
				} else {
					end = boundary
				}
			}
			if end <= pos {
				break
			}
			if skip {
				pos = end
				continue
			}
		} else {
			for end < len(textBytes) && textBytes[end] != ' ' {
				end++
			}
		}
		word := string(textBytes[pos:end])
		got := m.timing.bpe.labels(word, ids[n:], 2*438-n)
		if got < 0 {
			return fmt.Errorf("cohereasrv2: cannot align transcript to available frames")
		}
		if got > 0 {
			words = append(words, wordSpan{name: word, first: n, last: n + got - 1})
			n += got
		}
		pos = end
	}
	if n == 0 {
		return nil
	}
	if !anchors(ids[:n], taps.ctcScores, m.timing.ctcBias, (frames+7)/8, words) {
		return fmt.Errorf("cohereasrv2: cannot align transcript to available frames")
	}
	refine(taps.boundary, [2]float32{m.timing.classB[0], m.timing.classB[1]}, frames, words)
	for i := range words {
		w := words[i]
		end := w.end
		if end > frames {
			end = frames
		}
		emit(w.name, offset+float64(w.start)*0.01, offset+float64(end)*0.01)
	}
	return nil
}
