package cohereasrv2

import (
	"fmt"
	"strings"
)

// Control tokens pinned by the checkpoint's tokenizer contract.
const (
	CtrlStartOfContext    = 7
	CtrlStartOfTranscript = 4 // BOS
	CtrlPunctuation       = 5
	CtrlVerbatim          = 221
	CtrlClean             = 222
)

// LanguageID resolves a language code or English name to its pinned token
// ID. "auto" (or empty) maps to 21; unknown names return an error.
func LanguageID(s string) (int, error) {
	languages := []struct {
		code, name string
		id         int
	}{
		{"ar", "Arabic", 28}, {"de", "German", 76}, {"el", "Greek", 77},
		{"en", "English", 62}, {"es", "Spanish", 169}, {"fr", "French", 69},
		{"it", "Italian", 97}, {"ja", "Japanese", 98}, {"ko", "Korean", 110},
		{"nl", "Dutch", 60}, {"pl", "Polish", 148}, {"pt", "Portuguese", 149},
		{"vi", "Vietnamese", 194}, {"zh", "Chinese", 50},
	}
	if s == "" || strings.EqualFold(s, "auto") {
		return 21, nil
	}
	for _, l := range languages {
		if strings.EqualFold(s, l.code) || strings.EqualFold(s, l.name) {
			return l.id, nil
		}
	}
	return -1, fmt.Errorf("cohereasrv2: unknown language %q", s)
}

// PromptIDs builds the pinned six-token decoder prompt for a language and
// transcript mode: decoder-start, start-of-context, start-of-transcript,
// punctuation marker, verbatim/clean marker, language.
func PromptIDs(lang int, clean bool) []int {
	mode := CtrlVerbatim
	if clean {
		mode = CtrlClean
	}
	return []int{DecoderStartID, CtrlStartOfContext, CtrlStartOfTranscript, CtrlPunctuation, mode, lang}
}

// pieceWriter assembles decoder token IDs into text exactly like the
// reference output builder: leading spaces are skipped, a space is inserted
// between pieces when the space flag is set, and byte-fallback tokens
// (ids 255..510) are buffered until a complete UTF-8 scalar arrives
// (malformed sequences become U+FFFD).
type pieceWriter struct {
	sb    strings.Builder
	first bool
	space bool
	// pending holds partial UTF-8 sequences from byte-fallback tokens.
	pending [5]byte
	have    int
	need    int
}

// NewPieceWriter returns a writer for a fresh segment; first must be true so
// leading spaces are dropped, and space controls inter-piece spacing.
func NewPieceWriter(space bool) *pieceWriter {
	return &pieceWriter{first: true, space: space}
}

// Len returns the current text length in bytes.
func (pw *pieceWriter) Len() int { return pw.sb.Len() }

// String returns the assembled text.
func (pw *pieceWriter) String() string { return pw.sb.String() }

func (pw *pieceWriter) append(s string) {
	if pw.first && strings.HasPrefix(s, " ") {
		s = strings.TrimPrefix(s, " ")
		if s == "" {
			return
		}
	}
	if pw.first && pw.space && pw.sb.Len() > 0 {
		last := pw.sb.String()
		if !strings.HasSuffix(last, " ") && !strings.HasPrefix(s, " ") {
			pw.sb.WriteByte(' ')
		}
	}
	pw.first = false
	pw.sb.WriteString(s)
}

// Piece renders one decoder token ID into the text, buffering byte-fallback
// sequences until a complete UTF-8 scalar arrives. Control tokens (id < 255)
// contribute nothing. Callers measure text growth via Len for alignment.
func (pw *pieceWriter) Piece(id int, vocab []string) {
	if id < 255 {
		return
	}
	if id > 510 {
		if pw.have > 0 {
			pw.append("\uFFFD")
			pw.have = 0
		}
		pw.append(vocab[id])
		return
	}
	c := id - 255
	if pw.have > 0 && (c&0xC0) != 0x80 {
		pw.have = 0
		pw.append("\uFFFD")
	}
	if pw.have == 0 {
		if c == 0 || (c >= 128 && c < 194) || c > 244 {
			pw.append("\uFFFD")
			return
		}
		switch {
		case c < 128:
			pw.need = 1
		case c < 224:
			pw.need = 2
		case c < 240:
			pw.need = 3
		default:
			pw.need = 4
		}
	}
	pw.pending[pw.have] = byte(c)
	pw.have++
	if pw.have < pw.need {
		return
	}
	a, b := pw.pending[0], pw.pending[1]
	if (a == 224 && b < 160) || (a == 237 && b >= 160) || (a == 240 && b < 144) || (a == 244 && b >= 144) {
		pw.have = 0
		pw.append("\uFFFD")
		return
	}
	s := string(pw.pending[:pw.have])
	pw.have = 0
	pw.append(s)
}

// Flush terminates any pending byte-fallback sequence with U+FFFD.
func (pw *pieceWriter) Flush() {
	if pw.have > 0 {
		pw.append("\uFFFD")
		pw.have = 0
	}
}
