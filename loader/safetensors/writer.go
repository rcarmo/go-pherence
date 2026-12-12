package safetensors

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"os"
	"sort"
)

// dtypeSizes maps safetensors dtype names to element sizes in bytes.
var dtypeSizes = map[string]int{
	"F64": 8, "F32": 4, "F16": 2, "BF16": 2,
	"I64": 8, "I32": 4, "I16": 2, "I8": 1,
	"U64": 8, "U32": 4, "U16": 2, "U8": 1,
	"BOOL": 1,
}

// WriteTensor describes one tensor to store. Data holds the little-endian raw
// bytes; its length must equal the element count implied by Shape times the
// dtype size.
type WriteTensor struct {
	DType string
	Shape []int
	Data  []byte
}

// headerEntry is the on-disk JSON description of one tensor.
type headerEntry struct {
	DType       string   `json:"dtype"`
	Shape       []int    `json:"shape"`
	DataOffsets [2]int64 `json:"data_offsets"`
}

// WriteFile writes tensors as a safetensors file: an 8-byte little-endian
// header length, the header JSON padded to an 8-byte boundary, then the data
// section (each tensor's payload aligned to 8 bytes). Tensor names are sorted
// so output is deterministic. The result is readable by ReadFile/Open.
func WriteFile(path string, tensors map[string]WriteTensor) error {
	if len(tensors) == 0 {
		return fmt.Errorf("safetensors: refusing to write an empty tensor map")
	}
	names := make([]string, 0, len(tensors))
	for name := range tensors {
		if name == "" {
			return fmt.Errorf("safetensors: empty tensor name")
		}
		names = append(names, name)
	}
	sort.Strings(names)

	type prepared struct {
		entry  headerEntry
		offset int64
		size   int64
		data   []byte
	}
	var preparedList []prepared
	var pos int64
	for _, name := range names {
		t := tensors[name]
		size, ok := dtypeSizes[t.DType]
		if !ok {
			return fmt.Errorf("safetensors: tensor %q has unknown dtype %q", name, t.DType)
		}
		numel := 1
		for _, d := range t.Shape {
			if d < 0 {
				return fmt.Errorf("safetensors: tensor %q has negative dimension", name)
			}
			numel *= d
		}
		want := int64(numel) * int64(size)
		if int64(len(t.Data)) != want {
			return fmt.Errorf("safetensors: tensor %q data length %d, want %d", name, len(t.Data), want)
		}
		// Align each payload start to 8 bytes.
		if pad := (8 - pos%8) % 8; pad > 0 {
			pos += pad
		}
		preparedList = append(preparedList, prepared{
			entry: headerEntry{
				DType:       t.DType,
				Shape:       t.Shape,
				DataOffsets: [2]int64{pos, pos + want},
			},
			offset: pos,
			size:   want,
			data:   t.Data,
		})
		pos += want
	}

	header := make(map[string]any, len(names)+1)
	for i, name := range names {
		header[name] = preparedList[i].entry
	}
	hb, err := json.Marshal(header)
	if err != nil {
		return err
	}
	// The safetensors header is padded to an 8-byte boundary with spaces
	// (0x20), and the length field records the padded size. Go's json.Unmarshal
	// tolerates trailing whitespace but rejects NUL bytes, and the standard
	// reader/mmap layout expects space padding.
	if pad := (8 - len(hb)%8) % 8; pad > 0 {
		for i := 0; i < pad; i++ {
			hb = append(hb, ' ')
		}
	}

	var buf bytes.Buffer
	var lenBuf [8]byte
	binary.LittleEndian.PutUint64(lenBuf[:], uint64(len(hb)))
	buf.Write(lenBuf[:])
	buf.Write(hb)
	for _, p := range preparedList {
		// Re-align: the buffer position after the header may not match p.offset
		// because offsets were computed including header-relative alignment.
		for int64(buf.Len()) < 8+int64(len(hb))+p.offset {
			buf.WriteByte(0)
		}
		buf.Write(p.data)
	}
	return os.WriteFile(path, buf.Bytes(), 0o644)
}
