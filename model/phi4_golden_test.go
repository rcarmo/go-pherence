package model

import (
	"os"
	"testing"

	"github.com/rcarmo/go-pherence/loader/tokenizer"
	"github.com/rcarmo/go-pherence/model/common"
)

// phi4ModelDir returns the Phi-4-mini-instruct checkpoint directory, or ""
// when no checkpoint is available (tests skip in that case).
func phi4ModelDir(t *testing.T) string {
	t.Helper()
	dir := os.Getenv("PHI4_MODEL_DIR")
	if dir == "" {
		dir = "/home/me/scratch/phi-4-mini-instruct"
	}
	if _, err := os.Stat(dir); err != nil {
		t.Skipf("phi-4 model dir not available: %v", err)
	}
	return dir
}

// TestPhi4MiniGoldenChatOutput locks the full CPU decode path for
// Phi-4-mini-instruct: chat-template wrapping, fused QKV/gate_up splits,
// LongRoPE factors, partial rotary, and greedy sampling. The golden covers
// the prompt plus 16 generated tokens (prompt+generation, as Generate
// returns). Re-record only after an intentional semantics change; the
// accumulation order is bit-stable across GOMAXPROCS because every GEMV /
// attention output element has a single writer.
//
// ENVIRONMENTAL FRAGILITY (2026-12-16): on this box an all-zero generated
// suffix under memory pressure is NOT a regression — the host overcommits
// RAM (llama-server cgroup grows toward its 52 GB limit; this load is
// 18.5 GB), and zram swap-in failures corrupt the swappable f32 weight
// pages (dmesg: "zram: Decompression failed!" / "Read-error on
// swap-device"). See plan.md "SIGBUS watch item CLOSED". Before blaming
// code: check dmesg, llama-server memory, and re-run after drop_caches.
func TestPhi4MiniGoldenChatOutput(t *testing.T) {
	dir := phi4ModelDir(t)
	m, err := LoadLlama(dir)
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	tok, err := tokenizer.Load(dir + "/tokenizer.json")
	if err != nil {
		t.Fatalf("tokenizer: %v", err)
	}
	m.Tok = tok

	ids := tok.Encode("What is the capital of France?")
	got := m.Generate(ids, 16)

	want := phi4GoldenChatOutput()
	if len(got) != len(want) {
		t.Fatalf("token count: got %d want %d\ngot:  %v", len(got), len(want), got)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("token %d: got %d want %d\nfull got:  %v\nfull want: %v", i, got[i], want[i], got, want)
		}
	}
}

// TestPhi3ChatTemplateWrapping checks the prepareGenerateTokens chat wrap
// in isolation (no weights): <|user|>{prompt}<|end|><|assistant|> with the
// checkpoint's single-ID special tokens 200021/200020/200019.
func TestPhi3ChatTemplateWrapping(t *testing.T) {
	dir := phi4ModelDir(t)
	tok, err := tokenizer.Load(dir + "/tokenizer.json")
	if err != nil {
		t.Fatalf("tokenizer: %v", err)
	}
	m := &LlamaModel{Config: common.Config{ModelType: "phi3"}, Tok: tok}

	ids := tok.Encode("Hello world")
	got := m.prepareGenerateTokens(ids)
	if len(got) != len(ids)+3 {
		t.Fatalf("wrapped length: got %d want %d", len(got), len(ids)+3)
	}
	if got[0] != 200021 {
		t.Errorf("first token: got %d want 200021 (<|user|>)", got[0])
	}
	if got[len(got)-2] != 200020 {
		t.Errorf("penultimate token: got %d want 200020 (<|end|>)", got[len(got)-2])
	}
	if got[len(got)-1] != 200019 {
		t.Errorf("last token: got %d want 200019 (<|assistant|>)", got[len(got)-1])
	}
	for i, id := range ids {
		if got[1+i] != id {
			t.Errorf("prompt token %d: got %d want %d", i, got[1+i], id)
		}
	}

	// A tokenizer without the chat specials must be left untouched.
	bare := &LlamaModel{Config: common.Config{ModelType: "phi3"}, Tok: &tokenizer.Tokenizer{}}
	if got := bare.prepareGenerateTokens([]int{1, 2, 3}); len(got) != 3 || got[0] != 1 {
		t.Errorf("bare tokenizer should not wrap: %v", got)
	}
}

// phi4GoldenChatOutput is the recorded greedy sequence for
// "What is the capital of France?" (chat-wrapped) at 16 max tokens.
func phi4GoldenChatOutput() []int {
	return []int{
		200021, 4827, 382, 290, 9029, 328, 10128, 30, 200020, 200019,
		976, 9029, 328, 10128, 382, 12650, 13, 1225, 382, 625,
		1606, 290, 10574, 5030, 306, 10128,
	}
}
