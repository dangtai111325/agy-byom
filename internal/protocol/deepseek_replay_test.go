package protocol

import (
	"strings"
	"testing"
	"time"
)

func testDeepSeekReplay(scope string, cache *ReplayCache) *DeepSeekReplay {
	return &DeepSeekReplay{scope: scope, cache: cache}
}

func TestDeepSeekUnaryReplayWithoutSignature(t *testing.T) {
	cache := NewReplayCache(20, 1<<20, time.Hour)
	r := testDeepSeekReplay("deepseek/session", cache)
	AnthropicUnaryToGemini(&AnthropicResponse{Content: []AnthropicContentBlock{
		{Type: "thinking", Thinking: "original reasoning"},
		{Type: "tool_use", ID: "call_a", Name: "read"},
		{Type: "tool_use", ID: "call_b", Name: "read"},
	}}, "deepseek", r)
	req := &AnthropicRequest{Thinking: &AnthropicThinking{Type: "adaptive"}, Messages: []AnthropicMessage{
		{Role: "assistant", Content: []AnthropicContentBlock{
			{Type: "thinking", Thinking: "foreign reasoning", Signature: "foreign"},
			{Type: "tool_use", ID: "call_a", Name: "read"},
			{Type: "tool_use", ID: "call_b", Name: "read"},
		}},
	}}
	r.Prepare(req)
	got := req.Messages[0].Content
	if len(got) != 3 || got[0].Thinking != "original reasoning" || got[0].Signature != "" || got[1].ID != "call_a" || got[2].ID != "call_b" {
		t.Fatalf("unexpected replay: %+v", got)
	}
	if req.Thinking.Type != "enabled" {
		t.Fatal("thinking must remain enabled")
	}
	other := testDeepSeekReplay("other/session", cache)
	other.Prepare(req)
	if len(req.Messages[0].Content) != 2 {
		t.Fatal("thinking leaked across replay scopes")
	}
}

func TestDeepSeekStreamingReplayWithoutSignature(t *testing.T) {
	r := testDeepSeekReplay("deepseek/session", NewReplayCache(20, 1<<20, time.Hour))
	stream := strings.Join([]string{
		`data: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}`,
		`data: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"first "}}`,
		`data: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"second"}}`,
		`data: {"type":"content_block_stop","index":0}`,
		`data: {"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"call_a","name":"read","input":{}}}`,
		`data: {"type":"content_block_stop","index":1}`,
		`data: {"type":"message_stop"}`,
		"",
	}, "\n\n")
	_, err := StreamAnthropicToGemini(strings.NewReader(stream), "deepseek", func(*GeminiResponse) error { return nil }, r)
	if err != nil {
		t.Fatal(err)
	}
	got := r.lookup("call_a", "read")
	if len(got) != 1 || got[0].Thinking != "first second" {
		t.Fatalf("unexpected replay: %+v", got)
	}
}

func TestDeepSeekExplicitDisable(t *testing.T) {
	r := testDeepSeekReplay("deepseek/session", NewReplayCache(20, 1<<20, time.Hour))
	req := &AnthropicRequest{OutputConfig: &AnthropicOutputConfig{Effort: "max"}, Messages: []AnthropicMessage{
		{Role: "assistant", Content: []AnthropicContentBlock{{Type: "thinking", Thinking: "foreign"}, {Type: "text", Text: "answer"}}},
		{Role: "user", Content: []AnthropicContentBlock{{Type: "text", Text: "next"}}},
	}}
	r.Prepare(req)
	if req.Thinking == nil || req.Thinking.Type != "disabled" || req.OutputConfig != nil || len(req.Messages[0].Content) != 1 || req.Messages[0].Content[0].Text != "answer" {
		t.Fatalf("unexpected disabled request: %+v", req)
	}
	if !IsDeepSeekMissingThinkingError("The `content[].thinking` in the thinking mode must be passed back to the API.") || IsDeepSeekMissingThinkingError("invalid model") {
		t.Fatal("incorrect retry matching")
	}
}
