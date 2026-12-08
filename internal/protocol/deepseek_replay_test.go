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

func TestDeepSeekAlwaysThinking(t *testing.T) {
	r := testDeepSeekReplay("deepseek/session", NewReplayCache(20, 1<<20, time.Hour))
	req := &AnthropicRequest{OutputConfig: &AnthropicOutputConfig{Effort: "max"}, Messages: []AnthropicMessage{
		{Role: "assistant", Content: []AnthropicContentBlock{{Type: "thinking", Thinking: "foreign"}, {Type: "text", Text: "answer"}}},
		{Role: "user", Content: []AnthropicContentBlock{{Type: "text", Text: "next"}}},
	}}
	r.Prepare(req)
	if req.Thinking == nil || req.Thinking.Type != "enabled" || req.OutputConfig == nil || req.OutputConfig.Effort != "max" || len(req.Messages[0].Content) != 1 || req.Messages[0].Content[0].Text != "answer" {
		t.Fatalf("unexpected thinking request: %+v", req)
	}
	if !IsDeepSeekMissingThinkingError("The `content[].thinking` in the thinking mode must be passed back to the API.") || IsDeepSeekMissingThinkingError("invalid model") {
		t.Fatal("incorrect retry matching")
	}
}

func TestDeepSeekRepairsOnlyCompletedUnreplayableCalls(t *testing.T) {
	r := testDeepSeekReplay("deepseek/session", NewReplayCache(20, 1<<20, time.Hour))
	r.store("known", "read", []AnthropicContentBlock{{Type: "thinking", Thinking: "authentic"}})
	req := &AnthropicRequest{
		Thinking:     &AnthropicThinking{Type: "disabled"},
		OutputConfig: &AnthropicOutputConfig{Effort: "max"},
		ToolChoice:   &AnthropicToolChoice{Type: "any"},
		Messages:     []AnthropicMessage{
			{Role: "assistant", Content: []AnthropicContentBlock{
				{Type: "tool_use", ID: "foreign", Name: "read", Input: map[string]any{"path": "a.go"}},
				{Type: "tool_use", ID: "known", Name: "read"},
			}},
			{Role: "user", Content: []AnthropicContentBlock{
				{Type: "tool_result", ToolUseID: "foreign", Content: "foreign output"},
				{Type: "tool_result", ToolUseID: "known", Content: "known output"},
			}},
		},
	}
	r.Prepare(req)
	if !r.RepairMissingToolHistory(req) {
		t.Fatal("expected missing history repair")
	}
	if req.Thinking.Type != "enabled" || req.OutputConfig.Effort != "max" || req.ToolChoice.Type != "auto" {
		t.Fatal("repair changed thinking or left invalid forced tool choice")
	}
	assistant, user := req.Messages[0].Content, req.Messages[1].Content
	if len(assistant) != 3 || assistant[0].Thinking != "authentic" || assistant[1].Type != "text" || !strings.Contains(assistant[1].Text, "a.go") || assistant[2].ID != "known" {
		t.Fatalf("unexpected assistant history: %+v", assistant)
	}
	if len(user) != 2 || user[0].ToolUseID != "known" || !strings.Contains(user[1].Text, "foreign output") {
		t.Fatalf("unexpected user history: %+v", user)
	}
	if r.RepairMissingToolHistory(req) {
		t.Fatal("repair should be idempotent")
	}
}

func TestDeepSeekMissingHistoryDoesNotInventThinking(t *testing.T) {
	r := testDeepSeekReplay("deepseek/session", NewReplayCache(20, 1<<20, time.Hour))
	req := &AnthropicRequest{
		Thinking: &AnthropicThinking{Type: "disabled"},
		Messages: []AnthropicMessage{
			{Role: "assistant", Content: []AnthropicContentBlock{{Type: "tool_use", ID: "incomplete", Name: "read"}}},
			{Role: "user", Content: []AnthropicContentBlock{{Type: "text", Text: "next"}}},
		},
	}
	r.Prepare(req)
	if r.RepairMissingToolHistory(req) || req.Thinking.Type != "enabled" || req.Messages[0].Content[0].Type != "tool_use" {
		t.Fatal("incomplete history should not be fabricated or converted")
	}
}

func TestDeepSeekTextThinkingRequiresExactOriginalThought(t *testing.T) {
	r := testDeepSeekReplay("deepseek/session", NewReplayCache(20, 1<<20, time.Hour))
	AnthropicUnaryToGemini(&AnthropicResponse{Content: []AnthropicContentBlock{
		{Type: "thinking", Thinking: "real original thought"},
		{Type: "text", Text: "answer"},
	}}, "deepseek", r)
	for _, thought := range []string{"real original thought", "foreign thought", ""} {
		req := &AnthropicRequest{Messages: []AnthropicMessage{
			{Role: "assistant", Content: []AnthropicContentBlock{{Type: "text", Text: "answer"}}},
			{Role: "user", Content: []AnthropicContentBlock{{Type: "text", Text: "continue"}}},
		}}
		source := &GeminiRequest{Contents: []GeminiContent{{Role: "model", Parts: []GeminiPart{{Thought: true, Text: thought}, {Text: "answer"}}}}}
		r.Prepare(req, source)
		if thought == "real original thought" {
			if req.Messages[0].Content[0].Thinking != thought || r.RepairMissingToolHistory(req) {
				t.Fatal("authentic thinking not preserved")
			}
		} else {
			if req.Messages[0].Content[0].Type != "text" || !r.RepairMissingToolHistory(req) || req.Messages[0].Role != "user" || !strings.Contains(req.Messages[0].Content[0].Text, "answer") {
				t.Fatal("unverified response should become historical context on recovery")
			}
		}
		if req.Thinking.Type != "enabled" {
			t.Fatal("thinking must stay on")
		}
	}
}
