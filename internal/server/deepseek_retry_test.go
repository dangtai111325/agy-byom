package server

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"agy-byom/internal/config"
	"agy-byom/internal/protocol"
	"agy-byom/internal/router"
)

type deepSeekTestTransport func(*http.Request) (*http.Response, error)

func (f deepSeekTestTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	return f(req)
}

func TestDeepSeekMissingThinkingRetry(t *testing.T) {
	for _, tc := range []struct {
		name        string
		errorText   string
		wantCalls   int
		wantCode    int
		rejectRetry bool
	}{
		{"missing-thinking", "The `content[].thinking` in the thinking mode must be passed back to the API.", 2, 200, false},
		{"still-rejected", "The `content[].thinking` in the thinking mode must be passed back to the API.", 2, 400, true},
		{"unrelated-error", "invalid model", 1, 400, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			calls := 0
			s := &Server{httpClient: &http.Client{Transport: deepSeekTestTransport(func(req *http.Request) (*http.Response, error) {
				calls++
				var body protocol.AnthropicRequest
				if err := json.NewDecoder(req.Body).Decode(&body); err != nil {
					t.Fatal(err)
				}
				if req.URL.Host != "api.deepseek.com" || body.Model != "deepseek-flash" {
					t.Fatalf("wrong upstream: %s %s", req.URL, body.Model)
				}
				if calls == 1 {
					if body.Thinking == nil || body.Thinking.Type != "enabled" || body.OutputConfig == nil || body.OutputConfig.Effort != "high" {
						t.Fatalf("first request lost thinking: %+v", body)
					}
					return &http.Response{StatusCode: 400, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(tc.errorText))}, nil
				}
				if body.Thinking == nil || body.Thinking.Type != "enabled" || body.OutputConfig == nil || body.OutputConfig.Effort != "high" {
					t.Fatalf("retry lost thinking: %+v", body)
				}
				for _, msg := range body.Messages {
					for _, block := range msg.Content {
						if block.Type == "tool_use" || block.Type == "tool_result" {
							t.Fatal("unreplayable historical pair was not repaired")
						}
					}
				}
				if tc.rejectRetry {
					return &http.Response{StatusCode: 400, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(tc.errorText))}, nil
				}
				return &http.Response{StatusCode: 200, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(`{"id":"m","content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn"}`))}, nil
			})}}
			cfg := config.DefaultConfig()
			cfg.Guardrails.MaxRetries = 0
			model := config.ModelConfig{ID: "deepseek-flash", Enabled: true, Reasoning: true, SupportsTools: true,
				Thinking: config.ThinkingConfig{Mode: "anthropic-adaptive", DefaultLevel: "high", Efforts: []string{"high", "max"}}}
			target := router.ResolvedTarget{
				Provider: config.ProviderConfig{ID: "deepseek", BaseURL: "https://api.deepseek.com/anthropic"},
				Model:    model, Ref: "deepseek/deepseek-flash",
			}
			req := &protocol.GeminiRequest{Contents: []protocol.GeminiContent{
				{Role: "user", Parts: []protocol.GeminiPart{{Text: "test"}}},
				{Role: "model", Parts: []protocol.GeminiPart{{FunctionCall: &protocol.GeminiFunctionCall{ID: "foreign-call", Name: "read", Args: map[string]any{"path": "a.go"}}}}},
				{Role: "user", Parts: []protocol.GeminiPart{{FunctionResponse: &protocol.GeminiFunctionResponse{ID: "foreign-call", Name: "read", Response: map[string]any{"output": "data"}}}}},
			}}
			var effort string
			code, _, _, err := s.executeAnthropicTarget(context.Background(), httptest.NewRecorder(), cfg, req, target, false, false, &effort)
			if calls != tc.wantCalls || code != tc.wantCode || (err == nil) != (tc.wantCode == 200) {
				t.Fatalf("calls=%d code=%d err=%v", calls, code, err)
			}
			if effort != "high" {
				t.Fatalf("effort=%q, want high", effort)
			}
		})
	}
}

func TestDeepSeekMultiTurnThinkingReplay(t *testing.T) {
	for _, effort := range []string{"high", "max"} {
		t.Run(effort, func(t *testing.T) {
			calls := 0
			s := &Server{httpClient: &http.Client{Transport: deepSeekTestTransport(func(req *http.Request) (*http.Response, error) {
				calls++
				var body protocol.AnthropicRequest
				if err := json.NewDecoder(req.Body).Decode(&body); err != nil {
					t.Fatal(err)
				}
				if body.Thinking == nil || body.Thinking.Type != "enabled" || body.OutputConfig == nil || body.OutputConfig.Effort != effort {
					t.Fatalf("thinking effort changed at call %d", calls)
				}
				if calls == 1 {
					payload := "{\"id\":\"m1\",\"content\":[{\"type\":\"thinking\",\"thinking\":\"real reasoning\"},{\"type\":\"tool_use\",\"id\":\"call-1\",\"name\":\"read\",\"input\":{\"path\":\"a.go\"}}],\"stop_reason\":\"tool_use\"}"
					return &http.Response{StatusCode: 200, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(payload))}, nil
				}
				var found bool
				for _, msg := range body.Messages {
					for i, block := range msg.Content {
						if block.Type == "tool_use" && block.ID == "call-1" && i > 0 && msg.Content[i-1].Thinking == "real reasoning" {
							found = true
						}
					}
				}
				if !found {
					t.Fatal("original thinking missing on second request")
				}
				payload := "{\"id\":\"m2\",\"content\":[{\"type\":\"text\",\"text\":\"done\"}],\"stop_reason\":\"end_turn\"}"
				return &http.Response{StatusCode: 200, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(payload))}, nil
			})}}
			cfg := config.DefaultConfig()
			cfg.Guardrails.MaxRetries = 0
			target := router.ResolvedTarget{
				Provider: config.ProviderConfig{ID: "deepseek", BaseURL: "https://api.deepseek.com/anthropic"},
				Model: config.ModelConfig{ID: "deepseek-flash", Enabled: true, Reasoning: true, SupportsTools: true,
					Thinking: config.ThinkingConfig{Mode: "anthropic-adaptive", DefaultLevel: effort, Efforts: []string{"high", "max"}}},
				Ref: "deepseek/deepseek-flash",
			}
			req := &protocol.GeminiRequest{SessionID: "replay-test-" + effort, Contents: []protocol.GeminiContent{
				{Role: "user", Parts: []protocol.GeminiPart{{Text: "read a.go"}}},
			}}
			var actualEffort string
			rec := httptest.NewRecorder()
			code, _, _, err := s.executeAnthropicTarget(context.Background(), rec, cfg, req, target, false, false, &actualEffort)
			if code != 200 || err != nil {
				t.Fatalf("first request: %d %v", code, err)
			}
			var response protocol.GeminiResponse
			if err := json.Unmarshal(rec.Body.Bytes(), &response); err != nil {
				t.Fatal(err)
			}
			// Simulate a client retaining the tool call but not the thought.
			for _, candidate := range response.Candidates {
				if candidate.Content == nil {
					continue
				}
				for _, part := range candidate.Content.Parts {
					if part.FunctionCall != nil {
						req.Contents = append(req.Contents, protocol.GeminiContent{Role: "model", Parts: []protocol.GeminiPart{part}})
					}
				}
			}
			req.Contents = append(req.Contents, protocol.GeminiContent{Role: "user", Parts: []protocol.GeminiPart{{FunctionResponse: &protocol.GeminiFunctionResponse{ID: "call-1", Name: "read", Response: map[string]any{"output": "file content"}}}}})
			code, _, _, err = s.executeAnthropicTarget(context.Background(), httptest.NewRecorder(), cfg, req, target, false, false, &actualEffort)
			if code != 200 || err != nil || calls != 2 || actualEffort != effort {
				t.Fatalf("second request: code=%d err=%v calls=%d effort=%s", code, err, calls, actualEffort)
			}
		})
	}
}
