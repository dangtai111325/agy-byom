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
		name      string
		errorText string
		wantCalls int
		wantCode  int
	}{
		{"missing-thinking", "The `content[].thinking` in the thinking mode must be passed back to the API.", 2, 200},
		{"unrelated-error", "invalid model", 1, 400},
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
				return &http.Response{StatusCode: 200, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(`{"id":"m","content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn"}`))}, nil
			})}}
			cfg := config.DefaultConfig()
			cfg.Guardrails.MaxRetries = 0
			model := config.ModelConfig{ID: "deepseek-flash", Enabled: true, Reasoning: true,
				Thinking: config.ThinkingConfig{Mode: "anthropic-adaptive", DefaultLevel: "high", Efforts: []string{"high", "max"}}}
			target := router.ResolvedTarget{
				Provider: config.ProviderConfig{ID: "deepseek", BaseURL: "https://api.deepseek.com/anthropic"},
				Model: model, Ref: "deepseek/deepseek-flash",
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
