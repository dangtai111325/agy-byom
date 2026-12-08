package protocol

import (
	"bufio"
	"encoding/json"
	"fmt"
	"io"
	"sort"
	"strings"
)

// AnthropicUnaryToGemini converts a complete Anthropic Messages response into a
// Gemini GenerateContentResponse and returns normalized usage telemetry.
// Optional trailing arguments: a *ReplayCache and/or a *ToolResponseContext
// (request tool schemas + artifact dir) used to normalize outgoing tool calls.
func AnthropicUnaryToGemini(resp *AnthropicResponse, modelLabel string, extras ...any) (*GeminiResponse, UsageSnapshot) {
	cache := DefaultReplayCache
	toolCtx := firstToolResponseContext(toolContextsFromExtras(extras))
	if c := replayCacheFromExtras(extras); c != nil {
		cache = c
	}
	usage := UsageSnapshot{
		InputTokens:        resp.Usage.InputTokens,
		OutputTokens:       resp.Usage.OutputTokens,
		CacheCreationToken: resp.Usage.CacheCreationInputTokens,
		CacheReadTokens:    resp.Usage.CacheReadInputTokens,
		CacheUnknown:       resp.Usage.CacheUnknown,
		StopReason:         resp.StopReason,
		ResponseID:         resp.ID,
	}

	deepSeek := deepSeekReplayFromExtras(extras)
	var deepSeekThinking []AnthropicContentBlock
	var deepSeekAnswer strings.Builder
	deepSeekHadTool := false
	var parts []GeminiPart
	for _, b := range resp.Content {
		switch b.Type {
		case "thinking":
			if b.Thinking != "" {
				if deepSeek != nil {
					deepSeekThinking = append(deepSeekThinking, b)
				} else {
					cache.storeThinking(b.Thinking, b.Signature)
				}
				parts = append(parts, GeminiPart{Text: b.Thinking, Thought: true})
			}
		case "text":
			if b.Text != "" {
				if deepSeek != nil {
					deepSeekAnswer.WriteString(b.Text)
				}
				parts = append(parts, GeminiPart{Text: b.Text})
			}
		case "tool_use":
			deepSeekHadTool = true
			deepSeek.store(b.ID, b.Name, deepSeekThinking)
			args := map[string]any{}
			if m, ok := b.Input.(map[string]any); ok && m != nil {
				args = m
			}
			args = NormalizeOutgoingToolCall(b.Name, args, toolCtx)
			parts = append(parts, GeminiPart{
				ThoughtSignature: PlaceholderThoughtSignature,
				FunctionCall: &GeminiFunctionCall{
					ID:   b.ID,
					Name: b.Name,
					Args: args,
				},
			})
		}
	}

	if deepSeek != nil && !deepSeekHadTool {
		deepSeek.storeText(deepSeekAnswer.String(), deepSeekThinking)
	}
	out := &GeminiResponse{
		ResponseID:   resp.ID,
		ModelVersion: modelLabel,
		Candidates: []GeminiCandidate{{
			Index:        0,
			FinishReason: mapStopReason(resp.StopReason),
			Content: &GeminiContent{
				Role:  "model",
				Parts: parts,
			},
		}},
		UsageMetadata: toGeminiUsage(usage),
	}
	return out, usage
}

// StreamAnthropicToGemini reads an Anthropic Messages SSE stream from src and
// emits Gemini GenerateContentResponse chunks via emitChunk. It handles text,
// thinking + signatures, buffered tool_use JSON assembly, and final usage.
// Optional trailing arguments mirror AnthropicUnaryToGemini.
func StreamAnthropicToGemini(
	src io.Reader,
	modelLabel string,
	emitChunk func(chunk *GeminiResponse) error,
	extras ...any,
) (UsageSnapshot, error) {
	cache := DefaultReplayCache
	toolCtx := firstToolResponseContext(toolContextsFromExtras(extras))
	if c := replayCacheFromExtras(extras); c != nil {
		cache = c
	}
	var usage UsageSnapshot

	type activeTool struct {
		id          string
		name        string
		initialArgs map[string]any
		buf         strings.Builder
	}
	deepSeek := deepSeekReplayFromExtras(extras)
	var deepSeekThinking []AnthropicContentBlock
	var deepSeekAnswer strings.Builder
	deepSeekHadTool := false
	activeTools := make(map[int]*activeTool)
	thinkingSigs := make(map[int]*strings.Builder)
	thinkingText := make(map[int]*strings.Builder)
	blockTypes := make(map[int]string)
	sentMessageStop := false

	scanner := bufio.NewScanner(src)
	// Allow large SSE events (up to 4MB) for big tool payloads
	scanner.Buffer(make([]byte, 64*1024), 4*1024*1024)

	emitToolCall := func(tool *activeTool) error {
		deepSeekHadTool = true
		deepSeek.store(tool.id, tool.name, deepSeekThinking)
		args := decodeToolArgs(tool.buf.String())
		if len(args) == 0 && len(tool.initialArgs) > 0 {
			args = tool.initialArgs
		}
		args = NormalizeOutgoingToolCall(tool.name, args, toolCtx)
		return emitChunk(&GeminiResponse{
			ResponseID:   usage.ResponseID,
			ModelVersion: modelLabel,
			Candidates: []GeminiCandidate{{
				Index: 0,
				Content: &GeminiContent{
					Role: "model",
					Parts: []GeminiPart{{
						ThoughtSignature: PlaceholderThoughtSignature,
						FunctionCall: &GeminiFunctionCall{
							ID:   tool.id,
							Name: tool.name,
							Args: args,
						},
					}},
				},
			}},
		})
	}
	emitStopChunk := func() error {
		return emitChunk(&GeminiResponse{
			ResponseID:   usage.ResponseID,
			ModelVersion: modelLabel,
			Candidates: []GeminiCandidate{{
				Index:        0,
				FinishReason: mapStopReason(usage.StopReason),
				Content: &GeminiContent{
					Role:  "model",
					Parts: []GeminiPart{},
				},
			}},
			UsageMetadata: toGeminiUsage(usage),
		})
	}

	var eventName string
	var dataLines []string
	var sawValidEvent bool
	var lastMalformed string

	flushEvent := func() error {
		if len(dataLines) == 0 {
			eventName = ""
			return nil
		}
		payload := strings.TrimSpace(strings.Join(dataLines, "\n"))
		dataLines = nil
		curEvent := eventName
		eventName = ""

		if payload == "" || payload == "[DONE]" {
			return nil
		}

		var ev AnthropicStreamEvent
		if err := json.Unmarshal([]byte(payload), &ev); err != nil {
			// Skip malformed keepalive lines safely, but remember for empty-stream diagnosis
			lastMalformed = payload
			return nil
		}
		evType := ev.Type
		if evType == "" {
			evType = curEvent
		}

		switch evType {
		case "error":
			if ev.Error != nil {
				return fmt.Errorf("upstream anthropic stream error (%s): %s", ev.Error.Type, ev.Error.Message)
			}
			return fmt.Errorf("upstream anthropic stream error")

		case "message_start":
			sawValidEvent = true
			if ev.Message != nil {
				usage.ResponseID = ev.Message.ID
				usage.InputTokens = ev.Message.Usage.InputTokens
				usage.CacheCreationToken = ev.Message.Usage.CacheCreationInputTokens
				usage.CacheReadTokens = ev.Message.Usage.CacheReadInputTokens
				usage.CacheUnknown = ev.Message.Usage.CacheUnknown
				if ev.Message.Usage.OutputTokens > 0 {
					usage.OutputTokens = ev.Message.Usage.OutputTokens
				}
			}

		case "content_block_start":
			sawValidEvent = true
			if ev.ContentBlock != nil {
				blockTypes[ev.Index] = ev.ContentBlock.Type
				if deepSeek != nil && ev.ContentBlock.Type == "thinking" {
					thinkingText[ev.Index] = &strings.Builder{}
					thinkingText[ev.Index].WriteString(ev.ContentBlock.Thinking)
					if ev.ContentBlock.Signature != "" {
						thinkingSigs[ev.Index] = &strings.Builder{}
						thinkingSigs[ev.Index].WriteString(ev.ContentBlock.Signature)
					}
				}
				if ev.ContentBlock.Type == "tool_use" {
					var initArgs map[string]any
					if m, ok := ev.ContentBlock.Input.(map[string]any); ok && len(m) > 0 {
						initArgs = m
					}
					activeTools[ev.Index] = &activeTool{
						id:          ev.ContentBlock.ID,
						name:        ev.ContentBlock.Name,
						initialArgs: initArgs,
					}
				} else if ev.ContentBlock.Type == "text" && ev.ContentBlock.Text != "" {
					if deepSeek != nil {
						deepSeekAnswer.WriteString(ev.ContentBlock.Text)
					}
					return emitChunk(&GeminiResponse{
						ResponseID:   usage.ResponseID,
						ModelVersion: modelLabel,
						Candidates: []GeminiCandidate{{
							Index: 0,
							Content: &GeminiContent{
								Role:  "model",
								Parts: []GeminiPart{{Text: ev.ContentBlock.Text}},
							},
						}},
					})
				}
			}

		case "content_block_delta":
			sawValidEvent = true
			if ev.Delta == nil {
				return nil
			}
			switch ev.Delta.Type {
			case "text_delta":
				if ev.Delta.Text != "" {
					if deepSeek != nil {
						deepSeekAnswer.WriteString(ev.Delta.Text)
					}
					return emitChunk(&GeminiResponse{
						ResponseID:   usage.ResponseID,
						ModelVersion: modelLabel,
						Candidates: []GeminiCandidate{{
							Index: 0,
							Content: &GeminiContent{
								Role:  "model",
								Parts: []GeminiPart{{Text: ev.Delta.Text}},
							},
						}},
					})
				}

			case "thinking_delta":
				if ev.Delta.Thinking != "" {
					sb, ok := thinkingText[ev.Index]
					if !ok {
						sb = &strings.Builder{}
						thinkingText[ev.Index] = sb
					}
					sb.WriteString(ev.Delta.Thinking)
					return emitChunk(&GeminiResponse{
						ResponseID:   usage.ResponseID,
						ModelVersion: modelLabel,
						Candidates: []GeminiCandidate{{
							Index: 0,
							Content: &GeminiContent{
								Role: "model",
								Parts: []GeminiPart{{
									Text:    ev.Delta.Thinking,
									Thought: true,
								}},
							},
						}},
					})
				}

			case "signature_delta":
				if ev.Delta.Signature != "" {
					sb, ok := thinkingSigs[ev.Index]
					if !ok {
						sb = &strings.Builder{}
						thinkingSigs[ev.Index] = sb
					}
					sb.WriteString(ev.Delta.Signature)
				}

			case "input_json_delta":
				if tool, ok := activeTools[ev.Index]; ok {
					tool.buf.WriteString(ev.Delta.PartialJSON)
				}
			}

		case "content_block_stop":
			sawValidEvent = true
			if deepSeek != nil {
				if thought := thinkingText[ev.Index]; thought != nil {
					if thought.Len() > 0 {
						block := AnthropicContentBlock{Type: "thinking", Thinking: thought.String()}
						if sig := thinkingSigs[ev.Index]; sig != nil {
							block.Signature = sig.String()
						}
						deepSeekThinking = append(deepSeekThinking, block)
					}
					delete(thinkingText, ev.Index)
					delete(thinkingSigs, ev.Index)
				}
			}
			if sb, ok := thinkingSigs[ev.Index]; ok {
				delete(thinkingSigs, ev.Index)
				if text := thinkingText[ev.Index]; text != nil {
					cache.storeThinking(text.String(), sb.String())
					delete(thinkingText, ev.Index)
				}
			}
			if tool, ok := activeTools[ev.Index]; ok {
				delete(activeTools, ev.Index)
				return emitToolCall(tool)
			}

		case "message_delta":
			sawValidEvent = true
			if ev.Delta != nil && ev.Delta.StopReason != "" {
				usage.StopReason = ev.Delta.StopReason
			}
			if ev.Usage != nil {
				if ev.Usage.OutputTokens > 0 {
					usage.OutputTokens = ev.Usage.OutputTokens
				}
				if ev.Usage.InputTokens > 0 {
					usage.InputTokens = ev.Usage.InputTokens
				}
				if ev.Usage.CacheReadInputTokens > 0 {
					usage.CacheReadTokens = ev.Usage.CacheReadInputTokens
				}
				if ev.Usage.CacheCreationInputTokens > 0 {
					usage.CacheCreationToken = ev.Usage.CacheCreationInputTokens
				}
				if ev.Usage.CacheUnknown {
					usage.CacheUnknown = true
				}
			}

		case "message_stop":
			sawValidEvent = true
			sentMessageStop = true
			if deepSeek != nil && !deepSeekHadTool {
				deepSeek.storeText(deepSeekAnswer.String(), deepSeekThinking)
			}
			return emitStopChunk()
		}
		return nil
	}

	for scanner.Scan() {
		line := scanner.Text()
		if line == "" {
			if err := flushEvent(); err != nil {
				return usage, err
			}
			continue
		}
		if strings.HasPrefix(line, ":") {
			continue
		}
		if strings.HasPrefix(line, "event:") {
			eventName = strings.TrimSpace(strings.TrimPrefix(line, "event:"))
			continue
		}
		if strings.HasPrefix(line, "data:") {
			dataLines = append(dataLines, strings.TrimSpace(strings.TrimPrefix(line, "data:")))
		}
	}
	if err := scanner.Err(); err != nil {
		return usage, err
	}
	if err := flushEvent(); err != nil {
		return usage, err
	}
	if !sawValidEvent {
		if lastMalformed != "" {
			return usage, fmt.Errorf("upstream anthropic stream contained no valid SSE events (last malformed payload: %s)", truncate(lastMalformed, 200))
		}
		return usage, fmt.Errorf("upstream anthropic stream ended without any valid SSE events")
	}
	if !sentMessageStop {
		if len(thinkingSigs) > 0 {
			sigIdxs := make([]int, 0, len(thinkingSigs))
			for idx := range thinkingSigs {
				sigIdxs = append(sigIdxs, idx)
			}
			sort.Ints(sigIdxs)
			for _, idx := range sigIdxs {
				sb := thinkingSigs[idx]
				delete(thinkingSigs, idx)
				if text := thinkingText[idx]; text != nil {
					if deepSeek == nil {
						cache.storeThinking(text.String(), sb.String())
					}
					delete(thinkingText, idx)
				}
			}
		}
		idxs := make([]int, 0, len(activeTools))
		for idx := range activeTools {
			idxs = append(idxs, idx)
		}
		sort.Ints(idxs)
		for _, idx := range idxs {
			tool := activeTools[idx]
			delete(activeTools, idx)
			if err := emitToolCall(tool); err != nil {
				return usage, err
			}
		}
		if err := emitStopChunk(); err != nil {
			return usage, err
		}
	}
	return usage, nil
}

// decodeToolArgs parses tool-call argument JSON into a non-nil map. Upstream
// models occasionally emit a literal `null` or malformed JSON for tool input;
// json.Unmarshal("null", &m) sets m to nil, which would serialize as args:null
// and trip Antigravity's "expected a JSON object, got null" validation. Always
// return an object so a degraded tool call surfaces as a missing-field error
// the model can recover from, never a null-args hard rejection.
func decodeToolArgs(raw string) map[string]any {
	args := map[string]any{}
	if raw = strings.TrimSpace(raw); raw != "" {
		_ = json.Unmarshal([]byte(raw), &args)
	}
	if args == nil {
		args = map[string]any{}
	}
	return args
}

// replayCacheFromExtras picks the first *ReplayCache from optional trailing
// translator arguments.
func replayCacheFromExtras(extras []any) *ReplayCache {
	for _, e := range extras {
		if c, ok := e.(*ReplayCache); ok && c != nil {
			return c
		}
	}
	return nil
}

// toolContextsFromExtras collects *ToolResponseContext values from optional
// trailing translator arguments.
func toolContextsFromExtras(extras []any) []*ToolResponseContext {
	var out []*ToolResponseContext
	for _, e := range extras {
		if c, ok := e.(*ToolResponseContext); ok && c != nil {
			out = append(out, c)
		}
	}
	return out
}

func mapStopReason(reason string) string {
	switch reason {
	case "max_tokens":
		return "MAX_TOKENS"
	case "end_turn", "stop_sequence", "tool_use", "":
		return "STOP"
	default:
		return "STOP"
	}
}

func toGeminiUsage(u UsageSnapshot) *GeminiUsageMetadata {
	promptTotal := u.InputTokens + u.CacheCreationToken + u.CacheReadTokens
	return &GeminiUsageMetadata{
		PromptTokenCount:        promptTotal,
		CandidatesTokenCount:    u.OutputTokens,
		TotalTokenCount:         promptTotal + u.OutputTokens,
		CachedContentTokenCount: u.CacheReadTokens,
		ThoughtsTokenCount:      u.ThoughtTokens,
	}
}
