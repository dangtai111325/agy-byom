package protocol

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"strings"
)

// DeepSeekReplay scopes actual upstream thinking to a provider, model and
// session. It never borrows thinking signatures from another provider.
type DeepSeekReplay struct {
	scope string
	cache *ReplayCache
}

func NewDeepSeekReplay(scope string) *DeepSeekReplay {
	return &DeepSeekReplay{scope: scope, cache: DefaultReplayCache}
}

func deepSeekReplayFromExtras(extras []any) *DeepSeekReplay {
	for _, extra := range extras {
		if replay, ok := extra.(*DeepSeekReplay); ok && replay != nil {
			return replay
		}
	}
	return nil
}

func (r *DeepSeekReplay) key(id, name string) string {
	b, _ := json.Marshal([]string{r.scope, id, name})
	return fmt.Sprintf("deepseek-thinking:%x", sha256.Sum256(b))
}

func (r *DeepSeekReplay) store(id, name string, thinking []AnthropicContentBlock) {
	if r == nil || id == "" || name == "" || len(thinking) == 0 {
		return
	}
	b, err := json.Marshal(thinking)
	if err == nil {
		r.cache.put(r.key(id, name), b)
	}
}

func (r *DeepSeekReplay) lookup(id, name string) []AnthropicContentBlock {
	if r == nil || id == "" || name == "" {
		return nil
	}
	var blocks []AnthropicContentBlock
	if json.Unmarshal(r.cache.get(r.key(id, name)), &blocks) != nil {
		return nil
	}
	return blocks
}

// textKey uses both the original visible response and original reasoning.
// A reply such as "OK" alone cannot identify the model that generated it.
func (r *DeepSeekReplay) textKey(answer, thought string) string {
	b, _ := json.Marshal([]string{r.scope, answer, thought})
	return fmt.Sprintf("deepseek-answer:%x", sha256.Sum256(b))
}

func (r *DeepSeekReplay) storeText(answer string, blocks []AnthropicContentBlock) {
	if r == nil || answer == "" || len(blocks) == 0 {
		return
	}
	var thought strings.Builder
	for _, b := range blocks {
		thought.WriteString(b.Thinking)
	}
	if thought.Len() == 0 {
		return
	}
	if b, err := json.Marshal(blocks); err == nil {
		r.cache.put(r.textKey(answer, thought.String()), b)
	}
}

func (r *DeepSeekReplay) verifiedTextThinking(src *GeminiRequest) map[string][]AnthropicContentBlock {
	out := make(map[string][]AnthropicContentBlock)
	seen := make(map[string]bool)
	if src == nil {
		return out
	}
	for _, msg := range src.Contents {
		if normalizeRole(msg.Role) != "assistant" {
			continue
		}
		var answer, thought strings.Builder
		textOnly := true
		for _, p := range msg.Parts {
			if p.FunctionCall != nil || p.FunctionResponse != nil || p.InlineData != nil || p.FileData != nil {
				textOnly = false
				break
			}
			if p.Thought {
				thought.WriteString(p.Text)
			} else {
				answer.WriteString(p.Text)
			}
		}
		if !textOnly || answer.Len() == 0 {
			continue
		}
		key := answer.String()
		// Repeated identical answers are ambiguous; never guess provenance.
		if seen[key] {
			delete(out, key)
			continue
		}
		seen[key] = true
		if thought.Len() == 0 {
			continue
		}
		var blocks []AnthropicContentBlock
		if json.Unmarshal(r.cache.get(r.textKey(key, thought.String())), &blocks) == nil {
			out[key] = blocks
		}
	}
	return out
}

// Prepare removes foreign thinking and restores only authentic DeepSeek
// thinking from matching upstream tool IDs. A cache miss leaves the original
// tool ID intact for the upstream's documented recovery mechanism.
func (r *DeepSeekReplay) Prepare(req *AnthropicRequest, source ...*GeminiRequest) {
	if r == nil {
		return
	}
	// This adapter deliberately keeps DeepSeek Flash in thinking mode, even
	// if an Antigravity utility request asks for off or a tiny token budget.
	req.Thinking = &AnthropicThinking{Type: "enabled"}
	effort := "high"
	if req.OutputConfig != nil {
		switch strings.ToLower(strings.TrimSpace(req.OutputConfig.Effort)) {
		case "minimal", "low":
			effort = "low"
		case "max", "ultra":
			effort = "max"
		}
	}
	req.OutputConfig = &AnthropicOutputConfig{Effort: effort}
	// Forced client tool selection is invalid in DeepSeek thinking mode.
	// Let the model choose tools instead, without turning thinking off.
	if req.ToolChoice != nil && (req.ToolChoice.Type == "any" || req.ToolChoice.Type == "tool") {
		req.ToolChoice = &AnthropicToolChoice{Type: "auto"}
	}
	var verified map[string][]AnthropicContentBlock
	if len(source) > 0 {
		verified = r.verifiedTextThinking(source[0])
	}
	messages := req.Messages[:0]
	for _, msg := range req.Messages {
		blocks := make([]AnthropicContentBlock, 0, len(msg.Content))
		var thinking []AnthropicContentBlock
		seen := make(map[string]int)
		var answer strings.Builder
		textOnly := msg.Role == "assistant"
		for _, b := range msg.Content {
			if b.Type == "thinking" {
				continue
			}
			if b.Type == "text" {
				answer.WriteString(b.Text)
			} else {
				textOnly = false
			}
			if msg.Role == "assistant" && b.Type == "tool_use" {
				occurrences := make(map[string]int)
				for _, thought := range r.lookup(b.ID, b.Name) {
					if thought.Type != "thinking" || thought.Thinking == "" {
						continue
					}
					raw, _ := json.Marshal([]string{thought.Thinking, thought.Signature})
					key := string(raw)
					occurrences[key]++
					if occurrences[key] > seen[key] {
						thinking = append(thinking, thought)
						seen[key] = occurrences[key]
					}
				}
			}
			blocks = append(blocks, b)
		}
		if textOnly && len(thinking) == 0 {
			thinking = verified[answer.String()]
		}
		if len(blocks) > 0 {
			msg.Content = append(thinking, blocks...)
			messages = append(messages, msg)
		}
	}
	req.Messages = messages
}

// RepairMissingToolHistory is a narrow recovery for an upstream rejection
// of thinking replay. Completed calls without authentic cached thinking can
// originate in another model or an expired/restarted gateway. Represent their
// exact arguments and results as historical text, not new executable calls.
// Preserve valid DeepSeek tool pairs. On the same explicit rejection,
// assistant-only historical text with no verified thinking is carried as
// labeled context, rather than pretending it is a DeepSeek-generated turn.
// Never invent reasoning or disable it.
func (r *DeepSeekReplay) RepairMissingToolHistory(req *AnthropicRequest) bool {
	if r == nil {
		return false
	}
	changed := false
	for i := 0; i+1 < len(req.Messages); i++ {
		assistant, user := &req.Messages[i], &req.Messages[i+1]
		if assistant.Role != "assistant" || user.Role != "user" {
			continue
		}
		results := make(map[string]int)
		for _, b := range user.Content {
			if b.Type == "tool_result" {
				results[b.ToolUseID]++
			}
		}
		calls := make(map[string]int)
		for _, b := range assistant.Content {
			if b.Type == "tool_use" {
				calls[b.ID]++
			}
		}
		converted := make(map[string]bool)
		for j, b := range assistant.Content {
			if b.Type != "tool_use" || b.ID == "" || calls[b.ID] != 1 || results[b.ID] != 1 || len(r.lookup(b.ID, b.Name)) != 0 {
				continue
			}
			raw, err := json.Marshal(b)
			if err != nil {
				continue
			}
			assistant.Content[j] = AnthropicContentBlock{Type: "text", Text: "[Historical tool call, already completed; not a new call]\n" + string(raw)}
			converted[b.ID] = true
			changed = true
		}
		if len(converted) == 0 {
			continue
		}
		var kept, other []AnthropicContentBlock
		for _, b := range user.Content {
			if b.Type == "tool_result" && converted[b.ToolUseID] {
				raw, _ := json.Marshal(b)
				b = AnthropicContentBlock{Type: "text", Text: "[Historical tool result]\n" + string(raw)}
			}
			if b.Type == "tool_result" {
				kept = append(kept, b)
			} else {
				other = append(other, b)
			}
		}
		user.Content = append(kept, other...)
	}
	// DeepSeek may require replay even for earlier assistant turns without
	// tool calls. If such a turn has no verified thinking, preserve its
	// content as historical context on the retry, not fake assistant output.
	messages := make([]AnthropicMessage, 0, len(req.Messages))
	for i, msg := range req.Messages {
		if msg.Role == "assistant" && i+1 < len(req.Messages) && req.Messages[i+1].Role == "user" {
			textOnly := len(msg.Content) > 0
			for _, b := range msg.Content {
				if b.Type != "text" {
					textOnly = false
					break
				}
			}
			if textOnly {
				raw, err := json.Marshal(msg.Content)
				if err == nil {
					msg = AnthropicMessage{Role: "user", Content: []AnthropicContentBlock{{Type: "text", Text: "[Historical assistant response; context only]\n" + string(raw)}}}
					changed = true
				}
			}
		}
		if len(messages) > 0 && messages[len(messages)-1].Role == "user" && msg.Role == "user" {
			messages[len(messages)-1].Content = append(messages[len(messages)-1].Content, msg.Content...)
		} else {
			messages = append(messages, msg)
		}
	}
	req.Messages = messages
	return changed
}

// IsDeepSeekMissingThinkingError matches only the specific replay error,
// not arbitrary bad requests or unrelated failures.
func IsDeepSeekMissingThinkingError(body string) bool {
	return strings.Contains(body, "The `content[].thinking` in the thinking mode must be passed back to the API.")
}
