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

// Prepare removes foreign thinking and restores only authentic DeepSeek
// thinking from matching upstream tool IDs. A cache miss leaves the original
// tool ID intact for the upstream's documented recovery mechanism.
func (r *DeepSeekReplay) Prepare(req *AnthropicRequest) {
	if r == nil {
		return
	}
	if req.Thinking == nil || req.Thinking.Type == "disabled" {
		r.Disable(req)
		return
	}
	req.Thinking = &AnthropicThinking{Type: "enabled"}
	messages := req.Messages[:0]
	for _, msg := range req.Messages {
		blocks := make([]AnthropicContentBlock, 0, len(msg.Content))
		seen := make(map[string]int)
		for _, b := range msg.Content {
			if b.Type == "thinking" {
				continue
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
						blocks = append(blocks, thought)
						seen[key] = occurrences[key]
					}
				}
			}
			blocks = append(blocks, b)
		}
		if len(blocks) > 0 {
			msg.Content = blocks
			messages = append(messages, msg)
		}
	}
	req.Messages = messages
}

// Disable explicitly disables thinking for this request, retaining text and
// tool history. DeepSeek otherwise enables thinking by default.
func (r *DeepSeekReplay) Disable(req *AnthropicRequest) {
	req.Thinking = &AnthropicThinking{Type: "disabled"}
	req.OutputConfig = nil
	messages := req.Messages[:0]
	for _, msg := range req.Messages {
		blocks := msg.Content[:0]
		for _, b := range msg.Content {
			if b.Type != "thinking" {
				blocks = append(blocks, b)
			}
		}
		if len(blocks) > 0 {
			msg.Content = blocks
			messages = append(messages, msg)
		}
	}
	req.Messages = messages
}

// IsDeepSeekMissingThinkingError matches only the specific replay error,
// not arbitrary bad requests or unrelated failures.
func IsDeepSeekMissingThinkingError(body string) bool {
	return strings.Contains(body, "The `content[].thinking` in the thinking mode must be passed back to the API.")
}
