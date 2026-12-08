package server

import (
	"bytes"
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strings"
	"time"

	"agy-byom/internal/auth"
	"agy-byom/internal/config"
	"agy-byom/internal/protocol"
	"agy-byom/internal/router"
	"agy-byom/internal/telemetry"
)

const anthropicVersion = "2023-06-01"

func (s *Server) handleGeminiProxy(w http.ResponseWriter, r *http.Request) {
	path := r.URL.Path

	// Model discovery: GET /v1beta/models or GET /models
	if r.Method == http.MethodGet && (path == "/v1beta/models" || path == "/models" || path == "/v1beta/models/" || path == "/models/") {
		s.handleListModels(w, r)
		return
	}

	if r.Method != http.MethodPost {
		writeGeminiError(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}

	requestedModel, action, ok := parseGeminiActionPath(path)
	if !ok {
		writeGeminiError(w, http.StatusNotFound, "unsupported Gemini endpoint: "+path)
		return
	}

	// Read bounded body (32MB max for multimodal image/video uploads)
	rawBody, err := io.ReadAll(io.LimitReader(r.Body, 32<<20))
	if err != nil {
		writeGeminiError(w, http.StatusBadRequest, "failed to read request body")
		return
	}

	cfg := s.store.Get()
	index := router.NewModelIndex(cfg)
	// Support explicit variant effort encoded as "<model>@<effort>" (e.g.
	// "qwen4-max@high"). A literal configured model ID containing '@' wins
	// over suffix stripping so IDs like "foo@bar" stay routable.
	requestedModel, explicitEffort := splitModelEffortSuffixWithIndex(index, requestedModel)
	if shouldPassthroughGeminiWithIndex(r, index, requestedModel) {
		s.handleGeminiUpstreamPassthrough(w, r, rawBody)
		return
	}
	if shouldRejectUnmappedNativeGeminiWithIndex(r, index, requestedModel) {
		writeGeminiError(w, http.StatusNotFound, fmt.Sprintf("unmapped Gemini model %q cannot be routed with the local BYOM credential; choose a configured BYOM model or provide a real Google credential", requestedModel))
		return
	}

	var gReq protocol.GeminiRequest
	if err := json.Unmarshal(rawBody, &gReq); err != nil {
		writeGeminiError(w, http.StatusBadRequest, "invalid Gemini JSON request: "+err.Error())
		return
	}

	// Fast local token estimation for :countTokens
	if action == "countTokens" {
		sig := protocol.ExtractRequestSignals(&gReq)
		writeJSON(w, http.StatusOK, map[string]int{
			"totalTokens": sig.ApproxInputTokens,
		})
		return
	}

	release, err := s.guard.Acquire()
	if err != nil {
		// Local guardrail rejections look identical to upstream quota 429s
		// otherwise; tag them so debug output is unambiguous.
		w.Header().Set("Retry-After", "5")
		writeGeminiError(w, http.StatusTooManyRequests, "[agy-byom local guardrail] "+err.Error())
		return
	}
	defer release()

	sig := protocol.ExtractRequestSignals(&gReq)
	subagentMode := router.NormalizeSubagentMode(sig.SubagentMode)
	plan, err := router.ResolveWithIndex(cfg, index, requestedModel, sig, s.guard)
	if err != nil {
		writeGeminiError(w, http.StatusServiceUnavailable, err.Error())
		return
	}
	// Apply explicit @effort from model picker unless background-guard already
	// lowered it or an explicit subagent route owns the request; carry it onto
	// reasoning fallbacks too so a failover keeps the effort picked in the catalog.
	if explicitEffort != "" && plan.Primary.Reason != "background-guard" && !strings.HasPrefix(plan.Primary.Reason, "subagent:") {
		if plan.Primary.EffortOverride == "" {
			plan.Primary.EffortOverride = explicitEffort
		}
		for i := range plan.Fallbacks {
			if plan.Fallbacks[i].EffortOverride == "" && plan.Fallbacks[i].Model.Reasoning {
				plan.Fallbacks[i].EffortOverride = explicitEffort
			}
		}
	}

	isStream := action == "streamGenerateContent"
	wantSSE := strings.EqualFold(r.URL.Query().Get("alt"), "sse")
	if isStream && !wantSSE {
		// Default to SSE when Accept asks for event-stream
		if strings.Contains(r.Header.Get("Accept"), "text/event-stream") {
			wantSSE = true
		}
	}

	targets := append([]router.ResolvedTarget{plan.Primary}, plan.Fallbacks...)
	reqID := newRequestID()
	start := time.Now()

	var lastErr error
	var lastStatus int
	var skipped []string

	for attemptIdx, target := range targets {
		fallbackUsed := attemptIdx > 0
		if fallbackUsed && !s.guard.AllowProvider(target.Provider.ID) {
			// Breaker open for this fallback: skip it without counting an
			// attempt or recording a failure. The primary (attemptIdx 0) is
			// never skipped: the router already decided it, including the
			// all-breakers-open case. AllowProvider grants a half-open probe
			// slot only when it returns true, and every allowed target below
			// records a terminal outcome (Success/Failure/Neutral) that
			// releases the slot, so the check cannot leak a probe.
			skipped = append(skipped, target.Ref)
			continue
		}
		var statusCode int
		var ttftMs int64
		var usage protocol.UsageSnapshot
		var callErr error
		var accountID string
		approxIn := sig.ApproxInputTokens
		var actualEffort string
		switch target.Provider.API {
		case "openai-compatible":
			statusCode, ttftMs, usage, callErr = s.executeOpenAITarget(r.Context(), w, cfg, &gReq, target, isStream, wantSSE, &actualEffort, approxIn)
		case "openai-responses":
			statusCode, ttftMs, usage, accountID, callErr = s.executeResponsesTargetWithEffort(r.Context(), w, cfg, &gReq, target, isStream, wantSSE, &actualEffort, approxIn)
		case "kiro":
			statusCode, ttftMs, usage, callErr = s.executeKiroTarget(r.Context(), w, &gReq, target, isStream, wantSSE, &actualEffort, approxIn)
		default:
			statusCode, ttftMs, usage, callErr = s.executeAnthropicTarget(r.Context(), w, cfg, &gReq, target, isStream, wantSSE, &actualEffort, approxIn)
		}
		latencyMs := time.Since(start).Milliseconds()
		routeReason := target.Reason
		if len(skipped) > 0 {
			routeReason += " (breaker-skipped: " + strings.Join(skipped, ", ") + ")"
		}
		if callErr == nil {
			s.guard.RecordSuccess(target.Provider.ID)
			s.telemetry.Record(telemetry.RequestEvent{
				ID:                reqID,
				Timestamp:         time.Now().UTC(),
				RequestedModel:    requestedModel,
				ProviderID:        target.Provider.ID,
				AccountID:         accountID,
				ModelID:           target.Model.ID,
				ModelRef:          target.Ref,
				RouteReason:       routeReason,
				SubagentMode:      subagentMode,
				Effort:            actualEffort,
				Stream:            isStream,
				FallbackUsed:      fallbackUsed,
				StatusCode:        statusCode,
				LatencyMs:         latencyMs,
				TTFTMs:            ttftMs,
				InputTokens:       usage.InputTokens,
				OutputTokens:      usage.OutputTokens,
				CacheReadTokens:   usage.CacheReadTokens,
				CacheCreateTokens: usage.CacheCreationToken,
				CacheUnknown:      usage.CacheUnknown,
				ContextWindow:     target.Model.ContextWindow,
			})
			return
		}

		// Redact any secrets before recording error
		safeErr := redactProviderSecrets(callErr.Error(), target.Provider)
		lastErr = errors.New(safeErr)
		lastStatus = statusCode

		if r.Context().Err() == nil && (statusCode == 0 || statusCode >= 500 || statusCode == http.StatusTooManyRequests ||
			(errors.Is(callErr, errStreamCommitted) && !errors.Is(callErr, context.Canceled))) && !isAccountPoolCooldown(target, callErr) {
			s.guard.RecordFailure(target.Provider.ID, sanitizeTelemetryError(statusCode, safeErr))
		} else {
			// Neutral terminal outcomes (non-retryable 4xx, client cancellation):
			// neither a provider failure nor a success. Still release any
			// half-open probe slot so the provider is not excluded forever.
			s.guard.RecordNeutral(target.Provider.ID)
		}

		recordedStatus := statusCode
		if recordedStatus == 0 {
			recordedStatus = http.StatusBadGateway
		}
		s.telemetry.Record(telemetry.RequestEvent{
			ID:             reqID,
			Timestamp:      time.Now().UTC(),
			RequestedModel: requestedModel,
			ProviderID:     target.Provider.ID,
			AccountID:      accountID,
			ModelID:        target.Model.ID,
			ModelRef:       target.Ref,
			RouteReason:    routeReason,
			SubagentMode:   subagentMode,
			Effort:         actualEffort,
			Stream:         isStream,
			FallbackUsed:   fallbackUsed,
			StatusCode:     recordedStatus,
			LatencyMs:      latencyMs,
			Error:          sanitizeTelemetryError(recordedStatus, safeErr),
		})

		// If headers were already committed to the client stream, we cannot retry/fallback.
		if errors.Is(callErr, errStreamCommitted) {
			return
		}
		// Only fallback on transient/upstream failures, not client 400 validation errors
		if statusCode >= 400 && statusCode < 500 && statusCode != http.StatusTooManyRequests && statusCode != http.StatusRequestTimeout {
			break
		}
	}

	if lastStatus < 400 {
		lastStatus = http.StatusBadGateway
	}
	msg := "all upstream targets failed"
	if lastErr != nil {
		msg = lastErr.Error()
	}
	if len(skipped) > 0 {
		msg += " (skipped, breaker open: " + strings.Join(skipped, ", ") + ")"
	}
	writeGeminiError(w, lastStatus, msg)
}

var errStreamCommitted = errors.New("stream already committed to client")

// isAccountPoolCooldown reports whether a ChatGPT account-pool failure is an
// account cooldown (pool exhausted, or every account 429/usage-limited) rather
// than a provider fault. The account pool already tracks per-account cooldown
// timers; tripping the provider circuit breaker on top would keep rejecting
// requests long after the accounts recover (and `chatgpt reset-cooldown`
// cannot clear the breaker).
func isAccountPoolCooldown(target router.ResolvedTarget, err error) bool {
	if target.Provider.AuthType != "chatgpt-oauth" {
		return false
	}
	var pe *auth.PoolExhaustedError
	if errors.As(err, &pe) {
		return true
	}
	var af *accountUpstreamFailure
	return errors.As(err, &af) && af.Status == http.StatusTooManyRequests
}

// splitModelEffortSuffix separates "<model>@<effort>" picker variants from
// literal model IDs. A configured literal ID containing '@' is never split;
// otherwise the suffix is treated as an effort override only when it names a
// known reasoning effort level.
func splitModelEffortSuffix(cfg config.Config, requestedModel string) (model, effort string) {
	return splitModelEffortSuffixWithIndex(router.NewModelIndex(cfg), requestedModel)
}

func splitModelEffortSuffixWithIndex(index *router.ModelIndex, requestedModel string) (model, effort string) {
	model = strings.TrimSpace(requestedModel)
	at := strings.LastIndex(model, "@")
	if at <= 0 || at >= len(model)-1 {
		return model, ""
	}
	if _, ok := index.ResolveExplicit(model); ok {
		return model, ""
	}
	suffix := strings.ToLower(strings.TrimSpace(model[at+1:]))
	switch suffix {
	case "off", "minimal", "low", "medium", "high", "xhigh", "max", "ultra":
		head := strings.TrimSpace(model[:at])
		if target, ok := splitBYOMEffortMarker(head); ok {
			_, headConfigured := index.ResolveExplicit(head)
			_, targetConfigured := index.ResolveExplicit(target)
			if !headConfigured && targetConfigured {
				return target, suffix
			}
		}
		return head, suffix
	}
	return model, ""
}

// splitBYOMEffortMarker recognizes only the private marker syntax emitted for
// collision-safe catalog URLs. Literal configured IDs continue to win first.
func splitBYOMEffortMarker(head string) (string, bool) {
	const marker = "@~byom"
	at := strings.LastIndex(head, marker)
	if at < 0 {
		return "", false
	}
	tail := head[at+len(marker):]
	if tail == "" {
		return head[:at], true
	}
	if len(tail) < 2 || tail[0] != '-' {
		return "", false
	}
	for i := 1; i < len(tail); i++ {
		if tail[i] < '0' || tail[i] > '9' {
			return "", false
		}
	}
	return head[:at], true
}

func (s *Server) executeAnthropicTarget(
	ctx context.Context,
	w http.ResponseWriter,
	cfg config.Config,
	gReq *protocol.GeminiRequest,
	target router.ResolvedTarget,
	isStream bool,
	wantSSE bool,
	actualEffort *string,
	approxTokens ...int,
) (int, int64, protocol.UsageSnapshot, error) {
	var approxInputTokens int
	if len(approxTokens) > 0 {
		approxInputTokens = approxTokens[0]
	}
	aReq, err := protocol.GeminiToAnthropic(gReq, protocol.TranslateOptions{
		Model:             target.Model,
		Stream:            isStream,
		EffortOverride:    target.EffortOverride,
		PromptCache:       cfg.Routing.PromptCacheControl,
		SkipCache:         target.Reason == "background-guard",
		ApproxInputTokens: approxInputTokens,
	})
	if err != nil {
		return http.StatusBadRequest, 0, protocol.UsageSnapshot{}, err
	}
	var deepSeek *protocol.DeepSeekReplay
	if u, parseErr := url.Parse(target.Provider.BaseURL); parseErr == nil && u.Scheme == "https" && strings.EqualFold(u.Hostname(), "api.deepseek.com") && target.Model.ID == "deepseek-flash" {
		deepSeek = protocol.NewDeepSeekReplay(target.Provider.ID + "/" + target.Model.ID + "\x00" + gReq.SessionID)
		// Keep the configured effort when the generic translator skipped
		// output_config (for example, a tiny background request).
		if aReq.OutputConfig == nil {
			effort := target.EffortOverride
			if effort == "" && gReq.GenerationConfig != nil && gReq.GenerationConfig.ThinkingConfig != nil {
				effort = gReq.GenerationConfig.ThinkingConfig.ThinkingLevel
			}
			if effort == "" || strings.EqualFold(effort, "off") {
				effort = target.Model.Thinking.DefaultLevel
			}
			aReq.OutputConfig = &protocol.AnthropicOutputConfig{Effort: effort}
		}
		deepSeek.Prepare(aReq, gReq)
	}
	if actualEffort != nil {
		*actualEffort = anthropicWireEffort(aReq)
	}

	payload, err := json.Marshal(aReq)
	if err != nil {
		return http.StatusInternalServerError, 0, protocol.UsageSnapshot{}, err
	}

	endpoint := buildAnthropicMessagesURL(target.Provider.BaseURL)
	reqStart := time.Now()

	retries := cfg.Guardrails.MaxRetries
	if retries < 0 {
		retries = 0
	}

	var resp *http.Response
	var reqErr error
	deepSeekRetried := false

	for try := 0; try <= retries; try++ {
		httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(payload))
		if err != nil {
			return http.StatusBadRequest, 0, protocol.UsageSnapshot{}, err
		}
		httpReq.Header.Set("Content-Type", "application/json")
		httpReq.Header.Set("anthropic-version", anthropicVersion)
		if isStream {
			httpReq.Header.Set("Accept", "text/event-stream")
		}
		applyProviderAuth(httpReq, target.Provider)

		resp, reqErr = s.httpClient.Do(httpReq)
		// Keep thinking enabled on every attempt. Only repair completed
		// history with missing replay data, and retry at most once before
		// any response/tool call has been delivered to the client.
		if deepSeek != nil && !deepSeekRetried && reqErr == nil && resp.StatusCode == http.StatusBadRequest {
			errBody, _ := io.ReadAll(io.LimitReader(resp.Body, 8192))
			_ = resp.Body.Close()
			if protocol.IsDeepSeekMissingThinkingError(string(errBody)) && deepSeek.RepairMissingToolHistory(aReq) {
				deepSeekRetried = true
				payload, err = json.Marshal(aReq)
				if err != nil {
					return http.StatusInternalServerError, 0, protocol.UsageSnapshot{}, err
				}
				resp = nil
				try--
				continue
			}
			resp.Body = io.NopCloser(bytes.NewReader(errBody))
		}
		if reqErr == nil && resp.StatusCode < 500 && resp.StatusCode != http.StatusTooManyRequests {
			break
		}
		if resp != nil && (reqErr != nil || try < retries) {
			_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
			_ = resp.Body.Close()
			resp = nil
		}
		if try < retries {
			select {
			case <-ctx.Done():
				return http.StatusGatewayTimeout, 0, protocol.UsageSnapshot{}, ctx.Err()
			case <-time.After(time.Duration(250*(try+1)) * time.Millisecond):
			}
		}
	}

	if reqErr != nil {
		return http.StatusBadGateway, 0, protocol.UsageSnapshot{}, fmt.Errorf("upstream network error (%s): %w", target.Provider.ID, reqErr)
	}
	defer resp.Body.Close()

	if resp.StatusCode >= 400 {
		errBody, _ := io.ReadAll(io.LimitReader(resp.Body, 8192))
		msg := strings.TrimSpace(string(errBody))
		if len(msg) > 400 {
			msg = msg[:400]
		}
		return resp.StatusCode, 0, protocol.UsageSnapshot{}, fmt.Errorf("upstream %s HTTP %d: %s", target.Provider.ID, resp.StatusCode, msg)
	}

	// Unary response
	if !isStream {
		ttft := time.Since(reqStart).Milliseconds()
		var aResp protocol.AnthropicResponse
		if err := json.NewDecoder(io.LimitReader(resp.Body, 32<<20)).Decode(&aResp); err != nil {
			return http.StatusBadGateway, ttft, protocol.UsageSnapshot{}, fmt.Errorf("decode upstream unary response: %w", err)
		}
		gResp, usage := protocol.AnthropicUnaryToGemini(&aResp, target.Ref, protocol.NewToolResponseContext(gReq), deepSeek)
		w.Header().Set("X-BYOM-Provider", target.Provider.ID)
		w.Header().Set("X-BYOM-Model", target.Model.ID)
		w.Header().Set("X-BYOM-Route", target.Reason)
		writeJSON(w, http.StatusOK, gResp)
		return http.StatusOK, ttft, usage, nil
	}

	// Streaming response
	flusher, _ := w.(http.Flusher)
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	w.Header().Set("X-BYOM-Provider", target.Provider.ID)
	w.Header().Set("X-BYOM-Model", target.Model.ID)
	w.Header().Set("X-BYOM-Route", target.Reason)
	if wantSSE {
		w.Header().Set("Content-Type", "text/event-stream")
	} else {
		w.Header().Set("Content-Type", "application/json")
	}
	w.WriteHeader(http.StatusOK)

	var firstChunk bool
	var ttftMs int64
	var arrayStarted bool

	if !wantSSE {
		_, _ = io.WriteString(w, "[")
	}

	usage, streamErr := protocol.StreamAnthropicToGemini(resp.Body, target.Ref, func(chunk *protocol.GeminiResponse) error {
		if !firstChunk {
			firstChunk = true
			ttftMs = time.Since(reqStart).Milliseconds()
		}
		b, err := json.Marshal(chunk)
		if err != nil {
			return err
		}
		if wantSSE {
			if _, err := fmt.Fprintf(w, "data: %s\n\n", b); err != nil {
				return err
			}
		} else {
			if arrayStarted {
				if _, err := io.WriteString(w, ",\n"); err != nil {
					return err
				}
			}
			arrayStarted = true
			if _, err := w.Write(b); err != nil {
				return err
			}
		}
		if flusher != nil {
			flusher.Flush()
		}
		return nil
	}, protocol.NewToolResponseContext(gReq), deepSeek)

	if !wantSSE && streamErr == nil {
		_, _ = io.WriteString(w, "]")
		if flusher != nil {
			flusher.Flush()
		}
	}

	if streamErr != nil {
		return http.StatusOK, ttftMs, usage, fmt.Errorf("%w: %v", errStreamCommitted, streamErr)
	}
	return http.StatusOK, ttftMs, usage, nil
}

func (s *Server) handleListModels(w http.ResponseWriter, _ *http.Request) {
	cfg := s.store.Get()
	list := protocol.GeminiModelList{
		Models: make([]protocol.GeminiModelInfo, 0),
	}
	for _, p := range cfg.Providers {
		if !p.Enabled {
			continue
		}
		for _, m := range p.Models {
			if !m.Enabled {
				continue
			}
			alias := m.Alias
			if alias == "" {
				alias = strings.ToLower(m.ID)
			}
			list.Models = append(list.Models, protocol.GeminiModelInfo{
				Name:                       "models/" + alias,
				DisplayName:                fmt.Sprintf("%s [%s]", m.Name, p.Name),
				Description:                fmt.Sprintf("BYOM via %s (%s) — inputs: %s", p.ID, p.API, strings.Join(m.Inputs, ",")),
				InputTokenLimit:            m.ContextWindow,
				OutputTokenLimit:           m.MaxTokens,
				SupportedGenerationMethods: []string{"generateContent", "streamGenerateContent", "countTokens"},
			})
		}
	}
	writeJSON(w, http.StatusOK, list)
}

func parseGeminiActionPath(path string) (model string, action string, ok bool) {
	// Support:
	//   /v1beta/models/<model>:<action>
	//   /v1/models/<model>:<action>
	//   /models/<model>:<action>
	//   /models/<prefix>/v1beta/models/<model>:<action>
	//   including model IDs containing "models/" (e.g. accounts/fireworks/models/deepseek-v3)
	p := strings.TrimPrefix(path, "/")
	var rest string
	switch {
	case strings.Contains(p, "v1beta/models/"):
		idx := strings.Index(p, "v1beta/models/")
		rest = p[idx+len("v1beta/models/"):]
	case strings.Contains(p, "v1/models/"):
		idx := strings.Index(p, "v1/models/")
		rest = p[idx+len("v1/models/"):]
	case strings.HasPrefix(p, "models/"):
		rest = strings.TrimPrefix(p, "models/")
	default:
		idx := strings.Index(p, "models/")
		if idx < 0 {
			return "", "", false
		}
		rest = p[idx+len("models/"):]
	}
	colon := strings.LastIndex(rest, ":")
	if colon <= 0 || colon == len(rest)-1 {
		return "", "", false
	}
	model = strings.TrimSpace(rest[:colon])
	action = strings.TrimSpace(rest[colon+1:])
	switch action {
	case "generateContent", "streamGenerateContent", "countTokens":
		return model, action, true
	default:
		return "", "", false
	}
}

func hasVersionedOrOpenAISuffix(baseURL string) bool {
	low := strings.ToLower(strings.TrimRight(strings.TrimSpace(baseURL), "/"))
	for _, suf := range []string{"/v1", "/v2", "/v3", "/v4", "/v1beta", "/v1beta/openai", "/openai"} {
		if strings.HasSuffix(low, suf) {
			return true
		}
	}
	return false
}

func buildAnthropicMessagesURL(baseURL string) string {
	b := strings.TrimRight(strings.TrimSpace(baseURL), "/")
	if strings.HasSuffix(b, "/v1/messages") {
		return b
	}
	if strings.HasSuffix(b, "/v1") {
		return b + "/messages"
	}
	return b + "/v1/messages"
}

func buildOpenAIChatURL(baseURL string) string {
	b := strings.TrimRight(strings.TrimSpace(baseURL), "/")
	if strings.HasSuffix(b, "/chat/completions") {
		return b
	}
	if hasVersionedOrOpenAISuffix(b) {
		return b + "/chat/completions"
	}
	return b + "/v1/chat/completions"
}

func (s *Server) executeOpenAITarget(
	ctx context.Context,
	w http.ResponseWriter,
	cfg config.Config,
	gReq *protocol.GeminiRequest,
	target router.ResolvedTarget,
	isStream bool,
	wantSSE bool,
	actualEffort *string,
	approxTokens ...int,
) (int, int64, protocol.UsageSnapshot, error) {
	var approxInputTokens int
	if len(approxTokens) > 0 {
		approxInputTokens = approxTokens[0]
	}
	oReq, err := protocol.GeminiToOpenAI(gReq, protocol.TranslateOptions{
		Model:             target.Model,
		Stream:            isStream,
		EffortOverride:    target.EffortOverride,
		ApproxInputTokens: approxInputTokens,
	})
	if err != nil {
		return http.StatusBadRequest, 0, protocol.UsageSnapshot{}, err
	}
	if actualEffort != nil {
		*actualEffort = strings.ToLower(strings.TrimSpace(oReq.ReasoningEffort))
	}
	payload, err := json.Marshal(oReq)
	if err != nil {
		return http.StatusInternalServerError, 0, protocol.UsageSnapshot{}, err
	}

	endpoint := buildOpenAIChatURL(target.Provider.BaseURL)
	reqStart := time.Now()
	retries := max(0, cfg.Guardrails.MaxRetries)

	var resp *http.Response
	var reqErr error
	for try := 0; try <= retries; try++ {
		httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(payload))
		if err != nil {
			return http.StatusBadRequest, 0, protocol.UsageSnapshot{}, err
		}
		httpReq.Header.Set("Content-Type", "application/json")
		if isStream {
			httpReq.Header.Set("Accept", "text/event-stream")
		}
		// OpenAI-compatible endpoints default to Bearer when AuthType is unset,
		// while preserving explicit apiKey (x-api-key) or none.
		p := target.Provider
		if p.AuthType == "" {
			p.AuthType = "bearer"
		}
		applyProviderAuth(httpReq, p)

		resp, reqErr = s.httpClient.Do(httpReq)
		if reqErr == nil && resp.StatusCode < 500 && resp.StatusCode != http.StatusTooManyRequests {
			break
		}
		if resp != nil && (reqErr != nil || try < retries) {
			_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
			_ = resp.Body.Close()
			resp = nil
		}
		if try < retries {
			select {
			case <-ctx.Done():
				return http.StatusGatewayTimeout, 0, protocol.UsageSnapshot{}, ctx.Err()
			case <-time.After(time.Duration(250*(try+1)) * time.Millisecond):
			}
		}
	}
	if reqErr != nil {
		return http.StatusBadGateway, 0, protocol.UsageSnapshot{}, fmt.Errorf("upstream network error (%s): %w", target.Provider.ID, reqErr)
	}
	defer resp.Body.Close()

	if resp.StatusCode >= 400 {
		errBody, _ := io.ReadAll(io.LimitReader(resp.Body, 8192))
		msg := strings.TrimSpace(string(errBody))
		if len(msg) > 400 {
			msg = msg[:400]
		}
		return resp.StatusCode, 0, protocol.UsageSnapshot{}, fmt.Errorf("upstream %s HTTP %d: %s", target.Provider.ID, resp.StatusCode, msg)
	}

	if !isStream {
		ttft := time.Since(reqStart).Milliseconds()
		var oResp protocol.OpenAIResponse
		if err := json.NewDecoder(io.LimitReader(resp.Body, 32<<20)).Decode(&oResp); err != nil {
			return http.StatusBadGateway, ttft, protocol.UsageSnapshot{}, fmt.Errorf("decode openai unary response: %w", err)
		}
		if err := protocol.ValidateOpenAIUnary(&oResp); err != nil {
			return http.StatusBadGateway, ttft, protocol.UsageSnapshot{}, err
		}
		gResp, usage := protocol.OpenAIUnaryToGemini(&oResp, target.Ref, protocol.NewToolResponseContext(gReq))
		w.Header().Set("X-BYOM-Provider", target.Provider.ID)
		w.Header().Set("X-BYOM-Model", target.Model.ID)
		w.Header().Set("X-BYOM-Route", target.Reason)
		writeJSON(w, http.StatusOK, gResp)
		return http.StatusOK, ttft, usage, nil
	}

	return s.writeGeminiStreamResponse(w, reqStart, wantSSE, target, func(emit func(*protocol.GeminiResponse) error) (protocol.UsageSnapshot, error) {
		return protocol.StreamOpenAIToGemini(resp.Body, target.Ref, emit, protocol.NewToolResponseContext(gReq))
	})
}

func buildOpenAIResponsesURL(baseURL string) string {
	b := strings.TrimRight(strings.TrimSpace(baseURL), "/")
	if strings.HasSuffix(b, "/responses") {
		return b
	}
	if hasVersionedOrOpenAISuffix(b) {
		return b + "/responses"
	}
	return b + "/v1/responses"
}

func isOfficialOpenAIBase(baseURL string) bool {
	u, err := url.Parse(strings.TrimSpace(baseURL))
	if err != nil {
		return false
	}
	return strings.EqualFold(u.Host, "api.openai.com")
}

func derivePromptCacheKey(providerID, modelID, subagentMode string) string {
	identity := providerID + ":" + modelID
	if mode := router.NormalizeSubagentMode(subagentMode); mode != "" {
		identity += ":subagent:" + mode
	}
	sum := sha256.Sum256([]byte(identity))
	return "agy-byom-" + hex.EncodeToString(sum[:8])
}

func shouldClampResponsesEffort(reason string) bool {
	switch reason {
	case "fallback", "breaker-failover", "background-guard", "multimodal-reroute", "default":
		return true
	default:
		return strings.HasPrefix(reason, "tier:")
	}
}

func (s *Server) executeResponsesTarget(
	ctx context.Context,
	w http.ResponseWriter,
	cfg config.Config,
	gReq *protocol.GeminiRequest,
	target router.ResolvedTarget,
	isStream bool,
	wantSSE bool,
	approxTokens ...int,
) (int, int64, protocol.UsageSnapshot, string, string, error) {
	var actualEffort string
	status, ttft, usage, accountID, err := s.executeResponsesTargetWithEffort(ctx, w, cfg, gReq, target, isStream, wantSSE, &actualEffort, approxTokens...)
	return status, ttft, usage, accountID, actualEffort, err
}

func (s *Server) executeResponsesTargetWithEffort(
	ctx context.Context,
	w http.ResponseWriter,
	cfg config.Config,
	gReq *protocol.GeminiRequest,
	target router.ResolvedTarget,
	isStream bool,
	wantSSE bool,
	actualEffort *string,
	approxTokens ...int,
) (int, int64, protocol.UsageSnapshot, string, error) {
	var approxInputTokens int
	if len(approxTokens) > 0 {
		approxInputTokens = approxTokens[0]
	}
	if target.Provider.AuthType != "chatgpt-oauth" {
		status, ttft, usage, err := s.executeResponsesOnce(ctx, w, cfg, gReq, target, isStream, wantSSE, auth.TokenInfo{}, false, approxInputTokens, actualEffort)
		return status, ttft, usage, "", err
	}

	// ChatGPT subscription: rotate across the account pool. Per-account
	// cooldowns absorb 429/auth failures WITHOUT tripping the provider
	// breaker while another account can still serve the request.
	excludeIDs := make(map[string]bool)
	var lastStatus int
	var lastErr error
	for attempt := 0; attempt < 32; attempt++ {
		ti, terr := s.siwc.SelectPoolCandidate(ctx, target.Provider.AccountID, target.Model.ID, excludeIDs)
		if terr != nil {
			var pe *auth.PoolExhaustedError
			if errors.As(terr, &pe) && (lastStatus == http.StatusTooManyRequests || len(excludeIDs) == 0) {
				// All accounts cooling down: surface 429 + earliest reset.
				return http.StatusTooManyRequests, 0, protocol.UsageSnapshot{}, "", pe
			}
			if len(excludeIDs) > 0 && lastErr != nil {
				// Every candidate failed this request: surface the last real
				// upstream error (keeps single-account 401 semantics).
				return lastStatus, 0, protocol.UsageSnapshot{}, "", lastErr
			}
			if errors.As(terr, &pe) {
				return http.StatusTooManyRequests, 0, protocol.UsageSnapshot{}, "", pe
			}
			return http.StatusUnauthorized, 0, protocol.UsageSnapshot{}, "", terr
		}
		status, ttft, usage, err := s.executeResponsesOnce(ctx, w, cfg, gReq, target, isStream, wantSSE, ti, true, approxInputTokens, actualEffort)
		if err == nil {
			s.siwc.MarkAccountSuccess(ti.Account.ID, target.Model.ID)
			return status, ttft, usage, ti.Account.ID, nil
		}
		if errors.Is(err, errStreamCommitted) || ctx.Err() != nil {
			// Headers already sent (or client gone): no failover possible.
			return status, ttft, usage, ti.Account.ID, err
		}
		lastStatus, lastErr = status, err
		var af *accountUpstreamFailure
		if errors.As(err, &af) {
			shouldFailover, _ := s.siwc.MarkAccountFailed(ti.Account.ID, target.Model.ID, af.Status, af.Body, af.RetryAfter)
			if !shouldFailover {
				// Request-scoped error (bad payload): identical on every
				// account — do not penalize or rotate.
				return status, ttft, usage, ti.Account.ID, err
			}
		} else {
			// Local failure (translation, decode): not the account's fault.
			return status, ttft, usage, ti.Account.ID, err
		}
		excludeIDs[ti.Account.ID] = true
	}
	if lastErr == nil {
		lastErr = errors.New("ChatGPT account pool exhausted")
		lastStatus = http.StatusTooManyRequests
	}
	return lastStatus, 0, protocol.UsageSnapshot{}, "", lastErr
}

// accountUpstreamFailure carries the raw upstream error body so the pool can
// classify cooldowns (Codex usage_limit_reached resets, Retry-After, …).
type accountUpstreamFailure struct {
	Status     int
	Body       []byte
	RetryAfter string
	Err        error
}

func (e *accountUpstreamFailure) Error() string { return e.Err.Error() }
func (e *accountUpstreamFailure) Unwrap() error { return e.Err }

// executeResponsesOnce performs ONE upstream attempt for a resolved token.
// For subscription accounts ti is the selected pool account; for plain
// openai-responses providers ti is zero and isSIWC is false.
func (s *Server) executeResponsesOnce(
	ctx context.Context,
	w http.ResponseWriter,
	cfg config.Config,
	gReq *protocol.GeminiRequest,
	target router.ResolvedTarget,
	isStream bool,
	wantSSE bool,
	ti auth.TokenInfo,
	isSIWC bool,
	approxInputTokens int,
	actualEffort *string,
) (int, int64, protocol.UsageSnapshot, error) {
	officialOpenAI := isSIWC || isOfficialOpenAIBase(target.Provider.BaseURL)
	subagentMode := ""
	if cfg.Routing.SubagentRoutingActive() {
		subagentMode = router.NormalizeSubagentMode(target.SubagentMode)
	}
	promptCacheKey := derivePromptCacheKey(target.Provider.ID, target.Model.ID, subagentMode)

	prov := target.Provider
	// The account's auth mode decides both the request dialect (Codex
	// backend vs SIWC) and the endpoint.
	var siwcToken, codexAccountID string
	isCodex := false
	if isSIWC {
		isCodex = ti.AuthMode == auth.AuthModeCodex
		siwcToken = ti.AccessToken
		codexAccountID = ti.ChatGPTAccountID
	}

	// OpenAI's official /v1/responses endpoint streams reliably and returns
	// full usage + encrypted reasoning on response.completed.
	rReq, err := protocol.GeminiToResponses(gReq, protocol.ResponsesOptions{
		TranslateOptions: protocol.TranslateOptions{
			Model:             target.Model,
			Stream:            isStream,
			EffortOverride:    target.EffortOverride,
			PromptCache:       cfg.Routing.PromptCacheControl,
			SkipCache:         target.Reason == "background-guard",
			PromptCacheKey:    promptCacheKey,
			ApproxInputTokens: approxInputTokens,
		},
		OfficialOpenAI:   officialOpenAI,
		Subscription:     isSIWC && !isCodex,
		CodexBackend:     isCodex,
		ClampToSupported: shouldClampResponsesEffort(target.Reason),
	})
	if err != nil {
		return http.StatusBadRequest, 0, protocol.UsageSnapshot{}, err
	}
	if actualEffort != nil {
		*actualEffort = ""
		if rReq.Reasoning != nil {
			*actualEffort = strings.ToLower(strings.TrimSpace(rReq.Reasoning.Effort))
		}
	}
	payload, err := json.Marshal(rReq)
	if err != nil {
		return http.StatusInternalServerError, 0, protocol.UsageSnapshot{}, err
	}

	endpoint := buildOpenAIResponsesURL(prov.BaseURL)
	if isSIWC {
		prov.AuthType = "bearer"
		prov.APIKey = config.NewSecret(siwcToken)
		if isCodex {
			endpoint = s.siwc.CodexResponsesURL()
		} else {
			// The resource URL embeds the version prefix already (…/v1).
			endpoint = strings.TrimRight(s.siwc.ResourceURL(), "/") + "/responses"
		}
	} else if prov.AuthType == "" {
		prov.AuthType = "bearer"
	}

	reqStart := time.Now()
	retries := max(0, cfg.Guardrails.MaxRetries)
	if isSIWC {
		// Account rotation handles transient failures; retrying the same
		// rate-limited account only burns quota.
		retries = 0
	}
	refreshedOn401 := false
	var resp *http.Response
	var reqErr error
	for try := 0; ; try++ {
		httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(payload))
		if err != nil {
			return http.StatusBadRequest, 0, protocol.UsageSnapshot{}, err
		}
		httpReq.Header.Set("Content-Type", "application/json")
		if isStream || isCodex {
			httpReq.Header.Set("Accept", "text/event-stream")
		}
		if isCodex {
			auth.ApplyCodexHeaders(httpReq, codexAccountID, promptCacheKey)
		}
		applyProviderAuth(httpReq, prov)

		resp, reqErr = s.httpClient.Do(httpReq)
		// A subscription token can be revoked server-side before its stated
		// expiry: force one refresh-token exchange and retry a single time.
		if reqErr == nil && resp.StatusCode == http.StatusUnauthorized && isSIWC && !refreshedOn401 {
			refreshedOn401 = true
			_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
			_ = resp.Body.Close()
			resp = nil
			rti, terr := s.siwc.RefreshTokenForAccount(ctx, ti.Account.ID, siwcToken)
			if terr != nil {
				if isSIWC {
					return http.StatusUnauthorized, 0, protocol.UsageSnapshot{}, &accountUpstreamFailure{Status: http.StatusUnauthorized, Err: terr}
				}
				return http.StatusUnauthorized, 0, protocol.UsageSnapshot{}, terr
			}
			siwcToken = rti.AccessToken
			codexAccountID = rti.ChatGPTAccountID
			prov.APIKey = config.NewSecret(siwcToken)
			try-- // the auth retry does not consume an upstream retry slot
			continue
		}
		if (reqErr == nil && resp.StatusCode < 500 && resp.StatusCode != http.StatusTooManyRequests) || try >= retries {
			break
		}
		if resp != nil {
			_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
			_ = resp.Body.Close()
			resp = nil
		}
		select {
		case <-ctx.Done():
			return http.StatusGatewayTimeout, 0, protocol.UsageSnapshot{}, ctx.Err()
		case <-time.After(time.Duration(250*(try+1)) * time.Millisecond):
		}
	}
	if reqErr != nil {
		netErr := fmt.Errorf("upstream network error (%s): %w", target.Provider.ID, reqErr)
		if isSIWC {
			return http.StatusBadGateway, 0, protocol.UsageSnapshot{}, &accountUpstreamFailure{Status: 0, Err: netErr}
		}
		return http.StatusBadGateway, 0, protocol.UsageSnapshot{}, netErr
	}
	defer resp.Body.Close()

	if resp.StatusCode >= 400 {
		errBody, _ := io.ReadAll(io.LimitReader(resp.Body, 8192))
		if isSIWC {
			return resp.StatusCode, 0, protocol.UsageSnapshot{}, &accountUpstreamFailure{
				Status:     resp.StatusCode,
				Body:       errBody,
				RetryAfter: resp.Header.Get("Retry-After"),
				Err:        auth.FormatSIWCError(resp.StatusCode, errBody),
			}
		}
		msg := strings.TrimSpace(string(errBody))
		if len(msg) > 400 {
			msg = msg[:400]
		}
		return resp.StatusCode, 0, protocol.UsageSnapshot{}, fmt.Errorf("upstream %s HTTP %d: %s", target.Provider.ID, resp.StatusCode, msg)
	}

	if !isStream {
		ttft := time.Since(reqStart).Milliseconds()
		var rResp *protocol.ResponsesObject
		if isCodex {
			// The Codex backend always streams, even for unary callers.
			collected, cerr := protocol.CollectResponsesSSE(resp.Body)
			if cerr != nil {
				return http.StatusBadGateway, ttft, protocol.UsageSnapshot{}, fmt.Errorf("collect codex responses stream: %w", cerr)
			}
			rResp = collected
		} else {
			var obj protocol.ResponsesObject
			if err := json.NewDecoder(io.LimitReader(resp.Body, 32<<20)).Decode(&obj); err != nil {
				return http.StatusBadGateway, ttft, protocol.UsageSnapshot{}, fmt.Errorf("decode responses unary payload: %w", err)
			}
			rResp = &obj
		}
		gResp, usage, cerr := protocol.ResponsesUnaryToGemini(rResp, target.Ref, officialOpenAI, protocol.NewToolResponseContext(gReq))
		if cerr != nil {
			return http.StatusBadGateway, ttft, usage, cerr
		}
		if isSIWC {
			w.Header().Set("X-BYOM-Account", ti.Account.ID)
		}
		w.Header().Set("X-BYOM-Provider", target.Provider.ID)
		w.Header().Set("X-BYOM-Model", target.Model.ID)
		w.Header().Set("X-BYOM-Route", target.Reason)
		writeJSON(w, http.StatusOK, gResp)
		return http.StatusOK, ttft, usage, nil
	}

	if isSIWC {
		w.Header().Set("X-BYOM-Account", ti.Account.ID)
	}
	status, ttft, usage, err := s.writeGeminiStreamResponse(w, reqStart, wantSSE, target, func(emit func(*protocol.GeminiResponse) error) (protocol.UsageSnapshot, error) {
		return protocol.StreamResponsesToGemini(resp.Body, target.Ref, officialOpenAI, emit, protocol.NewToolResponseContext(gReq))
	})
	return status, ttft, usage, err
}

func (s *Server) writeGeminiStreamResponse(
	w http.ResponseWriter,
	reqStart time.Time,
	wantSSE bool,
	target router.ResolvedTarget,
	run func(emit func(*protocol.GeminiResponse) error) (protocol.UsageSnapshot, error),
) (int, int64, protocol.UsageSnapshot, error) {
	flusher, _ := w.(http.Flusher)
	var firstChunk bool
	var ttftMs int64
	var arrayStarted bool
	commit := func() {
		w.Header().Set("Cache-Control", "no-cache")
		w.Header().Set("Connection", "keep-alive")
		w.Header().Set("X-BYOM-Provider", target.Provider.ID)
		w.Header().Set("X-BYOM-Model", target.Model.ID)
		w.Header().Set("X-BYOM-Route", target.Reason)
		if wantSSE {
			w.Header().Set("Content-Type", "text/event-stream")
		} else {
			w.Header().Set("Content-Type", "application/json")
		}
		w.WriteHeader(http.StatusOK)
		if !wantSSE {
			_, _ = io.WriteString(w, "[")
		}
	}
	usage, streamErr := run(func(chunk *protocol.GeminiResponse) error {
		if !firstChunk {
			firstChunk = true
			ttftMs = time.Since(reqStart).Milliseconds()
			// Nothing may be written to the client before the first chunk:
			// a stream that dies before producing anything (empty/garbage
			// upstream SSE) must stay uncommitted so the proxy loop can
			// record the failure and try the next fallback target.
			commit()
		}
		b, err := json.Marshal(chunk)
		if err != nil {
			return err
		}
		if wantSSE {
			if _, err := fmt.Fprintf(w, "data: %s\n\n", b); err != nil {
				return err
			}
		} else {
			if arrayStarted {
				if _, err := io.WriteString(w, ",\n"); err != nil {
					return err
				}
			}
			arrayStarted = true
			if _, err := w.Write(b); err != nil {
				return err
			}
		}
		if flusher != nil {
			flusher.Flush()
		}
		return nil
	})
	if streamErr == nil && !firstChunk {
		// A translator that succeeds without emitting anything must still
		// produce a well-formed response (headers plus an empty JSON array
		// or an empty event stream), exactly as before the deferred commit.
		commit()
	}
	if !wantSSE && streamErr == nil {
		_, _ = io.WriteString(w, "]")
		if flusher != nil {
			flusher.Flush()
		}
	}
	if streamErr != nil {
		if !firstChunk {
			// Failed before any client bytes were written: report the
			// failure without errStreamCommitted so fallback stays possible,
			// and drop the account header staged for this attempt so it
			// cannot leak onto a later fallback's response.
			w.Header().Del("X-BYOM-Account")
			return http.StatusBadGateway, ttftMs, usage, streamErr
		}
		return http.StatusOK, ttftMs, usage, fmt.Errorf("%w: %v", errStreamCommitted, streamErr)
	}
	return http.StatusOK, ttftMs, usage, nil
}

func applyProviderAuth(req *http.Request, p config.ProviderConfig) {
	// Apply custom headers first so explicit AuthType / APIKey cannot be silently overridden.
	for k, v := range p.CustomHeaders {
		tk := strings.TrimSpace(k)
		if tk == "" || strings.EqualFold(tk, "host") || strings.EqualFold(tk, "content-length") {
			continue
		}
		req.Header.Set(tk, v)
	}
	key := p.APIKey.Expose()
	if key != "" {
		switch p.AuthType {
		case "bearer":
			req.Header.Set("Authorization", "Bearer "+key)
		case "none":
			// no auth header
		default:
			req.Header.Set("x-api-key", key)
		}
	}
}

func redactProviderSecrets(input string, p config.ProviderConfig) string {
	secrets := make([]config.SecretString, 0, 1+len(p.CustomHeaders))
	secrets = append(secrets, p.APIKey)
	for _, v := range p.CustomHeaders {
		if len(strings.TrimSpace(v)) >= 6 {
			secrets = append(secrets, config.NewSecret(v))
		}
	}
	return config.RedactText(input, secrets...)
}

// sanitizeTelemetryError strips echoed upstream request/JSON bodies before persisting
// errors to metrics.json so prompt or tool content never leaks into telemetry.
func sanitizeTelemetryError(statusCode int, safeErr string) string {
	if safeErr == "" {
		return ""
	}
	if strings.Contains(safeErr, "stream already committed") {
		return "stream interrupted mid-response"
	}
	if strings.Contains(safeErr, "upstream network error") {
		return "upstream network error"
	}
	if statusCode >= 400 {
		return fmt.Sprintf("upstream HTTP %d", statusCode)
	}
	if len(safeErr) > 120 {
		return safeErr[:120]
	}
	return safeErr
}

func shouldRejectUnmappedNativeGemini(r *http.Request, cfg config.Config, requestedModel string) bool {
	return shouldRejectUnmappedNativeGeminiWithIndex(r, router.NewModelIndex(cfg), requestedModel)
}

func shouldRejectUnmappedNativeGeminiWithIndex(r *http.Request, index *router.ModelIndex, requestedModel string) bool {
	model := strings.ToLower(strings.TrimSpace(requestedModel))
	if !strings.HasPrefix(model, "gemini-") || index.IsExplicitlyConfigured(requestedModel) {
		return false
	}
	if strings.TrimSpace(r.Header.Get("x-goog-api-key")) == "agy-byom-local" ||
		strings.TrimSpace(r.URL.Query().Get("key")) == "agy-byom-local" {
		return true
	}
	authHdr := strings.TrimSpace(r.Header.Get("Authorization"))
	return len(authHdr) > len("bearer ") && strings.EqualFold(authHdr[:len("bearer ")], "bearer ") &&
		strings.TrimSpace(authHdr[len("bearer "):]) == "agy-byom-local"
}

func shouldPassthroughGemini(r *http.Request, cfg config.Config, requestedModel string) bool {
	return shouldPassthroughGeminiWithIndex(r, router.NewModelIndex(cfg), requestedModel)
}

func shouldPassthroughGeminiWithIndex(r *http.Request, index *router.ModelIndex, requestedModel string) bool {
	if index.IsExplicitlyConfigured(requestedModel) {
		return false
	}
	if key := strings.TrimSpace(r.Header.Get("x-goog-api-key")); key != "" && key != "agy-byom-local" {
		return true
	}
	if qk := strings.TrimSpace(r.URL.Query().Get("key")); qk != "" && qk != "agy-byom-local" {
		return true
	}
	authHdr := strings.TrimSpace(r.Header.Get("Authorization"))
	if len(authHdr) > len("bearer ") && strings.EqualFold(authHdr[:len("bearer ")], "bearer ") {
		tok := strings.TrimSpace(authHdr[len("bearer "):])
		if tok != "" && tok != "agy-byom-local" {
			return true
		}
	}
	return false
}

func anthropicWireEffort(req *protocol.AnthropicRequest) string {
	if req == nil || req.Thinking == nil || strings.EqualFold(req.Thinking.Type, "disabled") {
		return ""
	}
	if req.OutputConfig != nil {
		if effort := strings.ToLower(strings.TrimSpace(req.OutputConfig.Effort)); effort != "" {
			return effort
		}
	}
	if strings.EqualFold(req.Thinking.Type, "enabled") && req.Thinking.BudgetTokens > 0 {
		return fmt.Sprintf("budget-%d", req.Thinking.BudgetTokens)
	}
	return ""
}

func (s *Server) handleGeminiUpstreamPassthrough(w http.ResponseWriter, r *http.Request, rawBody []byte) {
	base := strings.TrimRight(s.geminiUpstreamURL, "/")
	if base == "" {
		base = "https://generativelanguage.googleapis.com"
	}
	targetURL := base + r.URL.RequestURI()
	req, err := http.NewRequestWithContext(r.Context(), r.Method, targetURL, bytes.NewReader(rawBody))
	if err != nil {
		writeGeminiError(w, http.StatusBadGateway, "upstream request error: "+err.Error())
		return
	}
	copyForwardHeaders(req.Header, r.Header, true)
	resp, err := s.httpClient.Do(req)
	if err != nil {
		writeGeminiError(w, http.StatusBadGateway, "upstream error: "+err.Error())
		return
	}
	defer resp.Body.Close()

	copyResponseHeaders(w.Header(), resp.Header, false)
	w.WriteHeader(resp.StatusCode)
	flusher, canFlush := w.(http.Flusher)
	buf := make([]byte, 16*1024)
	for {
		n, rerr := resp.Body.Read(buf)
		if n > 0 {
			if _, werr := w.Write(buf[:n]); werr != nil {
				return
			}
			if canFlush {
				flusher.Flush()
			}
		}
		if rerr != nil {
			return
		}
	}
}

func writeGeminiError(w http.ResponseWriter, code int, msg string) {
	status := "INTERNAL"
	switch code {
	case http.StatusBadRequest:
		status = "INVALID_ARGUMENT"
	case http.StatusUnauthorized, http.StatusForbidden:
		status = "PERMISSION_DENIED"
	case http.StatusNotFound:
		status = "NOT_FOUND"
	case http.StatusTooManyRequests:
		status = "RESOURCE_EXHAUSTED"
	case http.StatusServiceUnavailable, http.StatusBadGateway, http.StatusGatewayTimeout:
		status = "UNAVAILABLE"
	}
	writeJSON(w, code, map[string]any{
		"error": map[string]any{
			"code":    code,
			"message": msg,
			"status":  status,
		},
	})
}

func newRequestID() string {
	var b [6]byte
	_, _ = rand.Read(b[:])
	return "req_" + hex.EncodeToString(b[:])
}
