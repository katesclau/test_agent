package openaiadapter

import (
	"context"
	"encoding/json"
	"fmt"
	"iter"
	"strings"

	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/option"
	"github.com/openai/openai-go/v3/packages/param"
	"google.golang.org/adk/model"
	"google.golang.org/genai"
)

// OpenAIModelAdapter implements the model.LLM interface for OpenAI models.
type OpenAIModelAdapter struct {
	client    openai.Client
	modelName string
}

// NewModel returns a model.LLM backed by the OpenAI Chat Completions API.
// It mirrors the Gemini constructor so existing examples can swap it in.
func NewModel(ctx context.Context, modelName string, cfg *genai.ClientConfig) (model.LLM, error) {
	apiKey := ""
	if cfg != nil {
		apiKey = cfg.APIKey
	}
	if apiKey == "" {
		return nil, fmt.Errorf("OPENAI_API_KEY is required")
	}
	if strings.TrimSpace(modelName) == "" {
		modelName = "gpt-4o-mini"
	}

	client := openai.NewClient(option.WithAPIKey(apiKey))
	return &OpenAIModelAdapter{
		client:    client,
		modelName: modelName,
	}, nil
}

func (a *OpenAIModelAdapter) Name() string {
	return a.modelName
}

// GenerateContent implements model.LLM with basic text and streaming support.
// Tool calling support can be added later if needed.
func (a *OpenAIModelAdapter) GenerateContent(
	ctx context.Context,
	req *model.LLMRequest,
	stream bool,
) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		messages := convertContentsToOpenAIMessages(req.Contents)

		modelName := a.modelName
		if strings.TrimSpace(req.Model) != "" {
			modelName = req.Model
		}

		openaiReq := openai.ChatCompletionNewParams{
			Model:    modelName,
			Messages: messages,
		}

		// Map a small subset of config commonly used in examples.
		if req.Config != nil {
			if req.Config.Temperature != nil {
				openaiReq.Temperature = param.NewOpt(float64(*req.Config.Temperature))
			}
			if req.Config.TopP != nil {
				openaiReq.TopP = param.NewOpt(float64(*req.Config.TopP))
			}
			if req.Config.MaxOutputTokens > 0 {
				openaiReq.MaxCompletionTokens = param.NewOpt(int64(req.Config.MaxOutputTokens))
			}
			// Stop sequences are ignored for simplicity in this minimal adapter
		}

		if stream {
			streamResp := a.client.Chat.Completions.NewStreaming(ctx, openaiReq)
			for streamResp.Next() {
				event := streamResp.Current()
				if len(event.Choices) == 0 {
					continue
				}
				choice := event.Choices[0]

				content := &genai.Content{
					Role:  "model",
					Parts: []*genai.Part{},
				}
				if delta := choice.Delta.Content; delta != "" {
					content.Parts = append(content.Parts, &genai.Part{Text: delta})
				}

				// Emit partials as they arrive
				if len(content.Parts) > 0 {
					if !yield(&model.LLMResponse{
						Partial: true,
						Content: content,
					}, nil) {
						return
					}
				}

				if choice.FinishReason != "" {
					if !yield(&model.LLMResponse{
						TurnComplete: true,
						FinishReason: mapFinishReason(choice.FinishReason),
					}, nil) {
						return
					}
				}
			}
			if err := streamResp.Err(); err != nil {
				yield(nil, fmt.Errorf("stream error: %w", err))
			}
			return
		}

		// Non-streaming
		completion, err := a.client.Chat.Completions.New(ctx, openaiReq)
		if err != nil {
			yield(nil, fmt.Errorf("failed to create completion: %w", err))
			return
		}
		resp := convertFromOpenAICompletion(completion)
		resp.TurnComplete = true
		yield(resp, nil)
	}
}

// convertContentsToOpenAIMessages flattens genai contents into OpenAI messages.
func convertContentsToOpenAIMessages(contents []*genai.Content) []openai.ChatCompletionMessageParamUnion {
	msgs := make([]openai.ChatCompletionMessageParamUnion, 0, len(contents))
	for _, c := range contents {
		if c == nil {
			continue
		}
		role := strings.ToLower(strings.TrimSpace(c.Role))
		switch role {
		case "assistant", "model":
			role = "assistant"
		case "system":
			role = "system"
		default:
			role = "user"
		}
		text := joinTextParts(c.Parts)
		if text == "" {
			continue
		}
		switch role {
		case "system":
			msgs = append(msgs, openai.SystemMessage(text))
		case "assistant":
			msgs = append(msgs, openai.ChatCompletionMessageParamOfAssistant(text))
		default:
			msgs = append(msgs, openai.UserMessage(text))
		}
	}
	return msgs
}

func joinTextParts(parts []*genai.Part) string {
	var b strings.Builder
	for _, p := range parts {
		if p == nil {
			continue
		}
		if p.Text != "" {
			if b.Len() > 0 {
				b.WriteString("\n")
			}
			b.WriteString(p.Text)
		}
		// Ignore non-text parts in this minimal adapter
	}
	return b.String()
}

func convertFromOpenAICompletion(c *openai.ChatCompletion) *model.LLMResponse {
	out := &model.LLMResponse{}
	if c == nil || len(c.Choices) == 0 {
		return out
	}
	msg := c.Choices[0].Message
	content := &genai.Content{
		Role:  "model",
		Parts: []*genai.Part{},
	}
	if msg.Content != "" {
		content.Parts = append(content.Parts, &genai.Part{Text: msg.Content})
	}
	// Map tool calls (if any) minimally into function calls
	for _, tc := range msg.ToolCalls {
		if tc.Type != "function" {
			continue
		}
		var args map[string]any
		if tc.Function.Arguments != "" {
			_ = json.Unmarshal([]byte(tc.Function.Arguments), &args)
		}
		content.Parts = append(content.Parts, &genai.Part{
			FunctionCall: &genai.FunctionCall{
				Name: tc.Function.Name,
				Args: args,
				ID:   tc.ID,
			},
		})
	}
	if len(content.Parts) > 0 {
		out.Content = content
	}
	out.FinishReason = mapFinishReason(c.Choices[0].FinishReason)
	return out
}

func mapFinishReason(fr string) genai.FinishReason {
	switch fr {
	case "stop":
		return genai.FinishReasonStop
	case "length":
		return genai.FinishReasonMaxTokens
	case "content_filter":
		return genai.FinishReasonSafety
	default:
		return genai.FinishReasonOther
	}
}


