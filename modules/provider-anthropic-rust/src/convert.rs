//! Type conversion between amplifier-core and unified-llm type systems.
//!
//! All conversions are mechanical field mapping — no business logic.

use std::collections::HashMap;

use amplifier_core::errors::ProviderError;
use amplifier_core::messages::{
    ChatRequest, ChatResponse, ContentBlock, Message, MessageContent, Role,
    ToolCall as AmpToolCall, ToolSpec, Usage as AmpUsage,
};
use unified_llm_types::content::{
    ArgumentValue, ContentPart, ThinkingData, ToolCallData, ToolResultData,
};
use unified_llm_types::error::{Error as UlmError, ErrorKind};
use unified_llm_types::message::{Message as UlmMessage, Role as UlmRole};
use unified_llm_types::request::Request as UlmRequest;
use unified_llm_types::response::{Response as UlmResponse, Usage as UlmUsage};
use unified_llm_types::tool::ToolDefinition;

// ---------------------------------------------------------------------------
// Request conversion: amplifier → unified-llm
// ---------------------------------------------------------------------------

/// Convert amplifier Role → unified-llm Role.
fn convert_role(role: &Role) -> UlmRole {
    match role {
        Role::System => UlmRole::System,
        Role::User => UlmRole::User,
        Role::Assistant => UlmRole::Assistant,
        Role::Tool => UlmRole::Tool,
        Role::Function => UlmRole::Tool,
        Role::Developer => UlmRole::Developer,
    }
}

/// Convert amplifier MessageContent → Vec<ContentPart>.
fn convert_content(content: &MessageContent) -> Vec<ContentPart> {
    match content {
        MessageContent::Text(s) => vec![ContentPart::text(s.clone())],
        MessageContent::Blocks(blocks) => blocks.iter().map(convert_content_block).collect(),
    }
}

/// Convert a single amplifier ContentBlock → unified-llm ContentPart.
fn convert_content_block(block: &ContentBlock) -> ContentPart {
    match block {
        ContentBlock::Text { text, .. } => ContentPart::text(text.clone()),
        ContentBlock::Thinking {
            thinking,
            signature,
            ..
        } => ContentPart::Thinking {
            thinking: ThinkingData {
                text: thinking.clone(),
                signature: signature.clone(),
                redacted: false,
                data: None,
            },
        },
        ContentBlock::RedactedThinking { data, .. } => ContentPart::RedactedThinking {
            thinking: ThinkingData {
                text: String::new(),
                signature: None,
                redacted: true,
                data: Some(data.clone()),
            },
        },
        ContentBlock::ToolCall {
            id, name, input, ..
        } => ContentPart::ToolCall {
            tool_call: ToolCallData {
                id: id.clone(),
                name: name.clone(),
                arguments: ArgumentValue::Dict(
                    input
                        .iter()
                        .map(|(k, v)| (k.clone(), v.clone()))
                        .collect(),
                ),
                r#type: "function".into(),
            },
        },
        ContentBlock::ToolResult {
            tool_call_id,
            output,
            ..
        } => ContentPart::ToolResult {
            tool_result: ToolResultData {
                tool_call_id: tool_call_id.clone(),
                content: output.clone(),
                is_error: false,
                image_data: None,
                image_media_type: None,
            },
        },
        ContentBlock::Image { source, .. } => {
            if let Some(url) = source.get("url").and_then(|v| v.as_str()) {
                ContentPart::image_url(url)
            } else {
                ContentPart::text("[image]")
            }
        }
        ContentBlock::Reasoning { content, .. } => {
            let text = content
                .iter()
                .filter_map(|v| v.as_str())
                .collect::<Vec<_>>()
                .join("");
            ContentPart::Thinking {
                thinking: ThinkingData {
                    text,
                    signature: None,
                    redacted: false,
                    data: None,
                },
            }
        }
    }
}

/// Convert amplifier Message → unified-llm Message.
fn convert_message(msg: &Message) -> UlmMessage {
    UlmMessage {
        role: convert_role(&msg.role),
        content: convert_content(&msg.content),
        name: msg.name.clone(),
        tool_call_id: msg.tool_call_id.clone(),
    }
}

/// Convert amplifier ToolSpec → unified-llm ToolDefinition.
fn convert_tool_spec(spec: &ToolSpec) -> ToolDefinition {
    ToolDefinition {
        name: spec.name.clone(),
        description: spec.description.clone().unwrap_or_default(),
        parameters: serde_json::Value::Object(
            spec.parameters
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect(),
        ),
        strict: None,
    }
}

/// Convert amplifier ChatRequest → unified-llm Request.
pub fn to_unified_request(request: &ChatRequest, model: &str) -> UlmRequest {
    // Extract system messages into the system field (Anthropic uses a separate field)
    let mut system_text: Option<String> = None;
    let mut non_system_messages: Vec<UlmMessage> = Vec::new();

    for msg in &request.messages {
        if matches!(msg.role, Role::System | Role::Developer) {
            let text = match &msg.content {
                MessageContent::Text(s) => s.clone(),
                MessageContent::Blocks(blocks) => blocks
                    .iter()
                    .filter_map(|b| match b {
                        ContentBlock::Text { text, .. } => Some(text.as_str()),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
                    .join(""),
            };
            system_text = Some(match system_text {
                Some(existing) => format!("{}\n\n{}", existing, text),
                None => text,
            });
        } else {
            non_system_messages.push(convert_message(msg));
        }
    }

    let tools = request
        .tools
        .as_ref()
        .map(|specs| specs.iter().map(convert_tool_spec).collect());

    let model_str = request.model.as_deref().unwrap_or(model);

    UlmRequest {
        model: model_str.into(),
        messages: non_system_messages,
        provider: None,
        system: system_text,
        tools,
        tool_choice: None,
        response_format: None,
        temperature: request.temperature,
        top_p: request.top_p,
        max_tokens: request.max_output_tokens.map(|v| v as u32),
        stop_sequences: request.stop.clone(),
        reasoning_effort: request.reasoning_effort.clone(),
        provider_options: None,
        metadata: None,
        abort_signal: None,
    }
}

// ---------------------------------------------------------------------------
// Response conversion: unified-llm → amplifier
// ---------------------------------------------------------------------------

/// Convert unified-llm ContentPart → amplifier ContentBlock.
fn convert_content_part_back(part: &ContentPart) -> ContentBlock {
    match part {
        ContentPart::Text { text } => ContentBlock::Text {
            text: text.clone(),
            visibility: None,
            extensions: HashMap::new(),
        },
        ContentPart::Thinking { thinking } => ContentBlock::Thinking {
            thinking: thinking.text.clone(),
            signature: thinking.signature.clone(),
            visibility: None,
            content: None,
            extensions: HashMap::new(),
        },
        ContentPart::RedactedThinking { thinking } => ContentBlock::RedactedThinking {
            data: thinking.data.clone().unwrap_or_default(),
            visibility: None,
            extensions: HashMap::new(),
        },
        ContentPart::ToolCall { tool_call } => {
            let input: HashMap<String, serde_json::Value> = match &tool_call.arguments {
                ArgumentValue::Dict(map) => {
                    map.iter().map(|(k, v)| (k.clone(), v.clone())).collect()
                }
                ArgumentValue::Raw(s) => {
                    if let Ok(serde_json::Value::Object(map)) = serde_json::from_str(s) {
                        map.into_iter().collect()
                    } else {
                        let mut m = HashMap::new();
                        m.insert("raw".into(), serde_json::json!(s));
                        m
                    }
                }
            };
            ContentBlock::ToolCall {
                id: tool_call.id.clone(),
                name: tool_call.name.clone(),
                input,
                visibility: None,
                extensions: HashMap::new(),
            }
        }
        ContentPart::ToolResult { tool_result } => ContentBlock::ToolResult {
            tool_call_id: tool_result.tool_call_id.clone(),
            output: tool_result.content.clone(),
            visibility: None,
            extensions: HashMap::new(),
        },
        _ => ContentBlock::Text {
            text: "[unsupported content type]".into(),
            visibility: None,
            extensions: HashMap::new(),
        },
    }
}

/// Convert unified-llm Usage → amplifier Usage.
fn convert_usage(usage: &UlmUsage) -> AmpUsage {
    AmpUsage {
        input_tokens: usage.input_tokens as i64,
        output_tokens: usage.output_tokens as i64,
        total_tokens: usage.total_tokens as i64,
        reasoning_tokens: usage.reasoning_tokens.map(|v| v as i64),
        cache_read_tokens: usage.cache_read_tokens.map(|v| v as i64),
        cache_write_tokens: usage.cache_write_tokens.map(|v| v as i64),
        extensions: HashMap::new(),
    }
}

/// Convert unified-llm Response → amplifier ChatResponse.
pub fn from_unified_response(response: UlmResponse) -> ChatResponse {
    // Convert content parts
    let content: Vec<ContentBlock> = response
        .message
        .content
        .iter()
        .map(convert_content_part_back)
        .collect();

    // Extract tool calls from content
    let tool_calls: Vec<AmpToolCall> = response
        .tool_calls()
        .iter()
        .map(|tc| {
            let arguments: HashMap<String, serde_json::Value> = match &tc.arguments {
                ArgumentValue::Dict(map) => {
                    map.iter().map(|(k, v)| (k.clone(), v.clone())).collect()
                }
                ArgumentValue::Raw(s) => {
                    if let Ok(serde_json::Value::Object(map)) = serde_json::from_str(s) {
                        map.into_iter().collect()
                    } else {
                        HashMap::new()
                    }
                }
            };
            AmpToolCall {
                id: tc.id.clone(),
                name: tc.name.clone(),
                arguments,
                extensions: HashMap::new(),
            }
        })
        .collect();

    ChatResponse {
        content,
        tool_calls: if tool_calls.is_empty() {
            None
        } else {
            Some(tool_calls)
        },
        usage: Some(convert_usage(&response.usage)),
        degradation: None,
        finish_reason: Some(response.finish_reason.reason.clone()),
        metadata: None,
        extensions: HashMap::new(),
    }
}

// ---------------------------------------------------------------------------
// Error conversion: unified-llm → amplifier
// ---------------------------------------------------------------------------

/// Convert unified-llm Error → amplifier ProviderError.
///
/// Maps the 17 `ErrorKind` variants to the 8 `ProviderError` variants.
pub fn from_unified_error(error: UlmError) -> ProviderError {
    let provider = error.provider.clone();
    let message = error.message.clone();

    match error.kind {
        ErrorKind::Authentication | ErrorKind::AccessDenied => ProviderError::Authentication {
            message,
            provider,
        },
        ErrorKind::RateLimit | ErrorKind::QuotaExceeded => ProviderError::RateLimit {
            message,
            provider,
            retry_after: error.retry_after.map(|d| d.as_secs_f64()),
        },
        ErrorKind::ContextLength => ProviderError::ContextLength {
            message,
            provider,
        },
        ErrorKind::ContentFilter => ProviderError::ContentFilter {
            message,
            provider,
        },
        ErrorKind::InvalidRequest | ErrorKind::InvalidToolCall | ErrorKind::UnsupportedToolChoice => {
            ProviderError::InvalidRequest {
                message,
                provider,
            }
        }
        ErrorKind::Server | ErrorKind::Network => ProviderError::Unavailable {
            message,
            provider,
            status_code: error.status_code,
        },
        ErrorKind::RequestTimeout => ProviderError::Timeout {
            message,
            provider,
        },
        _ => ProviderError::Other {
            message,
            provider,
            status_code: error.status_code,
            retryable: error.retryable,
        },
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use amplifier_core::messages::*;
    use serde_json::json;
    use unified_llm_types::content::{ArgumentValue, ContentPart, ToolCallData};
    use unified_llm_types::message::{Message as UlmMessage, Role as UlmRole};
    use unified_llm_types::response::{FinishReason, Response, Usage};

    // -- Request conversion helpers --

    fn make_simple_request() -> ChatRequest {
        ChatRequest {
            messages: vec![Message {
                role: Role::User,
                content: MessageContent::Text("Hello".into()),
                name: None,
                tool_call_id: None,
                metadata: None,
                extensions: HashMap::new(),
            }],
            tools: None,
            response_format: None,
            temperature: Some(0.7),
            top_p: None,
            max_output_tokens: Some(4096),
            conversation_id: None,
            stream: None,
            metadata: None,
            model: Some("claude-sonnet-4-20250514".into()),
            tool_choice: None,
            stop: None,
            reasoning_effort: None,
            timeout: None,
            extensions: HashMap::new(),
        }
    }

    // -- Request conversion tests (Task 2.2) --

    #[test]
    fn request_converts_model() {
        let req = make_simple_request();
        let ulm = to_unified_request(&req, "claude-sonnet-4-20250514");
        assert_eq!(ulm.model, "claude-sonnet-4-20250514");
    }

    #[test]
    fn request_converts_temperature() {
        let req = make_simple_request();
        let ulm = to_unified_request(&req, "test");
        assert_eq!(ulm.temperature, Some(0.7));
    }

    #[test]
    fn request_converts_max_tokens() {
        let req = make_simple_request();
        let ulm = to_unified_request(&req, "test");
        assert_eq!(ulm.max_tokens, Some(4096));
    }

    #[test]
    fn request_converts_user_message() {
        let req = make_simple_request();
        let ulm = to_unified_request(&req, "test");
        assert_eq!(ulm.messages.len(), 1);
        assert_eq!(ulm.messages[0].role, unified_llm_types::Role::User);
        assert_eq!(ulm.messages[0].text(), "Hello");
    }

    #[test]
    fn request_converts_system_message_to_system_field() {
        let req = ChatRequest {
            messages: vec![
                Message {
                    role: Role::System,
                    content: MessageContent::Text("You are helpful.".into()),
                    name: None,
                    tool_call_id: None,
                    metadata: None,
                    extensions: HashMap::new(),
                },
                Message {
                    role: Role::User,
                    content: MessageContent::Text("Hello".into()),
                    name: None,
                    tool_call_id: None,
                    metadata: None,
                    extensions: HashMap::new(),
                },
            ],
            tools: None,
            response_format: None,
            temperature: None,
            top_p: None,
            max_output_tokens: None,
            conversation_id: None,
            stream: None,
            metadata: None,
            model: None,
            tool_choice: None,
            stop: None,
            reasoning_effort: None,
            timeout: None,
            extensions: HashMap::new(),
        };
        let ulm = to_unified_request(&req, "test");
        assert_eq!(ulm.system, Some("You are helpful.".into()));
        assert_eq!(ulm.messages.len(), 1);
    }

    #[test]
    fn request_converts_tools() {
        let req = ChatRequest {
            messages: vec![Message {
                role: Role::User,
                content: MessageContent::Text("hi".into()),
                name: None,
                tool_call_id: None,
                metadata: None,
                extensions: HashMap::new(),
            }],
            tools: Some(vec![ToolSpec {
                name: "echo".into(),
                parameters: {
                    let mut m = HashMap::new();
                    m.insert("type".into(), json!("object"));
                    m.insert(
                        "properties".into(),
                        json!({"text": {"type": "string"}}),
                    );
                    m
                },
                description: Some("Echo input".into()),
                extensions: HashMap::new(),
            }]),
            response_format: None,
            temperature: None,
            top_p: None,
            max_output_tokens: None,
            conversation_id: None,
            stream: None,
            metadata: None,
            model: None,
            tool_choice: None,
            stop: None,
            reasoning_effort: None,
            timeout: None,
            extensions: HashMap::new(),
        };
        let ulm = to_unified_request(&req, "test");
        let tools = ulm.tools.unwrap();
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].name, "echo");
        assert_eq!(tools[0].description, "Echo input");
    }

    // -- Response conversion tests (Task 2.3) --

    #[test]
    fn response_converts_text() {
        let resp = Response {
            id: "resp_1".into(),
            model: "claude-sonnet-4-20250514".into(),
            provider: "anthropic".into(),
            message: UlmMessage::assistant("Hello!"),
            finish_reason: FinishReason::stop(),
            usage: Usage {
                input_tokens: 10,
                output_tokens: 5,
                total_tokens: 15,
                ..Default::default()
            },
            raw: None,
            warnings: vec![],
            rate_limit: None,
        };
        let amp = from_unified_response(resp);
        assert_eq!(amp.content.len(), 1);
        match &amp.content[0] {
            ContentBlock::Text { text, .. } => assert_eq!(text, "Hello!"),
            _ => panic!("Expected Text block"),
        }
        assert_eq!(amp.finish_reason, Some("stop".into()));
    }

    #[test]
    fn response_converts_usage() {
        let resp = Response {
            id: "resp_1".into(),
            model: "test".into(),
            provider: "anthropic".into(),
            message: UlmMessage::assistant("Hi"),
            finish_reason: FinishReason::stop(),
            usage: Usage {
                input_tokens: 100,
                output_tokens: 50,
                total_tokens: 150,
                reasoning_tokens: Some(20),
                cache_read_tokens: Some(80),
                cache_write_tokens: None,
                raw: None,
            },
            raw: None,
            warnings: vec![],
            rate_limit: None,
        };
        let amp = from_unified_response(resp);
        let usage = amp.usage.unwrap();
        assert_eq!(usage.input_tokens, 100);
        assert_eq!(usage.output_tokens, 50);
        assert_eq!(usage.total_tokens, 150);
        assert_eq!(usage.reasoning_tokens, Some(20));
        assert_eq!(usage.cache_read_tokens, Some(80));
    }

    #[test]
    fn response_converts_tool_calls() {
        let resp = Response {
            id: "resp_1".into(),
            model: "test".into(),
            provider: "anthropic".into(),
            message: UlmMessage {
                role: UlmRole::Assistant,
                content: vec![
                    ContentPart::text("Let me check."),
                    ContentPart::ToolCall {
                        tool_call: ToolCallData {
                            id: "call_1".into(),
                            name: "echo".into(),
                            arguments: ArgumentValue::Dict({
                                let mut m = serde_json::Map::new();
                                m.insert("text".into(), serde_json::json!("hello"));
                                m
                            }),
                            r#type: "function".into(),
                        },
                    },
                ],
                name: None,
                tool_call_id: None,
            },
            finish_reason: FinishReason::tool_calls(),
            usage: Usage::default(),
            raw: None,
            warnings: vec![],
            rate_limit: None,
        };
        let amp = from_unified_response(resp);
        let calls = amp.tool_calls.unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].id, "call_1");
        assert_eq!(calls[0].name, "echo");
        assert_eq!(amp.finish_reason, Some("tool_calls".into()));
    }

    // -- Error conversion tests (Task 2.4) --

    #[test]
    fn error_converts_authentication() {
        let err = unified_llm_types::Error::from_http_status(
            401,
            "Unauthorized".into(),
            "anthropic",
            None,
            None,
        );
        let amp = from_unified_error(err);
        assert!(matches!(amp, ProviderError::Authentication { .. }));
    }

    #[test]
    fn error_converts_rate_limit() {
        let err = unified_llm_types::Error::from_http_status(
            429,
            "Rate limited".into(),
            "anthropic",
            None,
            Some(std::time::Duration::from_secs(5)),
        );
        let amp = from_unified_error(err);
        assert!(matches!(amp, ProviderError::RateLimit { .. }));
        assert!(amp.retryable());
    }

    #[test]
    fn error_converts_timeout() {
        let err = unified_llm_types::Error::from_http_status(
            408,
            "Timeout".into(),
            "anthropic",
            None,
            None,
        );
        let amp = from_unified_error(err);
        assert!(matches!(amp, ProviderError::Timeout { .. }));
    }

    #[test]
    fn error_converts_server() {
        let err = unified_llm_types::Error::from_http_status(
            503,
            "Service unavailable".into(),
            "anthropic",
            None,
            None,
        );
        let amp = from_unified_error(err);
        assert!(matches!(amp, ProviderError::Unavailable { .. }));
    }

    #[test]
    fn error_converts_invalid_request() {
        let err = unified_llm_types::Error::from_http_status(
            400,
            "Bad request".into(),
            "anthropic",
            None,
            None,
        );
        let amp = from_unified_error(err);
        assert!(matches!(amp, ProviderError::InvalidRequest { .. }));
    }

    #[test]
    fn error_converts_access_denied_to_authentication() {
        let err = unified_llm_types::Error::from_http_status(
            403,
            "Forbidden".into(),
            "anthropic",
            None,
            None,
        );
        let amp = from_unified_error(err);
        assert!(matches!(amp, ProviderError::Authentication { .. }));
    }

    #[test]
    fn error_converts_context_length() {
        let err = unified_llm_types::Error::from_http_status(
            413,
            "Request too large".into(),
            "anthropic",
            None,
            None,
        );
        let amp = from_unified_error(err);
        assert!(matches!(amp, ProviderError::ContextLength { .. }));
    }
}
