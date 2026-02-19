//! Basic agent loop orchestrator for Amplifier.
//!
//! Implements the prompt → provider → tool-call → iterate loop.

use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use amplifier_core::errors::AmplifierError;
use amplifier_core::messages::*;
use amplifier_core::traits::{ContextManager, Orchestrator, Provider, Tool};
use serde_json::Value;

/// Basic agent loop orchestrator.
///
/// The loop:
/// 1. Add user prompt to context
/// 2. Get messages from context
/// 3. Build ChatRequest with tool specs
/// 4. Call provider.complete()
/// 5. Add assistant response to context
/// 6. If response has tool calls, execute each tool, add results to context, goto 2
/// 7. If no tool calls, return the text response
pub struct BasicOrchestrator {
    max_iterations: usize,
}

impl BasicOrchestrator {
    pub fn new(max_iterations: usize) -> Self {
        Self { max_iterations }
    }
}

/// Extract text content from a ChatResponse's content blocks.
fn extract_text(response: &ChatResponse) -> String {
    response
        .content
        .iter()
        .filter_map(|block| match block {
            ContentBlock::Text { text, .. } => Some(text.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("")
}

impl Orchestrator for BasicOrchestrator {
    fn execute(
        &self,
        prompt: String,
        context: Arc<dyn ContextManager>,
        providers: HashMap<String, Arc<dyn Provider>>,
        tools: HashMap<String, Arc<dyn Tool>>,
        _hooks: Value,
        _coordinator: Value,
    ) -> Pin<Box<dyn Future<Output = Result<String, AmplifierError>> + Send + '_>> {
        let max_iterations = self.max_iterations;
        Box::pin(async move {
            // Get the first (default) provider
            let provider = providers.values().next().ok_or_else(|| {
                AmplifierError::Session(amplifier_core::errors::SessionError::Other {
                    message: "No providers mounted".into(),
                })
            })?;

            // Build tool specs for the provider
            let tool_specs: Vec<ToolSpec> = tools.values().map(|t| t.get_spec()).collect();

            // Add user prompt to context
            context
                .add_message(serde_json::json!({
                    "role": "user",
                    "content": prompt,
                }))
                .await
                .map_err(AmplifierError::Context)?;

            let mut last_response_text = String::new();

            for _iteration in 0..max_iterations {
                // Get messages from context
                let messages_json = context
                    .get_messages_for_request(None, None)
                    .await
                    .map_err(AmplifierError::Context)?;

                // Convert JSON messages to typed Messages
                let messages: Vec<Message> = messages_json
                    .iter()
                    .filter_map(|v| serde_json::from_value(v.clone()).ok())
                    .collect();

                // Build request
                let request = ChatRequest {
                    messages,
                    tools: if tool_specs.is_empty() {
                        None
                    } else {
                        Some(tool_specs.clone())
                    },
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

                // Call provider
                let response = provider
                    .complete(request)
                    .await
                    .map_err(AmplifierError::Provider)?;

                // Extract text for potential return
                last_response_text = extract_text(&response);

                // Serialize the response content for context storage
                let content_json = serde_json::to_value(&response.content)
                    .unwrap_or(serde_json::json!([]));

                // Add assistant response to context
                context
                    .add_message(serde_json::json!({
                        "role": "assistant",
                        "content": content_json,
                    }))
                    .await
                    .map_err(AmplifierError::Context)?;

                // Check for tool calls
                let tool_calls = provider.parse_tool_calls(&response);

                if tool_calls.is_empty() {
                    // No tool calls — return text
                    return Ok(last_response_text);
                }

                // Execute tool calls sequentially
                for tool_call in &tool_calls {
                    let result_value: Value = if let Some(tool) = tools.get(&tool_call.name) {
                        let input = serde_json::to_value(&tool_call.arguments)
                            .unwrap_or(serde_json::json!({}));
                        match tool.execute(input).await {
                            Ok(result) => match result.output {
                                Some(v) => v,
                                None => match result.error {
                                    Some(e) => serde_json::to_value(e)
                                        .unwrap_or(Value::String(String::new())),
                                    None => Value::String(String::new()),
                                },
                            },
                            Err(e) => Value::String(format!("Tool error: {e}")),
                        }
                    } else {
                        // Tool not found — return error result so the LLM knows
                        Value::String(format!("Tool '{}' not found", tool_call.name))
                    };

                    // Add tool result to context as a ToolResult content block.
                    // This ensures proper round-trip: the content deserializes as
                    // MessageContent::Blocks([ContentBlock::ToolResult{...}]) which
                    // converts to ContentPart::ToolResult for provider adapters.
                    // Storing as plain text would produce ContentPart::Text, which
                    // Anthropic's adapter silently drops (it only extracts ToolResult
                    // parts from tool-role messages).
                    context
                        .add_message(serde_json::json!({
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": [{
                                "type": "tool_result",
                                "tool_call_id": tool_call.id,
                                "output": result_value,
                            }],
                        }))
                        .await
                        .map_err(AmplifierError::Context)?;
                }
            }

            // Max iterations reached — return last assistant text
            Ok(last_response_text)
        })
    }
}

// =========================================================================
// Tests
// =========================================================================

#[cfg(test)]
mod tests {
    use amplifier_core::messages::*;
    use amplifier_core::testing::{FakeContextManager, FakeProvider, FakeTool};
    use amplifier_core::traits::{ContextManager, Orchestrator, Provider, Tool};
    use std::collections::HashMap;
    use std::future::Future;
    use std::pin::Pin;
    use std::sync::{Arc, Mutex};

    use super::BasicOrchestrator;

    // -- Helper: A provider that returns different responses per call --

    /// A test provider that returns pre-configured ChatResponses in order.
    struct SequentialProvider {
        name: String,
        responses: Mutex<Vec<ChatResponse>>,
    }

    impl SequentialProvider {
        fn new(name: &str, responses: Vec<ChatResponse>) -> Self {
            Self {
                name: name.into(),
                responses: Mutex::new(responses),
            }
        }
    }

    impl Provider for SequentialProvider {
        fn name(&self) -> &str {
            &self.name
        }

        fn get_info(&self) -> amplifier_core::models::ProviderInfo {
            amplifier_core::models::ProviderInfo {
                id: self.name.clone(),
                display_name: self.name.clone(),
                credential_env_vars: Vec::new(),
                capabilities: Vec::new(),
                defaults: HashMap::new(),
                config_fields: Vec::new(),
            }
        }

        fn list_models(
            &self,
        ) -> Pin<
            Box<
                dyn Future<
                        Output = Result<
                            Vec<amplifier_core::models::ModelInfo>,
                            amplifier_core::errors::ProviderError,
                        >,
                    > + Send
                    + '_,
            >,
        > {
            Box::pin(async { Ok(Vec::new()) })
        }

        fn complete(
            &self,
            _request: ChatRequest,
        ) -> Pin<
            Box<
                dyn Future<Output = Result<ChatResponse, amplifier_core::errors::ProviderError>>
                    + Send
                    + '_,
            >,
        > {
            let response = {
                let mut responses = self.responses.lock().unwrap();
                if responses.is_empty() {
                    ChatResponse {
                        content: vec![ContentBlock::Text {
                            text: "exhausted".into(),
                            visibility: None,
                            extensions: HashMap::new(),
                        }],
                        tool_calls: None,
                        usage: None,
                        degradation: None,
                        finish_reason: Some("stop".into()),
                        metadata: None,
                        extensions: HashMap::new(),
                    }
                } else {
                    responses.remove(0)
                }
            };
            Box::pin(async move { Ok(response) })
        }

        fn parse_tool_calls(&self, response: &ChatResponse) -> Vec<ToolCall> {
            response.tool_calls.clone().unwrap_or_default()
        }
    }

    // -- Test 1: Arc compatibility --

    #[test]
    fn is_arc_compatible() {
        let _o: Arc<dyn Orchestrator> = Arc::new(BasicOrchestrator::new(25));
    }

    // -- Test 2: Simple text response (no tools) --

    #[tokio::test]
    async fn simple_text_response() {
        let orch = BasicOrchestrator::new(25);
        let provider: Arc<dyn Provider> =
            Arc::new(FakeProvider::new("test", "The answer is 42."));
        let context: Arc<dyn ContextManager> = Arc::new(FakeContextManager::new());

        let mut providers = HashMap::new();
        providers.insert("test".into(), provider);

        let result = orch
            .execute(
                "What is the answer?".into(),
                context,
                providers,
                HashMap::new(),
                serde_json::json!({}),
                serde_json::json!({}),
            )
            .await
            .unwrap();

        assert_eq!(result, "The answer is 42.");
    }

    // -- Test 3: No providers → error --

    #[tokio::test]
    async fn no_provider_returns_error() {
        let orch = BasicOrchestrator::new(25);
        let context: Arc<dyn ContextManager> = Arc::new(FakeContextManager::new());

        let result = orch
            .execute(
                "hello".into(),
                context,
                HashMap::new(),
                HashMap::new(),
                serde_json::json!({}),
                serde_json::json!({}),
            )
            .await;

        assert!(result.is_err());
    }

    // -- Test 4: Context receives user message --

    #[tokio::test]
    async fn context_receives_user_message() {
        let orch = BasicOrchestrator::new(25);
        let provider: Arc<dyn Provider> = Arc::new(FakeProvider::new("test", "ok"));
        let context = Arc::new(FakeContextManager::new());

        let mut providers = HashMap::new();
        providers.insert("test".into(), provider);

        orch.execute(
            "hello world".into(),
            context.clone() as Arc<dyn ContextManager>,
            providers,
            HashMap::new(),
            serde_json::json!({}),
            serde_json::json!({}),
        )
        .await
        .unwrap();

        let msgs = context.get_messages().await.unwrap();
        assert!(
            msgs.len() >= 2,
            "Should have at least user + assistant messages, got {}",
            msgs.len()
        );
        assert_eq!(msgs[0]["role"], "user");
        assert_eq!(msgs[0]["content"], "hello world");
    }

    // -- Test 5: Tool call round-trip --

    #[tokio::test]
    async fn tool_call_round_trip() {
        let orch = BasicOrchestrator::new(25);

        // First response: tool call. Second response: text.
        let tool_call_response = ChatResponse {
            content: vec![ContentBlock::Text {
                text: "Let me call the tool.".into(),
                visibility: None,
                extensions: HashMap::new(),
            }],
            tool_calls: Some(vec![ToolCall {
                id: "call_1".into(),
                name: "echo".into(),
                arguments: {
                    let mut m = HashMap::new();
                    m.insert("text".into(), serde_json::json!("hello"));
                    m
                },
                extensions: HashMap::new(),
            }]),
            usage: None,
            degradation: None,
            finish_reason: Some("tool_calls".into()),
            metadata: None,
            extensions: HashMap::new(),
        };

        let text_response = ChatResponse {
            content: vec![ContentBlock::Text {
                text: "The tool said hello.".into(),
                visibility: None,
                extensions: HashMap::new(),
            }],
            tool_calls: None,
            usage: None,
            degradation: None,
            finish_reason: Some("stop".into()),
            metadata: None,
            extensions: HashMap::new(),
        };

        let provider: Arc<dyn Provider> = Arc::new(SequentialProvider::new(
            "test",
            vec![tool_call_response, text_response],
        ));

        let tool = Arc::new(FakeTool::new("echo", "echoes input"));
        let mut tools: HashMap<String, Arc<dyn Tool>> = HashMap::new();
        tools.insert("echo".into(), tool.clone() as Arc<dyn Tool>);

        let context: Arc<dyn ContextManager> = Arc::new(FakeContextManager::new());

        let mut providers = HashMap::new();
        providers.insert("test".into(), provider);

        let result = orch
            .execute(
                "call the echo tool".into(),
                context,
                providers,
                tools,
                serde_json::json!({}),
                serde_json::json!({}),
            )
            .await
            .unwrap();

        assert_eq!(result, "The tool said hello.");
        // Verify the tool was actually called
        assert_eq!(tool.recorded_calls().len(), 1);
    }

    // -- Test 6: Max iterations stops the loop --

    #[tokio::test]
    async fn max_iterations_stops_loop() {
        let orch = BasicOrchestrator::new(2); // Only 2 iterations

        // Provider always returns tool calls
        let tool_call = |n: u32| ChatResponse {
            content: vec![ContentBlock::Text {
                text: format!("iteration {n}"),
                visibility: None,
                extensions: HashMap::new(),
            }],
            tool_calls: Some(vec![ToolCall {
                id: format!("call_{n}"),
                name: "echo".into(),
                arguments: HashMap::new(),
                extensions: HashMap::new(),
            }]),
            usage: None,
            degradation: None,
            finish_reason: Some("tool_calls".into()),
            metadata: None,
            extensions: HashMap::new(),
        };

        let provider: Arc<dyn Provider> = Arc::new(SequentialProvider::new(
            "test",
            vec![tool_call(1), tool_call(2), tool_call(3)],
        ));

        let tool: Arc<dyn Tool> = Arc::new(FakeTool::new("echo", "echoes"));
        let mut tools: HashMap<String, Arc<dyn Tool>> = HashMap::new();
        tools.insert("echo".into(), tool);

        let context: Arc<dyn ContextManager> = Arc::new(FakeContextManager::new());

        let mut providers = HashMap::new();
        providers.insert("test".into(), provider);

        let result = orch
            .execute(
                "go".into(),
                context,
                providers,
                tools,
                serde_json::json!({}),
                serde_json::json!({}),
            )
            .await;

        // Should succeed (not error) — returns last response text
        assert!(result.is_ok());
    }

    // -- Test 7: Unknown tool → error result added, loop continues --

    #[tokio::test]
    async fn unknown_tool_returns_error_result() {
        let orch = BasicOrchestrator::new(25);

        // First response: calls a tool that doesn't exist.
        // Second response: text (after getting the error tool result).
        let tool_call_response = ChatResponse {
            content: vec![ContentBlock::Text {
                text: "calling nonexistent".into(),
                visibility: None,
                extensions: HashMap::new(),
            }],
            tool_calls: Some(vec![ToolCall {
                id: "call_x".into(),
                name: "nonexistent_tool".into(),
                arguments: HashMap::new(),
                extensions: HashMap::new(),
            }]),
            usage: None,
            degradation: None,
            finish_reason: Some("tool_calls".into()),
            metadata: None,
            extensions: HashMap::new(),
        };

        let text_response = ChatResponse {
            content: vec![ContentBlock::Text {
                text: "Sorry, that tool doesn't exist.".into(),
                visibility: None,
                extensions: HashMap::new(),
            }],
            tool_calls: None,
            usage: None,
            degradation: None,
            finish_reason: Some("stop".into()),
            metadata: None,
            extensions: HashMap::new(),
        };

        let provider: Arc<dyn Provider> = Arc::new(SequentialProvider::new(
            "test",
            vec![tool_call_response, text_response],
        ));

        let context = Arc::new(FakeContextManager::new());

        let mut providers = HashMap::new();
        providers.insert("test".into(), provider);

        let result = orch
            .execute(
                "try calling a tool".into(),
                context.clone() as Arc<dyn ContextManager>,
                providers,
                HashMap::new(), // No tools mounted
                serde_json::json!({}),
                serde_json::json!({}),
            )
            .await
            .unwrap();

        assert_eq!(result, "Sorry, that tool doesn't exist.");

        // Verify an error tool result was added to context
        let msgs = context.get_messages().await.unwrap();
        let tool_msg = msgs
            .iter()
            .find(|m| m.get("role").and_then(|r| r.as_str()) == Some("tool"))
            .expect("Should have a tool result message");
        assert_eq!(tool_msg["tool_call_id"], "call_x");
        // The content should be a ToolResult block whose output mentions "not found"
        let output = tool_msg["content"][0]["output"]
            .as_str()
            .unwrap_or("");
        assert!(
            output.to_lowercase().contains("not found"),
            "Tool result should indicate tool not found, got: {output}"
        );
    }
}
