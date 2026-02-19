//! Integration test — requires ANTHROPIC_API_KEY environment variable.
//! Run with: cargo test -p provider-anthropic-rust --test integration -- --ignored --nocapture

use amplifier_core::messages::*;
use amplifier_core::traits::Provider;
use std::collections::HashMap;

#[tokio::test]
#[ignore]
async fn real_anthropic_call() {
    let provider = provider_anthropic_rust::AnthropicProvider::from_env(
        "claude-sonnet-4-20250514".into(),
    )
    .expect("ANTHROPIC_API_KEY must be set");

    let request = ChatRequest {
        messages: vec![Message {
            role: Role::User,
            content: MessageContent::Text("Say 'hello' and nothing else.".into()),
            name: None,
            tool_call_id: None,
            metadata: None,
            extensions: HashMap::new(),
        }],
        tools: None,
        response_format: None,
        temperature: Some(0.0),
        top_p: None,
        max_output_tokens: Some(100),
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

    let response = provider.complete(request).await.unwrap();
    assert!(!response.content.is_empty());

    // Should contain "hello" (case-insensitive)
    let text = match &response.content[0] {
        ContentBlock::Text { text, .. } => text.to_lowercase(),
        _ => panic!("Expected text content"),
    };
    assert!(
        text.contains("hello"),
        "Response should contain 'hello', got: {text}"
    );

    // Should have usage info
    let usage = response.usage.unwrap();
    assert!(usage.input_tokens > 0);
    assert!(usage.output_tokens > 0);
}
