//! hello-rust — standalone CLI agent wiring all three Rust modules.
//!
//! Proves the Amplifier kernel works end-to-end from pure Rust:
//! Session + AnthropicProvider + BasicOrchestrator + SimpleContext + EchoTool.
//!
//! Usage:
//!   ANTHROPIC_API_KEY=sk-... cargo run -p hello-rust -- "Your prompt here"

use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use amplifier_core::errors::ToolError;
use amplifier_core::messages::ToolSpec;
use amplifier_core::models::ToolResult;
use amplifier_core::session::{Session, SessionConfig};
use amplifier_core::traits::Tool;
use context_simple_rust::SimpleContext;
use orchestrator_basic_rust::BasicOrchestrator;
use provider_anthropic_rust::AnthropicProvider;
use serde_json::Value;

// ---------------------------------------------------------------------------
// EchoTool — a simple tool the LLM can invoke for testing
// ---------------------------------------------------------------------------

/// Echoes the `"message"` field from its input back as the tool result.
struct EchoTool;

impl Tool for EchoTool {
    fn name(&self) -> &str {
        "echo"
    }

    fn description(&self) -> &str {
        "Echoes the input back. Useful for testing."
    }

    fn get_spec(&self) -> ToolSpec {
        let mut parameters = HashMap::new();
        parameters.insert("type".to_string(), serde_json::json!("object"));
        parameters.insert(
            "properties".to_string(),
            serde_json::json!({
                "message": { "type": "string", "description": "Message to echo" }
            }),
        );
        parameters.insert("required".to_string(), serde_json::json!(["message"]));

        ToolSpec {
            name: "echo".to_string(),
            parameters,
            description: Some("Echoes input back".to_string()),
            extensions: HashMap::new(),
        }
    }

    fn execute(
        &self,
        input: Value,
    ) -> Pin<Box<dyn Future<Output = Result<ToolResult, ToolError>> + Send + '_>> {
        Box::pin(async move {
            let msg = input
                .get("message")
                .and_then(|v| v.as_str())
                .unwrap_or("(empty)");
            Ok(ToolResult {
                success: true,
                output: Some(Value::String(msg.to_string())),
                error: None,
            })
        })
    }
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let api_key = std::env::var("ANTHROPIC_API_KEY")
        .expect("ANTHROPIC_API_KEY environment variable required");

    let prompt = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "Hello! What is 2+2?".to_string());

    let model = std::env::var("ANTHROPIC_MODEL")
        .unwrap_or_else(|_| "claude-sonnet-4-20250514".to_string());

    // Create session
    let config = SessionConfig::minimal("basic", "simple");
    let mut session = Session::new(config, None, None);

    // Mount modules
    session
        .coordinator_mut()
        .set_orchestrator(Arc::new(BasicOrchestrator::new(25)));
    session
        .coordinator_mut()
        .set_context(Arc::new(SimpleContext::new()));
    session
        .coordinator_mut()
        .mount_provider("anthropic", Arc::new(AnthropicProvider::new(api_key, model)));
    session
        .coordinator_mut()
        .mount_tool("echo", Arc::new(EchoTool));

    // -----------------------------------------------------------------------
    // Optional: mount a remote gRPC tool alongside native tools.
    // Uncomment the lines below (and add `grpc-bridge` to Cargo.toml deps)
    // to load a tool from any language that implements the ToolService proto.
    //
    //   use grpc_bridge::GrpcToolBridge;
    //
    //   let grpc_tool = GrpcToolBridge::connect("http://localhost:50052")
    //       .await
    //       .expect("Failed to connect to gRPC tool service");
    //   session
    //       .coordinator_mut()
    //       .mount_tool(grpc_tool.name(), Arc::new(grpc_tool));
    // -----------------------------------------------------------------------

    // Run
    session.set_initialized();
    let response = session.execute(&prompt).await?;
    println!("{response}");

    session.cleanup().await;
    Ok(())
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn echo_tool_returns_message() {
        let tool = EchoTool;
        let input = serde_json::json!({"message": "hello world"});
        let result = tool.execute(input).await.unwrap();
        assert!(result.success);
        assert_eq!(
            result.output,
            Some(Value::String("hello world".to_string()))
        );
    }

    #[tokio::test]
    async fn echo_tool_handles_missing_message() {
        let tool = EchoTool;
        let input = serde_json::json!({});
        let result = tool.execute(input).await.unwrap();
        assert!(result.success);
        assert_eq!(result.output, Some(Value::String("(empty)".to_string())));
    }

    #[test]
    fn echo_tool_spec() {
        let tool = EchoTool;
        assert_eq!(tool.name(), "echo");
        assert_eq!(
            tool.description(),
            "Echoes the input back. Useful for testing."
        );
        let spec = tool.get_spec();
        assert_eq!(spec.name, "echo");
        assert_eq!(spec.description.as_deref(), Some("Echoes input back"));
    }

    #[test]
    fn session_wiring_all_modules() {
        let config = SessionConfig::minimal("basic", "simple");
        let mut session = Session::new(config, None, None);

        session
            .coordinator_mut()
            .set_orchestrator(Arc::new(BasicOrchestrator::new(25)));
        session
            .coordinator_mut()
            .set_context(Arc::new(SimpleContext::new()));
        session.coordinator_mut().mount_provider(
            "anthropic",
            Arc::new(AnthropicProvider::new(
                "test-key".to_string(),
                "test-model".to_string(),
            )),
        );
        session
            .coordinator_mut()
            .mount_tool("echo", Arc::new(EchoTool));

        session.set_initialized();
        assert!(session.is_initialized());

        // Verify all modules are mounted
        assert!(session.coordinator().orchestrator().is_some());
        assert!(session.coordinator().context().is_some());
        assert_eq!(session.coordinator().providers().len(), 1);
        assert_eq!(session.coordinator().tools().len(), 1);
    }
}
