//! Anthropic provider bridge wrapping unified-llm.
//!
//! Implements `amplifier_core::traits::Provider` by converting between
//! the kernel's type system and unified-llm's type system at the boundary.

mod convert;

use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;

use amplifier_core::errors::ProviderError;
use amplifier_core::messages::{ChatRequest, ChatResponse, ToolCall};
use amplifier_core::models::{ModelInfo, ProviderInfo};
use amplifier_core::traits::Provider;
use secrecy::SecretString;
use unified_llm::providers::anthropic::AnthropicAdapter;
use unified_llm_types::ProviderAdapter;

/// Anthropic LLM provider backed by unified-llm's AnthropicAdapter.
pub struct AnthropicProvider {
    model: String,
    adapter: AnthropicAdapter,
}

impl AnthropicProvider {
    /// Create a new AnthropicProvider.
    ///
    /// # Arguments
    /// * `api_key` — Anthropic API key
    /// * `model` — Model identifier (e.g., `"claude-sonnet-4-20250514"`)
    pub fn new(api_key: String, model: String) -> Self {
        let secret = SecretString::from(api_key);
        let adapter = AnthropicAdapter::new(secret);
        Self { model, adapter }
    }

    /// Create from environment variable `ANTHROPIC_API_KEY`.
    pub fn from_env(model: String) -> Result<Self, ProviderError> {
        let api_key = std::env::var("ANTHROPIC_API_KEY").map_err(|_| {
            ProviderError::Authentication {
                message: "ANTHROPIC_API_KEY not set".into(),
                provider: Some("anthropic".into()),
            }
        })?;
        Ok(Self::new(api_key, model))
    }
}

impl Provider for AnthropicProvider {
    fn name(&self) -> &str {
        "anthropic"
    }

    fn get_info(&self) -> ProviderInfo {
        ProviderInfo {
            id: "anthropic".into(),
            display_name: "Anthropic".into(),
            credential_env_vars: vec!["ANTHROPIC_API_KEY".into()],
            capabilities: vec!["tools".into(), "streaming".into(), "thinking".into()],
            defaults: HashMap::new(),
            config_fields: vec![],
        }
    }

    fn list_models(
        &self,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<ModelInfo>, ProviderError>> + Send + '_>> {
        let model = self.model.clone();
        Box::pin(async move {
            Ok(vec![ModelInfo {
                id: model.clone(),
                display_name: model,
                context_window: 200_000,
                max_output_tokens: 8192,
                capabilities: vec!["tools".into(), "thinking".into()],
                defaults: HashMap::new(),
            }])
        })
    }

    fn complete(
        &self,
        request: ChatRequest,
    ) -> Pin<Box<dyn Future<Output = Result<ChatResponse, ProviderError>> + Send + '_>> {
        Box::pin(async move {
            // Convert amplifier ChatRequest → unified-llm Request
            let ulm_request = convert::to_unified_request(&request, &self.model);

            // Call unified-llm adapter
            let ulm_response: unified_llm_types::Response = self
                .adapter
                .complete(ulm_request)
                .await
                .map_err(convert::from_unified_error)?;

            // Convert unified-llm Response → amplifier ChatResponse
            Ok(convert::from_unified_response(ulm_response))
        })
    }

    fn parse_tool_calls(&self, response: &ChatResponse) -> Vec<ToolCall> {
        response.tool_calls.clone().unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use amplifier_core::traits::Provider;
    use std::sync::Arc;

    #[test]
    fn provider_name() {
        let provider = AnthropicProvider::new("test-key".into(), "claude-sonnet-4-20250514".into());
        assert_eq!(provider.name(), "anthropic");
    }

    #[test]
    fn provider_info_has_api_key_env() {
        let provider = AnthropicProvider::new("key".into(), "model".into());
        let info = provider.get_info();
        assert_eq!(info.id, "anthropic");
        assert!(info
            .credential_env_vars
            .contains(&"ANTHROPIC_API_KEY".to_string()));
    }

    #[test]
    fn is_arc_compatible() {
        let _p: Arc<dyn Provider> =
            Arc::new(AnthropicProvider::new("key".into(), "model".into()));
    }

    #[test]
    fn parse_tool_calls_empty_when_none() {
        let provider = AnthropicProvider::new("key".into(), "model".into());
        let response = amplifier_core::messages::ChatResponse {
            content: vec![],
            tool_calls: None,
            usage: None,
            degradation: None,
            finish_reason: Some("stop".into()),
            metadata: None,
            extensions: std::collections::HashMap::new(),
        };
        assert!(provider.parse_tool_calls(&response).is_empty());
    }

    #[test]
    fn parse_tool_calls_extracts_calls() {
        let provider = AnthropicProvider::new("key".into(), "model".into());
        let response = amplifier_core::messages::ChatResponse {
            content: vec![],
            tool_calls: Some(vec![amplifier_core::messages::ToolCall {
                id: "call_1".into(),
                name: "echo".into(),
                arguments: {
                    let mut m = std::collections::HashMap::new();
                    m.insert("text".into(), serde_json::json!("hello"));
                    m
                },
                extensions: std::collections::HashMap::new(),
            }]),
            usage: None,
            degradation: None,
            finish_reason: Some("tool_calls".into()),
            metadata: None,
            extensions: std::collections::HashMap::new(),
        };
        let calls = provider.parse_tool_calls(&response);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "echo");
    }
}
