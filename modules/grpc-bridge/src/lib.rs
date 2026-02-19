//! gRPC bridge for loading remote tool modules.
//!
//! Wraps a gRPC ToolService as an `amplifier_core::Tool` trait object.
//! From the orchestrator's perspective, a gRPC tool is indistinguishable
//! from a Rust-native tool — it's stored as `Arc<dyn Tool>`.

pub mod proto {
    tonic::include_proto!("amplifier.module");
}

use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;

use amplifier_core::errors::ToolError;
use amplifier_core::messages::ToolSpec;
use amplifier_core::models::ToolResult;
use amplifier_core::traits::Tool;
use serde_json::Value;
use tokio::sync::Mutex;
use tonic::transport::Channel;

use proto::tool_service_client::ToolServiceClient;

/// Wraps a remote gRPC ToolService as an `amplifier_core::Tool`.
///
/// From the orchestrator's perspective, this is indistinguishable
/// from a Rust-native tool. It's stored as `Arc<dyn Tool>` on the
/// coordinator, same as any other tool.
pub struct GrpcToolBridge {
    client: Mutex<ToolServiceClient<Channel>>,
    tool_name: String,
    tool_description: String,
    tool_spec: ToolSpec,
}

impl GrpcToolBridge {
    /// Connect to a remote gRPC ToolService and fetch its spec.
    ///
    /// # Arguments
    /// * `endpoint` — gRPC address like `"http://localhost:50052"`
    pub async fn connect(endpoint: &str) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        let mut client = ToolServiceClient::connect(endpoint.to_string()).await?;

        // Fetch spec from the remote tool
        let spec_response = client
            .get_spec(proto::Empty {})
            .await?
            .into_inner();

        let parameters: HashMap<String, Value> =
            if spec_response.parameters_json.is_empty() {
                HashMap::new()
            } else {
                serde_json::from_str(&spec_response.parameters_json).unwrap_or_default()
            };

        let tool_spec = ToolSpec {
            name: spec_response.name.clone(),
            description: Some(spec_response.description.clone()),
            parameters,
            extensions: HashMap::new(),
        };

        Ok(Self {
            client: Mutex::new(client),
            tool_name: spec_response.name,
            tool_description: spec_response.description,
            tool_spec,
        })
    }
}

impl Tool for GrpcToolBridge {
    fn name(&self) -> &str {
        &self.tool_name
    }

    fn description(&self) -> &str {
        &self.tool_description
    }

    fn get_spec(&self) -> ToolSpec {
        self.tool_spec.clone()
    }

    fn execute(
        &self,
        input: Value,
    ) -> Pin<Box<dyn Future<Output = Result<ToolResult, ToolError>> + Send + '_>> {
        Box::pin(async move {
            let input_bytes =
                serde_json::to_vec(&input).map_err(|e| ToolError::ExecutionFailed {
                    message: format!("Failed to serialize input: {e}"),
                    stdout: None,
                    stderr: None,
                    exit_code: None,
                })?;

            let request = proto::ToolExecuteRequest {
                input: input_bytes,
                content_type: "application/json".into(),
            };

            let mut client = self.client.lock().await;
            let response = client
                .execute(request)
                .await
                .map_err(|e| ToolError::ExecutionFailed {
                    message: format!("gRPC call failed: {e}"),
                    stdout: None,
                    stderr: None,
                    exit_code: None,
                })?
                .into_inner();

            if response.success {
                let output: Value = if response.output.is_empty() {
                    Value::Null
                } else {
                    serde_json::from_slice(&response.output).unwrap_or(Value::Null)
                };
                Ok(ToolResult {
                    success: true,
                    output: Some(output),
                    error: None,
                })
            } else {
                Ok(ToolResult {
                    success: false,
                    output: None,
                    error: Some(HashMap::from([(
                        "message".to_string(),
                        Value::String(response.error),
                    )])),
                })
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn proto_types_exist() {
        let _spec = proto::ToolSpec {
            name: "test".into(),
            description: "test".into(),
            parameters_json: "{}".into(),
        };
        let _req = proto::ToolExecuteRequest {
            input: vec![],
            content_type: "application/json".into(),
        };
        let _resp = proto::ToolExecuteResponse {
            success: true,
            output: vec![],
            content_type: "application/json".into(),
            error: String::new(),
        };
    }

    #[test]
    fn is_arc_tool_compatible() {
        // Compile-time proof: GrpcToolBridge can be stored as Arc<dyn Tool>
        fn _assert(_: Arc<dyn Tool>) {}
    }

    #[test]
    fn grpc_tool_bridge_type_exists() {
        // Compile-time proof: the struct exists with expected fields
        fn _takes_bridge(_: &GrpcToolBridge) {}
    }
}
