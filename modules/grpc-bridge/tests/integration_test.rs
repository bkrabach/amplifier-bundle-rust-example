//! Integration test: start a mock gRPC ToolService, connect via GrpcToolBridge,
//! and verify the full round-trip.

use grpc_bridge::proto;
use grpc_bridge::proto::tool_service_server::{ToolService, ToolServiceServer};
use grpc_bridge::GrpcToolBridge;

use amplifier_core::traits::Tool;
use serde_json::json;
use std::sync::Arc;
use tonic::{Request, Response, Status};

/// Mock ToolService that echoes input.
struct MockEchoService;

#[tonic::async_trait]
impl ToolService for MockEchoService {
    async fn get_spec(
        &self,
        _: Request<proto::Empty>,
    ) -> Result<Response<proto::ToolSpec>, Status> {
        Ok(Response::new(proto::ToolSpec {
            name: "mock-echo".into(),
            description: "Echoes input back".into(),
            parameters_json: r#"{"type": "object", "properties": {"message": {"type": "string"}}}"#
                .into(),
        }))
    }

    async fn execute(
        &self,
        request: Request<proto::ToolExecuteRequest>,
    ) -> Result<Response<proto::ToolExecuteResponse>, Status> {
        let input: serde_json::Value = serde_json::from_slice(&request.into_inner().input)
            .map_err(|e| Status::invalid_argument(format!("Bad JSON: {e}")))?;
        let output = json!({"echoed": input.get("message").unwrap_or(&json!("(empty)"))});
        Ok(Response::new(proto::ToolExecuteResponse {
            success: true,
            output: serde_json::to_vec(&output).unwrap(),
            content_type: "application/json".into(),
            error: String::new(),
        }))
    }
}

#[tokio::test]
async fn full_roundtrip_connect_spec_execute() {
    // Start mock server on a random port
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();

    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(ToolServiceServer::new(MockEchoService))
            .serve_with_incoming(tokio_stream::wrappers::TcpListenerStream::new(listener))
            .await
            .unwrap();
    });

    // Give server a moment to start
    tokio::time::sleep(std::time::Duration::from_millis(100)).await;

    // Connect bridge
    let bridge = GrpcToolBridge::connect(&format!("http://{addr}"))
        .await
        .unwrap();

    // Verify spec
    assert_eq!(bridge.name(), "mock-echo");
    assert_eq!(bridge.description(), "Echoes input back");
    let spec = bridge.get_spec();
    assert_eq!(spec.name, "mock-echo");

    // Execute tool
    let result = bridge
        .execute(json!({"message": "hello world"}))
        .await
        .unwrap();
    assert!(result.success);
    let output = result.output.unwrap();
    assert_eq!(output["echoed"], "hello world");
}

#[tokio::test]
async fn bridge_is_arc_dyn_tool() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();

    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(ToolServiceServer::new(MockEchoService))
            .serve_with_incoming(tokio_stream::wrappers::TcpListenerStream::new(listener))
            .await
            .unwrap();
    });

    tokio::time::sleep(std::time::Duration::from_millis(100)).await;

    let bridge = GrpcToolBridge::connect(&format!("http://{addr}"))
        .await
        .unwrap();
    let tool: Arc<dyn Tool> = Arc::new(bridge);

    // Use through the trait object
    let result = tool
        .execute(json!({"message": "via trait"}))
        .await
        .unwrap();
    assert!(result.success);
    assert_eq!(result.output.unwrap()["echoed"], "via trait");
}
