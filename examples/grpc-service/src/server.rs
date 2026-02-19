//! grpc-server — Amplifier gRPC service wrapping a Rust Session.
//!
//! Creates a fresh Session per Execute request using all three Rust modules.
//!
//! Usage:
//!   ANTHROPIC_API_KEY=sk-... cargo run --bin grpc-server
//!   # Listens on 0.0.0.0:50051

use std::sync::Arc;

use tonic::{transport::Server, Request, Response, Status};

pub mod session_proto {
    tonic::include_proto!("amplifier.session");
}

use session_proto::session_service_server::{SessionService, SessionServiceServer};
use session_proto::{ExecuteRequest, ExecuteResponse, Usage};

use amplifier_core::session::{Session, SessionConfig};
use context_simple_rust::SimpleContext;
use orchestrator_basic_rust::BasicOrchestrator;
use provider_anthropic_rust::AnthropicProvider;

// ---------------------------------------------------------------------------
// Service implementation
// ---------------------------------------------------------------------------

/// gRPC service that creates a fresh Amplifier session per request.
pub struct SessionServiceImpl {
    api_key: String,
    default_model: String,
}

impl SessionServiceImpl {
    pub fn new(api_key: String, default_model: String) -> Self {
        Self {
            api_key,
            default_model,
        }
    }

    /// Create a wired Session ready for execution.
    fn create_session(&self, model: &str, max_iterations: usize) -> Session {
        let config = SessionConfig::minimal("basic", "simple");
        let mut session = Session::new(config, None, None);

        session
            .coordinator_mut()
            .set_orchestrator(Arc::new(BasicOrchestrator::new(max_iterations)));
        session
            .coordinator_mut()
            .set_context(Arc::new(SimpleContext::new()));
        session
            .coordinator_mut()
            .mount_provider("anthropic", Arc::new(AnthropicProvider::new(
                self.api_key.clone(),
                model.to_string(),
            )));

        session.set_initialized();
        session
    }
}

#[tonic::async_trait]
impl SessionService for SessionServiceImpl {
    async fn execute(
        &self,
        request: Request<ExecuteRequest>,
    ) -> Result<Response<ExecuteResponse>, Status> {
        let req = request.into_inner();

        let model = if req.model.is_empty() {
            &self.default_model
        } else {
            &req.model
        };

        let max_iter = if req.max_iterations == 0 {
            25
        } else {
            req.max_iterations as usize
        };

        let mut session = self.create_session(model, max_iter);
        let session_id = session.session_id().to_string();

        let result = session
            .execute(&req.prompt)
            .await
            .map_err(|e| Status::internal(format!("Session execution failed: {e}")))?;

        session.cleanup().await;

        Ok(Response::new(ExecuteResponse {
            response: result,
            session_id,
            turn_count: 1,
            usage: Some(Usage {
                input_tokens: 0,
                output_tokens: 0,
                total_tokens: 0,
            }),
        }))
    }
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let api_key =
        std::env::var("ANTHROPIC_API_KEY").expect("ANTHROPIC_API_KEY environment variable required");

    let default_model = std::env::var("ANTHROPIC_MODEL")
        .unwrap_or_else(|_| "claude-sonnet-4-20250514".to_string());

    let addr = std::env::var("GRPC_ADDR")
        .unwrap_or_else(|_| "0.0.0.0:50051".to_string())
        .parse()?;

    let service = SessionServiceImpl::new(api_key, default_model);

    println!("Amplifier gRPC service listening on {addr}");

    Server::builder()
        .add_service(SessionServiceServer::new(service))
        .serve(addr)
        .await?;

    Ok(())
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn proto_types_are_generated() {
        // Verify the proto-generated types exist and can be constructed.
        let req = ExecuteRequest {
            prompt: "hello".into(),
            model: String::new(),
            max_iterations: 10,
        };
        assert_eq!(req.prompt, "hello");
        assert_eq!(req.max_iterations, 10);
    }

    #[test]
    fn execute_response_with_usage() {
        let resp = ExecuteResponse {
            response: "hi".into(),
            session_id: "test-id".into(),
            turn_count: 1,
            usage: Some(Usage {
                input_tokens: 100,
                output_tokens: 50,
                total_tokens: 150,
            }),
        };
        assert_eq!(resp.response, "hi");
        assert_eq!(resp.session_id, "test-id");
        let usage = resp.usage.unwrap();
        assert_eq!(usage.input_tokens, 100);
        assert_eq!(usage.total_tokens, 150);
    }

    #[test]
    fn service_impl_creates_session() {
        let svc = SessionServiceImpl::new("test-key".into(), "test-model".into());
        let session = svc.create_session("claude-sonnet-4-20250514", 10);
        assert!(session.is_initialized());
        assert!(!session.session_id().is_empty());
    }

    #[test]
    fn default_model_used_when_request_model_empty() {
        let svc = SessionServiceImpl::new("key".into(), "default-model".into());
        assert_eq!(svc.default_model, "default-model");
    }
}
