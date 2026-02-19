//! grpc-client — CLI client for the Amplifier gRPC service.
//!
//! Usage:
//!   cargo run --bin grpc-client -- "Your prompt here"
//!   AMPLIFIER_GRPC_ADDR=http://localhost:50051 cargo run --bin grpc-client -- "Hello!"

pub mod session_proto {
    tonic::include_proto!("amplifier.session");
}

use session_proto::session_service_client::SessionServiceClient;
use session_proto::ExecuteRequest;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let addr = std::env::var("AMPLIFIER_GRPC_ADDR")
        .unwrap_or_else(|_| "http://localhost:50051".to_string());

    let prompt = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "Hello! What is 2+2?".to_string());

    let model = std::env::var("ANTHROPIC_MODEL").unwrap_or_default();

    let max_iterations = std::env::var("MAX_ITERATIONS")
        .ok()
        .and_then(|v| v.parse::<i32>().ok())
        .unwrap_or(25);

    println!("Connecting to {addr}...");

    let mut client = SessionServiceClient::connect(addr).await?;

    let response = client
        .execute(ExecuteRequest {
            prompt,
            model,
            max_iterations,
        })
        .await?;

    let resp = response.into_inner();
    println!("{}", resp.response);
    println!("---");
    println!("Session: {}", resp.session_id);
    println!("Turns: {}", resp.turn_count);
    if let Some(usage) = resp.usage {
        println!(
            "Tokens: {} in / {} out / {} total",
            usage.input_tokens, usage.output_tokens, usage.total_tokens
        );
    }

    Ok(())
}
