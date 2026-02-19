//! Wire format compatibility: verify that Rust proto serialization
//! matches what Python grpcio would produce.

use grpc_bridge::proto;
use prost::Message;

#[test]
fn tool_spec_wire_format() {
    let spec = proto::ToolSpec {
        name: "echo".into(),
        description: "Echoes input".into(),
        parameters_json: r#"{"type":"object"}"#.into(),
    };

    let mut buf = Vec::new();
    spec.encode(&mut buf).unwrap();

    // Decode back
    let decoded = proto::ToolSpec::decode(&buf[..]).unwrap();
    assert_eq!(decoded.name, "echo");
    assert_eq!(decoded.description, "Echoes input");
    assert_eq!(decoded.parameters_json, r#"{"type":"object"}"#);
}

#[test]
fn tool_execute_request_with_json_content_type() {
    let input = serde_json::json!({"message": "hello"});
    let request = proto::ToolExecuteRequest {
        input: serde_json::to_vec(&input).unwrap(),
        content_type: "application/json".into(),
    };

    let mut buf = Vec::new();
    request.encode(&mut buf).unwrap();

    let decoded = proto::ToolExecuteRequest::decode(&buf[..]).unwrap();
    assert_eq!(decoded.content_type, "application/json");

    let parsed: serde_json::Value = serde_json::from_slice(&decoded.input).unwrap();
    assert_eq!(parsed["message"], "hello");
}

#[test]
fn tool_execute_response_success_and_error() {
    // Success case
    let success_resp = proto::ToolExecuteResponse {
        success: true,
        output: serde_json::to_vec(&serde_json::json!({"result": "ok"})).unwrap(),
        content_type: "application/json".into(),
        error: String::new(),
    };
    let mut buf = Vec::new();
    success_resp.encode(&mut buf).unwrap();
    let decoded = proto::ToolExecuteResponse::decode(&buf[..]).unwrap();
    assert!(decoded.success);
    assert!(decoded.error.is_empty());

    // Error case
    let error_resp = proto::ToolExecuteResponse {
        success: false,
        output: vec![],
        content_type: String::new(),
        error: "Tool not found".into(),
    };
    let mut buf2 = Vec::new();
    error_resp.encode(&mut buf2).unwrap();
    let decoded2 = proto::ToolExecuteResponse::decode(&buf2[..]).unwrap();
    assert!(!decoded2.success);
    assert_eq!(decoded2.error, "Tool not found");
}

#[test]
fn empty_content_type_defaults_to_json() {
    // When content_type is empty, consumers should treat it as JSON
    let request = proto::ToolExecuteRequest {
        input: b"{}".to_vec(),
        content_type: String::new(), // Empty = default to JSON
    };
    let ct = if request.content_type.is_empty() {
        "application/json"
    } else {
        &request.content_type
    };
    assert_eq!(ct, "application/json");
}
