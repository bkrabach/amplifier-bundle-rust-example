//! Type conversion between amplifier-core and unified-llm type systems.
//!
//! All conversions are mechanical field mapping — no business logic.

use amplifier_core::errors::ProviderError;
use amplifier_core::messages::{ChatRequest, ChatResponse};

/// Convert amplifier ChatRequest → unified-llm Request (stub).
pub fn to_unified_request(
    _request: &ChatRequest,
    _model: &str,
) -> unified_llm_types::Request {
    todo!("Task 2.2")
}

/// Convert unified-llm Response → amplifier ChatResponse (stub).
pub fn from_unified_response(
    _response: unified_llm_types::Response,
) -> ChatResponse {
    todo!("Task 2.3")
}

/// Convert unified-llm Error → amplifier ProviderError (stub).
pub fn from_unified_error(
    _error: unified_llm_types::Error,
) -> ProviderError {
    todo!("Task 2.4")
}
