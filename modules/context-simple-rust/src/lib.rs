//! Simple in-memory context manager for Amplifier.
//!
//! Stores messages as `Vec<serde_json::Value>` behind `Mutex`.
//! Suitable for short conversations and testing.

use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex};

use amplifier_core::errors::ContextError;
use amplifier_core::traits::{ContextManager, Provider};
use serde_json::Value;

/// In-memory context manager.
///
/// Thread-safe via `Mutex`. All trait methods return immediately
/// (no I/O, no async work needed — the futures resolve synchronously).
pub struct SimpleContext {
    messages: Mutex<Vec<Value>>,
}

impl SimpleContext {
    /// Create an empty context.
    pub fn new() -> Self {
        Self {
            messages: Mutex::new(Vec::new()),
        }
    }
}

impl Default for SimpleContext {
    fn default() -> Self {
        Self::new()
    }
}

/// Approximate token count for a JSON value (chars / 4).
fn approx_tokens(value: &Value) -> i64 {
    let s = value.to_string();
    (s.len() as i64) / 4
}

impl ContextManager for SimpleContext {
    fn add_message(
        &self,
        message: Value,
    ) -> Pin<Box<dyn Future<Output = Result<(), ContextError>> + Send + '_>> {
        self.messages.lock().unwrap().push(message);
        Box::pin(async { Ok(()) })
    }

    fn get_messages_for_request(
        &self,
        token_budget: Option<i64>,
        _provider: Option<Arc<dyn Provider>>,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<Value>, ContextError>> + Send + '_>> {
        let all_msgs = self.messages.lock().unwrap().clone();

        let result = match token_budget {
            None => all_msgs,
            Some(budget) => {
                // Separate system messages (always kept) from the rest
                let mut system_msgs: Vec<Value> = Vec::new();
                let mut other_msgs: Vec<Value> = Vec::new();

                for msg in &all_msgs {
                    if msg.get("role").and_then(|r| r.as_str()) == Some("system") {
                        system_msgs.push(msg.clone());
                    } else {
                        other_msgs.push(msg.clone());
                    }
                }

                // Calculate tokens used by system messages
                let system_tokens: i64 = system_msgs.iter().map(|m| approx_tokens(m)).sum();
                let remaining_budget = budget - system_tokens;

                if remaining_budget <= 0 {
                    // Only system messages fit
                    system_msgs
                } else {
                    // Keep most recent non-system messages that fit within budget
                    let mut kept: Vec<Value> = Vec::new();
                    let mut used: i64 = 0;

                    // Walk from newest to oldest, keep what fits
                    for msg in other_msgs.iter().rev() {
                        let tokens = approx_tokens(msg);
                        if used + tokens <= remaining_budget {
                            kept.push(msg.clone());
                            used += tokens;
                        } else {
                            break;
                        }
                    }

                    // Reverse to restore chronological order
                    kept.reverse();

                    // System messages first, then kept non-system messages
                    let mut result = system_msgs;
                    result.extend(kept);
                    result
                }
            }
        };

        Box::pin(async move { Ok(result) })
    }

    fn get_messages(
        &self,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<Value>, ContextError>> + Send + '_>> {
        let msgs = self.messages.lock().unwrap().clone();
        Box::pin(async move { Ok(msgs) })
    }

    fn set_messages(
        &self,
        messages: Vec<Value>,
    ) -> Pin<Box<dyn Future<Output = Result<(), ContextError>> + Send + '_>> {
        *self.messages.lock().unwrap() = messages;
        Box::pin(async { Ok(()) })
    }

    fn clear(&self) -> Pin<Box<dyn Future<Output = Result<(), ContextError>> + Send + '_>> {
        self.messages.lock().unwrap().clear();
        Box::pin(async { Ok(()) })
    }
}

#[cfg(test)]
mod tests {
    use amplifier_core::traits::ContextManager;
    use serde_json::json;
    use std::sync::Arc;

    use super::SimpleContext;

    #[tokio::test]
    async fn add_and_get_messages() {
        let ctx = SimpleContext::new();
        ctx.add_message(json!({"role": "user", "content": "hello"}))
            .await
            .unwrap();
        ctx.add_message(json!({"role": "assistant", "content": "hi"}))
            .await
            .unwrap();
        let msgs = ctx.get_messages().await.unwrap();
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[0]["role"], "user");
        assert_eq!(msgs[1]["role"], "assistant");
    }

    #[tokio::test]
    async fn set_messages_replaces_all() {
        let ctx = SimpleContext::new();
        ctx.add_message(json!({"role": "user", "content": "old"}))
            .await
            .unwrap();
        ctx.set_messages(vec![json!({"role": "system", "content": "new"})])
            .await
            .unwrap();
        let msgs = ctx.get_messages().await.unwrap();
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0]["role"], "system");
    }

    #[tokio::test]
    async fn clear_removes_all() {
        let ctx = SimpleContext::new();
        ctx.add_message(json!({"role": "user", "content": "hello"}))
            .await
            .unwrap();
        ctx.clear().await.unwrap();
        let msgs = ctx.get_messages().await.unwrap();
        assert!(msgs.is_empty());
    }

    #[tokio::test]
    async fn get_messages_for_request_no_budget_returns_all() {
        let ctx = SimpleContext::new();
        ctx.add_message(json!({"role": "user", "content": "hello"}))
            .await
            .unwrap();
        ctx.add_message(json!({"role": "assistant", "content": "hi there"}))
            .await
            .unwrap();
        let msgs = ctx.get_messages_for_request(None, None).await.unwrap();
        assert_eq!(msgs.len(), 2);
    }

    #[tokio::test]
    async fn get_messages_for_request_with_budget_compacts() {
        let ctx = SimpleContext::new();
        // System message should always be kept
        ctx.add_message(json!({"role": "system", "content": "You are helpful."}))
            .await
            .unwrap();
        // Add several user/assistant messages to exceed a small budget
        for i in 0..10 {
            ctx.add_message(json!({"role": "user", "content": format!("message number {i} with some extra text to take up space")}))
                .await
                .unwrap();
            ctx.add_message(json!({"role": "assistant", "content": format!("response number {i} with some extra text to take up space")}))
                .await
                .unwrap();
        }
        // Use a small token budget — should drop oldest non-system messages
        let msgs = ctx.get_messages_for_request(Some(50), None).await.unwrap();
        // Should have fewer messages than the full 21
        assert!(
            msgs.len() < 21,
            "Expected compaction, got {} messages",
            msgs.len()
        );
        // System message should be preserved
        assert_eq!(msgs[0]["role"], "system");
        // Most recent messages should be preserved (last message is assistant response 9)
        let last = msgs.last().unwrap();
        assert_eq!(last["role"], "assistant");
    }

    #[test]
    fn is_arc_compatible() {
        let _ctx: Arc<dyn ContextManager> = Arc::new(SimpleContext::new());
    }
}
