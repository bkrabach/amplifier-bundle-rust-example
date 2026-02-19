---
bundle:
  name: rust-example
  version: 0.1.0
  description: Pure Rust Amplifier modules — provider, orchestrator, context manager
---

# Rust Example Bundle

Proof-of-concept bundle providing Rust-native implementations of core
Amplifier modules. Demonstrates pure Rust agent sessions with zero Python.

## Behaviors

- `provider-anthropic-rust` — Anthropic provider via unified-llm
- `orchestrator-basic-rust` — Basic agent loop with tool dispatch
- `context-simple-rust` — In-memory conversation context
- `rust-agent` — Combined: all three modules for a complete agent
