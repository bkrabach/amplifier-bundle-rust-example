# amplifier-bundle-rust-example

Proof-of-concept bundle providing Rust-native implementations of core
Amplifier modules. Demonstrates a complete AI agent session with zero
Python in the process.

## What's Inside

### Modules

| Module | Trait | Description |
|--------|-------|-------------|
| `provider-anthropic-rust` | `Provider` | Wraps unified-llm Anthropic adapter |
| `orchestrator-basic-rust` | `Orchestrator` | Agent loop with tool dispatch |
| `context-simple-rust` | `ContextManager` | In-memory message history |

### Examples

| Binary | Description |
|--------|-------------|
| `hello-rust` | Standalone CLI agent — single binary, real LLM call |
| `grpc-server` | gRPC service wrapping Amplifier sessions |
| `grpc-client` | CLI client for the gRPC service |

## Quick Start

### Prerequisites

- Rust stable toolchain (`rustup`)
- `protoc` (for gRPC service only): `apt install protobuf-compiler`
- `ANTHROPIC_API_KEY` environment variable

### Standalone Agent

```bash
ANTHROPIC_API_KEY=your-key cargo run --release -p hello-rust -- "Hello, what is 2+2?"
```

### gRPC Service

```bash
# Start server
ANTHROPIC_API_KEY=your-key cargo run --bin grpc-server

# In another terminal
cargo run --bin grpc-client -- "Hello, what is 2+2?"
```

## Architecture

This bundle demonstrates the pure Rust path through the Amplifier ecosystem:

```
hello-rust (binary)
  |-- amplifier-core (Rust kernel)
  |-- provider-anthropic-rust
  |     |-- amplifier-core (Provider trait)
  |     |-- unified-llm (Anthropic HTTP client)
  |-- orchestrator-basic-rust
  |     |-- amplifier-core (Orchestrator trait)
  |-- context-simple-rust
        |-- amplifier-core (ContextManager trait)
```

Zero Python. Single binary. Sub-millisecond startup.

## Bundle Structure

```
behaviors/
  provider-anthropic-rust.yaml    # Individual behavior
  orchestrator-basic-rust.yaml
  context-simple-rust.yaml
  rust-agent.yaml                 # Combined behavior
modules/
  provider-anthropic-rust/        # Rust crate
  orchestrator-basic-rust/        # Rust crate
  context-simple-rust/            # Rust crate
examples/
  hello-rust/                     # CLI agent
  grpc-service/                   # gRPC server + client
```

## Tests

```bash
cargo test --workspace
```

## License

MIT
