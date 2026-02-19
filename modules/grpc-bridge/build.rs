fn main() -> Result<(), Box<dyn std::error::Error>> {
    tonic_build::configure()
        .build_server(true) // Need server for integration tests
        .compile_protos(&["../../proto/amplifier_module.proto"], &["../../proto"])?;
    Ok(())
}
