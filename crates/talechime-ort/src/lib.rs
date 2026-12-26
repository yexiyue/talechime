//! One ONNX Runtime environment per process. Sessions remain owned by their
//! callers, including their thread settings, input tensors and cancellation.
use ort::{environment::Environment, session::builder::SessionBuilder};
use std::sync::LazyLock;

pub use ort::{Result, ep, info, inputs, session, value};

// ORT 2.0 rc.15 rejects a second environment even after the first is dropped.
static ENVIRONMENT: LazyLock<Result<Environment>> =
    LazyLock::new(|| ort::init().with_telemetry(false).build());

/// Start an independent session using the process-wide environment.
pub fn session_builder() -> Result<SessionBuilder> {
    let env = ENVIRONMENT
        .as_ref()
        .map_err(|error| ort::Error::new(error.to_string()))?;
    session::Session::builder(env)
}

#[cfg(test)]
mod tests {
    #[test]
    fn independent_builders_share_one_environment_across_threads() {
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    for _ in 0..2 {
                        super::session_builder().unwrap();
                    }
                });
            }
        });
    }
}
