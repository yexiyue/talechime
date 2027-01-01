//! Identities for immutable model resources and their concrete execution path.
use std::path::Path;
use talechime_protocol::Device;

// Recompute performance choices and audio derived from a different execution graph.
pub(crate) const CANDLE_RUNTIME: &str = "candle-0.11.1:66a38f2d";

pub(crate) fn identity(
    implementation: &str,
    revision: &str,
    device: Device,
    directory: &Path,
) -> String {
    let directory = directory
        .canonicalize()
        .unwrap_or_else(|_| directory.to_owned());
    serde_json::json!({
        "implementation": implementation,
        "runtime": CANDLE_RUNTIME,
        "version": env!("CARGO_PKG_VERSION"),
        "revision": revision,
        "text_semantics_revision": crate::TEXT_SEMANTICS_REVISION,
        "device": device,
        "os": std::env::consts::OS,
        "arch": std::env::consts::ARCH,
        "directory": directory,
    })
    .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runtime_identity_tracks_locked_candle() {
        let (version, revision) = CANDLE_RUNTIME.split_once(':').unwrap();
        let core = include_str!("../../../Cargo.lock")
            .split("[[package]]")
            .find(|p| p.trim_start().starts_with(r#"name = "candle-core""#))
            .unwrap();
        assert!(core.contains(&format!(
            r#"version = "{}""#,
            version.strip_prefix("candle-").unwrap()
        )));
        assert!(core.contains(&format!("candle?rev={revision}")));
    }

    #[test]
    fn execution_paths_and_resource_revisions_have_distinct_identities() {
        let directory = Path::new("models");
        let base = identity("nano-candle", "revision-1", Device::Cpu, directory);
        assert_eq!(
            base,
            identity("nano-candle", "revision-1", Device::Cpu, directory)
        );
        for other in [
            identity("nano-alternative", "revision-1", Device::Cpu, directory),
            identity("nano-candle", "revision-2", Device::Cpu, directory),
            identity("nano-candle", "revision-1", Device::Metal, directory),
            identity("nano-candle", "revision-1", Device::Cpu, Path::new("other")),
        ] {
            assert_ne!(base, other);
        }
    }
}
