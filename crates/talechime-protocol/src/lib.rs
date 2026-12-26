//! Versioned JSON Lines messages shared by the reader and listening program.
//!
//! This crate intentionally has no model, playback or process dependencies.

mod codec;
pub mod headings;
mod message;
mod params;
mod style;
mod verification;

pub use codec::*;
pub use message::*;
pub use params::*;
pub use style::*;
pub use verification::*;

/// Supported protocol major version.
pub const PROTOCOL_VERSION: u32 = 7;
/// Maximum encoded message size, excluding the line terminator.
pub const MAX_MESSAGE_BYTES: usize = 16 * 1024 * 1024;

/// SHA-256 of the exact UTF-8 snapshot, before any speech normalization.
pub fn text_hash(text: &str) -> String {
    use sha2::{Digest, Sha256};
    hex::encode(Sha256::digest(text.as_bytes()))
}

#[test]
fn text_hash_preserves_lowercase_hex_and_leading_zeroes() {
    assert_eq!(
        text_hash("abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
}
