//! Pinned Rostrum speech head. Attribution and licensing: docs/dialogue.md.
use super::{IsolationError, Result, signal::BINS};
use crate::{PinnedFile, PinnedManifest};
use std::path::Path;
use talechime_ort::{session::Session, value::Tensor};

const FILE: &str = "bandit_v2_speech.onnx";
pub(super) const MANIFEST: PinnedManifest = PinnedManifest {
    repo: "rostrumstudios/bandit-v2",
    revision: "45ebc82c605dd67b730a357ff0917cf1add6e2a6",
    files: &[PinnedFile {
        name: FILE,
        size: 80_780_627,
        sha256: "33a0c717281c33d582a6d958da12c7e50aa2a91281f0e8e525784b236bf509fb",
    }],
};

pub(super) struct Bandit(Session);

impl Bandit {
    pub(super) fn load(cache: &Path) -> Result<Self> {
        let bytes = MANIFEST
            .read_verified(cache, FILE)
            .map_err(|_| IsolationError::ResourceUnavailable)?;
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(4));
        let session = open(&bytes, threads).map_err(|_| IsolationError::InferenceFailed)?;
        if session.inputs().len() != 1 || session.outputs().len() != 1 {
            return Err(IsolationError::InvalidOutput);
        }
        Ok(Self(session))
    }

    pub(super) fn infer(&mut self, spectrum: Vec<f32>) -> Result<Vec<f32>> {
        let frames = spectrum.len() / (BINS * 2);
        let input = Tensor::from_array(([1, frames, BINS, 2], spectrum))
            .map_err(|_| IsolationError::InvalidInput)?;
        let outputs = self
            .0
            .run(talechime_ort::inputs![input])
            .map_err(|_| IsolationError::InferenceFailed)?;
        let (shape, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|_| IsolationError::InvalidOutput)?;
        unpack(shape, data, frames)
    }
}

fn open(bytes: &[u8], threads: usize) -> talechime_ort::Result<Session> {
    talechime_ort::session_builder()?
        .with_intra_threads(threads)?
        .commit_from_memory(bytes)
}

fn unpack(shape: &[i64], data: &[f32], frames: usize) -> Result<Vec<f32>> {
    if shape != [1, BINS as i64, frames as i64, 2] || data.len() != frames * BINS * 2 {
        return Err(IsolationError::InvalidOutput);
    }
    // The exported head returns frequency-major pairs, unlike its input.
    let mut ordered = vec![0.; data.len()];
    for (bin, row) in data.chunks_exact(2 * frames).enumerate() {
        for (index, pair) in row.as_chunks::<2>().0.iter().enumerate() {
            let start = 2 * (index * BINS + bin);
            ordered[start..start + 2].copy_from_slice(pair);
        }
    }
    Ok(ordered)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_complex_pairs_when_transposing() {
        let input: Vec<_> = (0..4 * BINS).map(|i| i as f32).collect();
        let shape = [1, BINS as i64, 2, 2];
        let result = unpack(&shape, &input, 2).unwrap();
        assert_eq!(&result[..4], &[0., 1., 4., 5.]);
        assert_eq!(&result[2 * BINS..2 * BINS + 4], &[2., 3., 6., 7.]);
        assert_eq!(
            unpack(&[1, 2, BINS as i64, 2], &input, 2),
            Err(IsolationError::InvalidOutput)
        );
        assert_eq!(
            unpack(&shape, &input[1..], 2),
            Err(IsolationError::InvalidOutput)
        );
    }
}
