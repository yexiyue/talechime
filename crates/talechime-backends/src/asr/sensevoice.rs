use kaldi_fbank::{FbankOptions, OnlineFbank, WindowType};
use std::{
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
};
use talechime_ort::{
    session::{RunOptions, Session},
    value::Tensor,
};

enum Mode {
    Readback,
    Transcription,
}

impl Mode {
    fn metadata_keys(self) -> (&'static str, &'static str) {
        match self {
            Self::Readback => ("lang_zh", "without_itn"),
            Self::Transcription => ("lang_auto", "with_itn"),
        }
    }
}

/// CPU recognizer for verified SenseVoiceSmall INT8 files.
pub struct SenseVoice {
    session: Session,
    tokens: Vec<String>,
    mean: Vec<f32>,
    stddev: Vec<f32>,
    width: usize,
    shift: usize,
    language: i32,
    norm: i32,
}
impl SenseVoice {
    pub(super) fn load_files(
        model: &Path,
        token_file: &Path,
        threads: usize,
    ) -> anyhow::Result<Self> {
        Self::open(model, token_file, threads, Mode::Readback)
    }

    /// Load a standalone session with automatic language detection and inverse text normalization.
    pub fn for_transcription(model: &Path, token_file: &Path) -> anyhow::Result<Self> {
        Self::open(model, token_file, 4, Mode::Transcription)
    }

    /// Recognize one mono 16 kHz segment on the calling thread.
    pub fn transcribe_samples(
        &mut self,
        samples: &[f32],
    ) -> anyhow::Result<talechime_core::verification::Transcript> {
        self.transcribe(samples, &AtomicBool::new(false), &RunOptions::new()?)
    }

    fn open(model: &Path, token_file: &Path, threads: usize, mode: Mode) -> anyhow::Result<Self> {
        anyhow::ensure!((1..=32).contains(&threads), "invalid ASR threads");
        let session = talechime_ort::session_builder()?
            .with_intra_threads(threads)
            .map_err(|e| anyhow::anyhow!(e.to_string()))?
            .with_inter_threads(1)
            .map_err(|e| anyhow::anyhow!(e.to_string()))?
            .commit_from_file(model)
            .map_err(|e| anyhow::anyhow!(e.to_string()))?;
        let metadata = session.metadata()?;
        let get = |key| {
            metadata
                .custom(key)
                .ok_or_else(|| anyhow::anyhow!("missing SenseVoice metadata: {key}"))
        };
        let mean = get("neg_mean")?
            .split(',')
            .map(str::parse)
            .collect::<Result<Vec<f32>, _>>()?;
        let stddev = get("inv_stddev")?
            .split(',')
            .map(str::parse)
            .collect::<Result<Vec<f32>, _>>()?;
        let width = get("lfr_window_size")?.parse()?;
        let shift = get("lfr_window_shift")?.parse()?;
        let (language_key, norm_key) = mode.metadata_keys();
        let language = get(language_key)?.parse()?;
        let norm = get(norm_key)?.parse()?;
        anyhow::ensure!(
            width == 7 && shift == 6 && mean.len() == 560 && stddev.len() == 560,
            "unsupported SenseVoice frontend"
        );
        let mut tokens = Vec::new();
        for line in std::fs::read_to_string(token_file)?.lines() {
            let (text, id) = line
                .rsplit_once(' ')
                .ok_or_else(|| anyhow::anyhow!("invalid token"))?;
            let id: usize = id.parse()?;
            anyhow::ensure!(id == tokens.len(), "nonsequential ASR tokens");
            tokens.push(text.into());
        }
        drop(metadata);
        Ok(Self {
            session,
            tokens,
            mean,
            stddev,
            width,
            shift,
            language,
            norm,
        })
    }
    pub(super) fn transcribe(
        &mut self,
        samples: &[f32],
        cancelled: &AtomicBool,
        run_options: &RunOptions,
    ) -> anyhow::Result<talechime_core::verification::Transcript> {
        let fbank = frontend(samples);
        let frames = fbank.num_frames_ready() as usize;
        if frames == 0 {
            return Ok(talechime_core::verification::Transcript::text(String::new()));
        }
        let length = frames.div_ceil(self.shift);
        let dim = self.width * 80;
        let mut features = Vec::with_capacity(length * dim);
        for i in 0..length {
            for context in 0..self.width {
                let at = (i * self.shift + context)
                    .saturating_sub((self.width - 1) / 2)
                    .min(frames - 1);
                for (bin, x) in fbank.get_frame(at as i32).iter().enumerate() {
                    let col = context * 80 + bin;
                    features.push((x + self.mean[col]) * self.stddev[col]);
                }
            }
        }
        anyhow::ensure!(!cancelled.load(Ordering::Relaxed), "ASR cancelled");
        // ORT's single bounded Run completes on its owner; no overlapping use of session.
        let output = self.session.run_with_options(
            talechime_ort::inputs![
                "x"=>Tensor::from_array(([1,length,dim],features))?,
                "x_length"=>Tensor::from_array(([1],vec![length as i32]))?,
                "language"=>Tensor::from_array(([1],vec![self.language]))?,
                "text_norm"=>Tensor::from_array(([1],vec![self.norm]))?
            ],
            run_options,
        )?;
        anyhow::ensure!(!cancelled.load(Ordering::Relaxed), "ASR cancelled");
        let (shape, logits) = output[0].try_extract_tensor::<f32>()?;
        anyhow::ensure!(
            shape.len() == 3 && shape[0] == 1 && shape[2] as usize == self.tokens.len(),
            "unexpected ASR logits"
        );
        decode(&self.tokens, logits)
    }
}

fn decode(
    tokens: &[String],
    logits: &[f32],
) -> anyhow::Result<talechime_core::verification::Transcript> {
    let mut last = usize::MAX;
    let mut text = String::new();
    let mut labels: Vec<String> = Vec::new();
    for row in logits.chunks_exact(tokens.len()) {
        anyhow::ensure!(row.iter().all(|x| x.is_finite()), "nonfinite ASR logits");
        let token = row
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|x| x.0)
            .ok_or_else(|| anyhow::anyhow!("empty ASR logits"))?;
        if token != last && token != 0 {
            let piece = &tokens[token];
            if piece.starts_with("<|") {
                // Emotion/event/language tags are report metadata, not text.
                if !labels.iter().any(|label| label == piece) {
                    labels.push(piece.to_owned());
                }
            } else {
                text.push_str(piece);
            }
        }
        last = token;
    }
    Ok(talechime_core::verification::Transcript {
        text: text.replace('▁', " ").trim().to_owned(),
        labels,
    })
}

fn frontend(samples: &[f32]) -> OnlineFbank {
    let mut options = FbankOptions::default();
    options.frame_opts.dither = 0.0;
    options.frame_opts.snip_edges = true;
    options.frame_opts.window_type = WindowType::Hamming;
    options.mel_opts.num_bins = 80;
    options.mel_opts.high_freq = 0.0;
    let mut fbank = OnlineFbank::new(options);
    let scaled: Vec<f32> = samples.iter().map(|x| x * 32768.0).collect();
    fbank.accept_waveform(16000.0, &scaled);
    fbank.input_finished();
    fbank
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn transcription_and_readback_use_distinct_model_controls() {
        assert_eq!(
            Mode::Transcription.metadata_keys(),
            ("lang_auto", "with_itn")
        );
        assert_eq!(Mode::Readback.metadata_keys(), ("lang_zh", "without_itn"));
    }

    #[test]
    fn ctc_keeps_punctuation_and_separates_control_labels() -> anyhow::Result<()> {
        let tokens = [
            "<blank>",
            "<|zh|>",
            "<|NEUTRAL|>",
            "<|Speech|>",
            "<|withitn|>",
            "哈",
            "！",
        ]
        .map(String::from);
        let mut logits = Vec::new();
        for id in [1, 2, 3, 4, 5, 5, 0, 5, 6] {
            let mut row = vec![0.0; tokens.len()];
            row[id] = 1.0;
            logits.extend(row);
        }
        let result = decode(&tokens, &logits)?;
        assert_eq!(result.text, "哈哈！");
        assert_eq!(result.labels, tokens[1..5]);
        Ok(())
    }

    #[test]
    fn kaldi_frontend_matches_independent_fixed_numeric_golden() {
        // Generated with kaldi-native-fbank 1.22.3, not this Rust implementation.
        let golden: Vec<Vec<f32>> =
            serde_json::from_str(include_str!("fbank-golden.json")).unwrap();
        let samples: Vec<f32> = (0..640)
            .map(|i| ((i * 37) % 32768 - 16384) as f32 / 32768.0)
            .collect();
        let fbank = frontend(&samples);
        assert_eq!(fbank.num_frames_ready() as usize, golden.len());
        for (i, frame) in golden.iter().enumerate() {
            for (actual, expected) in fbank.get_frame(i as i32).iter().zip(frame) {
                assert!(
                    (actual - expected).abs() < 1e-3,
                    "{i}: {actual} vs {expected}"
                );
            }
        }
    }
}
