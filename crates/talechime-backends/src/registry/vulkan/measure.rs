use anyhow::{Context, Result, ensure};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::time::Instant;
use talechime_core::{
    backend::{AudioChunk, Backend, SegmentRequest},
    params::GenerationParams,
};
use talechime_protocol::ParamValue;

pub(super) const TEXTS: [&str; 2] = [
    "你好，今天我们一起读书。",
    "清晨的阳光穿过窗户，落在书桌旁边。小朋友轻轻翻开昨天没有读完的故事，听见院子里的鸟儿唱起了歌，便笑着把书里的第一句话读了出来。",
];
pub(super) const SEED: u64 = 42;
const ABBA: [usize; 8] = [0, 1, 1, 0, 0, 1, 1, 0];

pub(super) struct Workload<'a> {
    voice: &'a str,
    params: GenerationParams,
    stop: &'static str,
}

#[derive(Debug, Serialize, Clone)]
pub(super) struct Sample {
    seconds: f64,
    audio_seconds: f64,
    rtf: f64,
    first_seconds: f64,
    stop: &'static str,
    vulkan_context_peak_bytes: u64,
    // Used in memory only. Even a single unexplained drift needs review.
    #[serde(skip)]
    pcm: [u8; 32],
}

#[derive(Serialize)]
pub(super) struct Comparison {
    // short/long, then baseline/candidate, four hot runs each.
    samples: [[Vec<Sample>; 2]; 2],
    pub same_audio: bool,
    pub accepted: bool,
}

fn median(samples: &[Sample], value: fn(&Sample) -> f64) -> f64 {
    let mut values: Vec<_> = samples.iter().map(value).collect();
    values.sort_by(f64::total_cmp);
    (values[1] + values[2]) / 2.0
}

impl Comparison {
    fn evaluate(samples: [[Vec<Sample>; 2]; 2], automatic: bool) -> Self {
        let mut gain = false;
        let mut performance = true;
        let mut same_audio = true;
        for [a, b] in &samples {
            same_audio &= a
                .iter()
                .chain(b)
                .all(|s| s.pcm == a[0].pcm && s.audio_seconds == a[0].audio_seconds);
            let base = median(a, |s| s.rtf);
            let next = median(b, |s| s.rtf);
            performance &= median(b, |s| s.first_seconds) <= median(a, |s| s.first_seconds) * 1.10;
            if automatic {
                performance &=
                    next <= base && median(b, |s| s.seconds) <= median(a, |s| s.seconds) * 0.85;
            } else {
                gain |= next <= base * 0.95;
                performance &= next <= base * 1.03;
            }
        }
        Self {
            samples,
            same_audio,
            accepted: same_audio && performance && (automatic || gain),
        }
    }
}

impl<'a> Workload<'a> {
    pub fn new(voice: &'a str, omni: bool) -> Self {
        let mut params = GenerationParams::new();
        if omni {
            params.insert("language", ParamValue::Text("zh".into()));
        }
        Self {
            voice,
            params,
            stop: if omni { "completed_unit" } else { "eos" },
        }
    }

    fn request<'b>(&'b self, text: &'b str) -> SegmentRequest<'b> {
        SegmentRequest {
            text,
            voice: self.voice,
            style: None,
            params: &self.params,
            seed: SEED,
        }
    }

    async fn run(&self, backend: &dyn Backend, text: &str) -> Result<Sample> {
        backend.validate_unit(text)?;
        let start = Instant::now();
        let mut stream = backend.stream_unit(self.request(text)).await?;
        let mut first = None;
        let mut rate = None;
        let mut audio = Vec::new();
        while let AudioChunk::Pcm(pcm) = stream
            .recv()
            .await
            .context("incomplete calibration stream")??
        {
            let arrival = start.elapsed().as_secs_f64();
            pcm.duration_ms()?;
            ensure!(
                pcm.channels == 1 && *rate.get_or_insert(pcm.sample_rate) == pcm.sample_rate,
                "PCM format changed"
            );
            first.get_or_insert(arrival);
            ensure!(
                audio.len() + pcm.samples.len() <= 120 * pcm.sample_rate as usize,
                "calibration audio exceeds budget"
            );
            audio.extend(pcm.samples);
        }
        let seconds = start.elapsed().as_secs_f64();
        let first_seconds = first.context("empty calibration stream")?;
        let rate = rate.context("missing PCM sample rate")?;
        let audio_seconds = audio.len() as f64 / f64::from(rate);
        ensure!(
            first_seconds > 0.0 && audio_seconds >= 0.25 && audio.iter().any(|x| x.abs() > 1e-4),
            "silent or truncated calibration audio"
        );
        let mut hash = Sha256::new();
        hash.update(rate.to_le_bytes());
        for sample in audio {
            hash.update(sample.to_le_bytes());
        }
        Ok(Sample {
            seconds,
            audio_seconds,
            rtf: seconds / audio_seconds,
            first_seconds,
            stop: self.stop,
            vulkan_context_peak_bytes: 0,
            pcm: hash.finalize().into(),
        })
    }

    pub async fn observe(&self, backend: &dyn Backend) -> Result<()> {
        for text in TEXTS {
            self.run(backend, text).await?;
        }
        Ok(())
    }

    async fn cancel_and_reuse(&self, backend: &dyn Backend) -> Result<()> {
        let before = self.run(backend, TEXTS[0]).await?;
        let mut stream = backend.stream_unit(self.request(TEXTS[1])).await?;
        ensure!(
            matches!(
                stream.recv().await.context("missing cancellation PCM")??,
                AudioChunk::Pcm(_)
            ),
            "missing first PCM"
        );
        drop(stream);
        let after = self.run(backend, TEXTS[0]).await?;
        ensure!(
            before.pcm == after.pcm,
            "output changed after cancellation; review required"
        );
        Ok(())
    }

    pub async fn compare(
        &self,
        a: &dyn Backend,
        b: &dyn Backend,
        automatic: bool,
        peak: impl Fn() -> Result<u64>,
    ) -> Result<Comparison> {
        self.cancel_and_reuse(b).await?;
        let mut samples: [[Vec<Sample>; 2]; 2] = Default::default();
        for (text, group) in TEXTS.into_iter().zip(&mut samples) {
            for backend in [a, b] {
                self.run(backend, text).await?;
                peak()?;
            }
            for index in ABBA {
                let mut sample = self.run([a, b][index], text).await?;
                sample.vulkan_context_peak_bytes = peak()?;
                group[index].push(sample);
            }
        }
        Ok(Comparison::evaluate(samples, automatic))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use talechime_core::backend::{BackendError, Pcm, Streaming};
    use talechime_protocol::Capabilities;
    use tokio::sync::mpsc;

    fn sample(seconds: f64) -> Sample {
        Sample {
            seconds,
            audio_seconds: 1.,
            rtf: seconds,
            first_seconds: 0.1,
            stop: "eos",
            vulkan_context_peak_bytes: 1,
            pcm: [0; 32],
        }
    }

    fn pair(short: f64, long: f64) -> [[Vec<Sample>; 2]; 2] {
        [short, long].map(|seconds| [vec![sample(1.); 4], vec![sample(seconds); 4]])
    }

    #[test]
    fn independent_acceptance_and_median_thresholds() {
        assert!(Comparison::evaluate(pair(0.95, 1.03), false).accepted);
        assert!(!Comparison::evaluate(pair(0.951, 1.0), false).accepted);
        assert!(!Comparison::evaluate(pair(0.80, 1.031), false).accepted);
        assert!(!Comparison::evaluate(pair(0.80, 0.851), true).accepted);
        assert!(Comparison::evaluate(pair(0.85, 0.85), true).accepted);
        let mut runs = pair(0.8, 0.8);
        runs[0][1][0].seconds = 10.;
        assert!(Comparison::evaluate(runs.clone(), true).accepted);
        for sample in &mut runs[1][1] {
            sample.first_seconds = 0.111;
        }
        for auto in [true, false] {
            assert!(!Comparison::evaluate(runs.clone(), auto).accepted);
        }
    }

    #[test]
    fn faster_audio_with_drift_or_a_short_tail_requires_review() {
        for auto in [true, false] {
            let mut runs = pair(0.5, 0.5);
            runs[0][1][3].pcm[0] = 1;
            assert!(!Comparison::evaluate(runs, auto).accepted);
            let mut runs = pair(0.5, 0.5);
            runs[1][1][2].audio_seconds = 0.25;
            assert!(!Comparison::evaluate(runs, auto).accepted);
        }
    }

    struct Fixture(bool);
    impl Backend for Fixture {
        fn capabilities(&self) -> Capabilities {
            unreachable!()
        }
        fn validate_unit(&self, _: &str) -> Result<(), BackendError> {
            Ok(())
        }
        fn stream<'a>(&'a self, request: SegmentRequest<'a>) -> Streaming<'a> {
            Box::pin(async move {
                assert_eq!(request.seed, SEED);
                assert_eq!(request.voice, "fixture");
                let (tx, rx) = mpsc::channel(2);
                tx.send(Ok(AudioChunk::Pcm(Pcm {
                    channels: 1,
                    sample_rate: 8000,
                    samples: vec![0.2; 4000],
                })))
                .await
                .unwrap();
                if self.0 {
                    tx.send(Ok(AudioChunk::End)).await.unwrap();
                }
                Ok(rx)
            })
        }
    }

    #[tokio::test]
    async fn partial_stream_is_never_a_timing_and_cancellation_is_reusable() -> Result<()> {
        let work = Workload::new("fixture", false);
        assert!(work.run(&Fixture(false), TEXTS[0]).await.is_err());
        work.cancel_and_reuse(&Fixture(true)).await?;
        let comparison = work
            .compare(&Fixture(true), &Fixture(true), true, || Ok(1))
            .await?;
        assert!(comparison.same_audio);
        assert!(
            comparison
                .samples
                .iter()
                .flatten()
                .all(|runs| runs.len() == 4)
        );
        assert!(!serde_json::to_string(&comparison)?.contains("fixture"));
        assert!(
            work.compare(&Fixture(true), &Fixture(true), true, || anyhow::bail!(
                "budget"
            ))
            .await
            .is_err()
        );
        Ok(())
    }
}
