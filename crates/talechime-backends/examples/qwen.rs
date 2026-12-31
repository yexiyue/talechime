//! Offline synthesis probe, using the same PCM stream as the worker.
use std::{path::PathBuf, time::Instant};
use talechime_core::backend::{AudioChunk, Backend};

#[tokio::main(flavor = "current_thread")]
async fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let directory = PathBuf::from(
        args.next()
            .ok_or_else(|| anyhow::anyhow!("application data root required"))?,
    );
    let output = PathBuf::from(
        args.next()
            .ok_or_else(|| anyhow::anyhow!("output WAV required"))?,
    );
    let device = match args.next().as_deref().unwrap_or("cpu") {
        "cpu" => talechime_protocol::Device::Cpu,
        "cuda" => talechime_protocol::Device::Cuda,
        "metal" => talechime_protocol::Device::Metal,
        "vulkan" => talechime_protocol::Device::Vulkan,
        other => anyhow::bail!("unsupported probe device {other}"),
    };
    let text = args.next().unwrap_or_else(|| "你好，欢迎收听。".into());
    let voice = args.next().unwrap_or_else(|| "uncle_fu".into());
    let style = std::env::var("NOVEL_TTS_PROBE_STYLE").ok();
    let started = Instant::now();
    let backend = talechime_backends::qwen::QwenBackend::load_on(
        directory,
        talechime_backends::qwen::models::Model::Custom06,
        device,
    )
    .await?;
    let load_ms = started.elapsed().as_millis();
    if std::env::var("NOVEL_TTS_PROBE_CANCEL").is_ok() {
        let params = talechime_core::params::GenerationParams::new();
        let mut cancelled = backend
            .stream(talechime_core::backend::SegmentRequest {
                text: &text,
                voice: &voice,
                style: None,

                seed: 42,
                params: &params,
            })
            .await?;
        anyhow::ensure!(
            matches!(
                cancelled.recv().await.transpose()?,
                Some(AudioChunk::Pcm(_))
            ),
            "cancel probe requires PCM"
        );
        let cancelled_at = Instant::now();
        drop(cancelled);
        // The next request shares the inference thread and must complete normally.
        eprintln!("cancel_receiver_ms={}", cancelled_at.elapsed().as_millis());
    }
    let started = Instant::now();
    let params = talechime_core::params::GenerationParams::new();
    let mut stream = backend
        .stream(talechime_core::backend::SegmentRequest {
            text: &text,
            voice: &voice,
            style: style.as_deref(),

            seed: 42,
            params: &params,
        })
        .await?;
    let mut samples = Vec::new();
    let mut first_ms = None;
    let mut eos = false;
    while let Some(chunk) = stream.recv().await {
        match chunk? {
            AudioChunk::Pcm(pcm) => {
                first_ms.get_or_insert_with(|| started.elapsed().as_millis());
                samples.extend(pcm.samples);
            }
            AudioChunk::End => {
                eos = true;
                break;
            }
        }
    }
    anyhow::ensure!(eos, "incomplete stream");
    let total_ms = started.elapsed().as_millis();
    let mut wav = hound::WavWriter::create(
        output,
        hound::WavSpec {
            channels: 1,
            sample_rate: 24000,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        },
    )?;
    for sample in &samples {
        wav.write_sample(*sample)?;
    }
    wav.finalize()?;
    println!(
        "{}",
        serde_json::json!({"device":format!("{device:?}"),"load_ms":load_ms,
        "first_ms":first_ms,"total_ms":total_ms,"audio_seconds":samples.len() as f64 / 24000.0,"eos":eos})
    );
    Ok(())
}
