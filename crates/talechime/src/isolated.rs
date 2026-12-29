//! A single-model inference process for hosts that need PCM rather than playback.
//! Run on a dedicated LocalSet. The caller owns device selection and generation policy.
mod channel;
mod protocol;
mod render;
mod staging;
pub use channel::{Channel, ChannelError};
pub use protocol::{Command, Failure, MAX_PCM_BYTES, ModelKey, Outcome, Synthesis, VERSION};
use protocol::{MAX_FRAME, Reply, Request};
pub use staging::{create as create_scratch, stage_candidate, take_pcm};

use crate::{Device, DownloadConfig, Engine, ModelOptions, Registry};
use anyhow::ensure;
use std::{
    io::{self, BufRead, Read, Write},
    path::{Path, PathBuf},
};

/// Only advertise models whose adapter actually opens this device.
pub fn available_models(registry: &Registry, device: Device) -> anyhow::Result<Vec<ModelKey>> {
    let mut models = Vec::new();
    for caps in registry.catalog()? {
        let Some(model) = caps.model else { continue };
        if caps.compiled_devices.contains(&device)
            && registry
                .available_devices_for(&caps.backend, Some(&model))
                .contains(&device)
        {
            models.push(ModelKey::resolve(registry, &caps.backend, &model)?);
        }
    }
    Ok(models)
}

fn session_registry(scratch: &Path, hub_cache: PathBuf) -> anyhow::Result<Registry> {
    Registry::with_storage_paths(
        scratch.join("data"),
        scratch.join("cache"),
        &DownloadConfig {
            cache_dir: hub_cache,
            endpoint: None,
            token: None,
        },
        Default::default(),
    )
}

fn probe(scratch: &Path, device: Device) -> Outcome {
    match session_registry(scratch, scratch.join("hub"))
        .and_then(|registry| available_models(&registry, device))
    {
        Ok(models) if !models.is_empty() => Outcome::Available { models },
        Ok(_) => Outcome::Failed {
            reason: Failure::DeviceUnavailable,
        },
        Err(_) => Outcome::Failed {
            reason: Failure::RegistryFailed,
        },
    }
}

async fn load(
    scratch: &Path,
    device: Device,
    key: ModelKey,
    hub_cache: PathBuf,
) -> anyhow::Result<(Engine, Registry)> {
    ensure!(hub_cache.is_absolute());
    let registry = session_registry(scratch, hub_cache)?;
    ensure!(
        ModelKey::resolve(&registry, &key.backend, &key.model)? == key,
        "model revision mismatch"
    );
    let ModelKey { backend, model, .. } = key;
    ensure!(
        registry
            .available_devices_for(&backend, Some(&model))
            .contains(&device)
    );
    let mut options = ModelOptions::new(backend, registry.root());
    options.model = Some(model);
    options.voices = Some(scratch.join("voices"));
    options.device = device;
    Ok((Engine::load(&registry, options, |_| {}).await?, registry))
}

fn next(input: &mut impl BufRead, previous: u32) -> anyhow::Result<Option<Request>> {
    let mut frame = Vec::new();
    if input
        .take((MAX_FRAME + 1) as u64)
        .read_until(b'\n', &mut frame)?
        == 0
    {
        return Ok(None);
    }
    ensure!(
        frame.len() <= MAX_FRAME && frame.ends_with(b"\n"),
        "invalid frame"
    );
    let request: Request = serde_json::from_slice(&frame)?;
    ensure!(
        request.version == VERSION && request.id > previous,
        "invalid identity"
    );
    Ok(Some(request))
}

/// Serve one private stdin/stdout session. No credentials or downloads are needed.
pub async fn serve(scratch: &Path, device: Device) -> anyhow::Result<()> {
    ensure!(scratch.is_absolute() && scratch.is_dir() && device != Device::Auto);
    serve_io(scratch, device, io::stdin().lock(), io::stdout().lock()).await
}

async fn serve_io(
    scratch: &Path,
    device: Device,
    input: impl BufRead,
    output: impl Write,
) -> anyhow::Result<()> {
    let mut loaded = None;
    let result = exchange_frames(scratch, device, input, output, &mut loaded).await;
    // EOF, invalid frames and broken pipes must also drain the engine.
    if let Some(mut engine) = loaded {
        return result.and(engine.close().await.map_err(Into::into));
    }
    result
}

async fn exchange_frames(
    scratch: &Path,
    device: Device,
    mut input: impl BufRead,
    mut output: impl Write,
    loaded: &mut Option<Engine>,
) -> anyhow::Result<()> {
    let mut previous = 0;
    while let Some(Request { id, command, .. }) = next(&mut input, previous)? {
        previous = id;
        let outcome = match command {
            Command::Probe if loaded.is_none() => probe(scratch, device),
            Command::Load {
                key,
                hub_cache,
                readback,
            } if loaded.is_none() => match load(scratch, device, key, hub_cache).await {
                Ok((mut engine, registry)) => {
                    let readback =
                        readback && render::enable_readback(&mut engine, &registry).await?;
                    let capabilities = Box::new(engine.capabilities()?);
                    *loaded = Some(engine);
                    Outcome::Loaded {
                        capabilities,
                        readback,
                    }
                }
                Err(_) => Outcome::Failed {
                    reason: Failure::ModelUnavailable,
                },
            },
            Command::Install { id, digest } if let Some(engine) = loaded.as_ref() => {
                match render::install(engine, scratch, &id, &digest).await {
                    Ok(voice) => Outcome::Installed {
                        voice,
                        capabilities: Box::new(engine.capabilities()?),
                    },
                    Err(_) => Outcome::Failed {
                        reason: Failure::InstallationFailed,
                    },
                }
            }
            Command::Synthesize { unit } if let Some(engine) = loaded.as_ref() => {
                match render::synthesize(engine, unit).await {
                    Ok(pcm) => match staging::write_audio(scratch, id, pcm) {
                        Ok(()) => Outcome::Audio,
                        Err(_) => Outcome::Failed {
                            reason: Failure::OutputFailed,
                        },
                    },
                    Err(_) => Outcome::Failed {
                        reason: Failure::SynthesisFailed,
                    },
                }
            }
            Command::Shutdown => {
                if let Some(mut engine) = loaded.take() {
                    engine.close().await?;
                }
                Outcome::Closed
            }
            _ => Outcome::Failed {
                reason: Failure::UnexpectedCommand,
            },
        };
        let closing = matches!(outcome, Outcome::Closed);
        let frame = serde_json::to_vec(&Reply {
            version: VERSION,
            id,
            outcome,
        })?;
        ensure!(frame.len() < protocol::MAX_REPLY);
        output.write_all(&frame)?;
        output.write_all(b"\n")?;
        output.flush()?;
        if closing {
            break;
        }
    }
    Ok(())
}

/// Compute capability to distributed GPU binary target. The builder reads the same file.
pub const CUDA_TARGETS: &str = include_str!("isolated/targets.json");

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn validates_session_frames() {
        let parse = |mut data: &[u8], previous| next(&mut data, previous);
        let valid = b"{\"version\":3,\"id\":1,\"command\":{\"action\":\"probe\"}}\n";
        assert!(parse(valid, 0).is_ok());
        assert!(parse(valid, 1).is_err());
        assert!(parse(&valid[..valid.len() - 1], 0).is_err());
        assert!(parse(&vec![b' '; MAX_FRAME + 1], 0).is_err());
        let mut wrong = *valid;
        wrong[11] = b'1';
        assert!(parse(&wrong, 0).is_err());
    }

    #[test]
    fn uncompiled_devices_are_never_reported() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let registry = session_registry(dir.path(), dir.path().join("hub"))?;
        assert!(available_models(&registry, Device::Auto)?.is_empty());
        Ok(())
    }
    #[cfg(feature = "kokoro")]
    #[tokio::test]
    async fn mismatched_revisions_fail_before_model_loading() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let hub = dir.path().join("hub");
        let registry = session_registry(dir.path(), hub.clone())?;
        let key = ModelKey::resolve(&registry, "kokoro", "1.1-zh-g2pw")?;
        let mut stale_model = key.clone();
        stale_model.revision.push('x');
        let mut stale_text = key;
        stale_text.text_revision.push('x');
        for stale in [stale_model, stale_text] {
            let error = load(dir.path(), Device::Cpu, stale, hub.clone())
                .await
                .err()
                .expect("expected rejection");
            assert_eq!(error.to_string(), "model revision mismatch");
        }
        Ok(())
    }

    #[tokio::test]
    async fn rejects_early_synthesis_and_stops_at_shutdown() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let mut frames = Vec::new();
        let commands = [
            Command::Synthesize {
                unit: Synthesis::new("test", "voice", None, false, Default::default()),
            },
            Command::Shutdown,
            Command::Probe,
        ];
        for (index, command) in commands.into_iter().enumerate() {
            serde_json::to_writer(
                &mut frames,
                &Request {
                    version: VERSION,
                    id: index as u32 + 1,
                    command,
                },
            )?;
            frames.push(b'\n');
        }
        let mut replies = Vec::new();
        serve_io(dir.path(), Device::Cpu, &frames[..], &mut replies).await?;
        let mut sent = Vec::new();
        let mut client = Channel::new(&mut sent, &replies[..]);
        assert!(matches!(
            client
                .exchange(Command::Synthesize {
                    unit: Synthesis::new("test", "voice", None, false, Default::default())
                })
                .await?,
            (
                1,
                Outcome::Failed {
                    reason: Failure::UnexpectedCommand
                }
            )
        ));
        assert!(matches!(
            client.exchange(Command::Shutdown).await?,
            (2, Outcome::Closed)
        ));
        assert!(matches!(
            client.exchange(Command::Probe).await,
            Err(ChannelError::Pipe(_))
        ));
        assert_eq!(sent, frames);
        let mut stale = Channel::new(
            Vec::new(),
            &replies[replies.iter().position(|b| *b == b'\n').unwrap() + 1..],
        );
        assert!(matches!(
            stale.exchange(Command::Probe).await,
            Err(ChannelError::Identity)
        ));
        Ok(())
    }
}
