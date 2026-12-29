//! Synchronous worker output and asynchronous host input share one bounded format.
use super::{ChannelError, protocol::*};
use crate::Pcm;
use std::io::Write;
use tokio::io::{AsyncRead, AsyncReadExt};

fn validate(rate: u32, count: usize) -> Result<(), Failure> {
    if !(8_000..=96_000).contains(&rate) || count == 0 {
        return Err(Failure::InvalidPcm);
    }
    if count > MAX_PCM_BYTES / 4 || count > 180 * rate as usize {
        return Err(Failure::AudioLimit);
    }
    Ok(())
}

pub(super) fn encode(pcm: Pcm) -> Outcome {
    if let Err(reason) = validate(pcm.sample_rate, pcm.samples.len()) {
        return Outcome::Failed { reason };
    }
    if pcm.channels != 1 || pcm.samples.iter().any(|x| !x.is_finite()) {
        return Outcome::Failed {
            reason: Failure::InvalidPcm,
        };
    }
    Outcome::Audio {
        sample_rate: pcm.sample_rate,
        count: pcm.samples.len() as u32,
        samples: pcm.samples,
    }
}

const BLOCK: usize = 4096;

pub(super) fn write_reply(mut output: impl Write, reply: &Reply) -> anyhow::Result<()> {
    let frame = serde_json::to_vec(reply)?;
    anyhow::ensure!(frame.len() < MAX_REPLY);
    output.write_all(&frame)?;
    output.write_all(b"\n")?;
    if let Outcome::Audio { samples, .. } = &reply.outcome {
        let mut block = [0; BLOCK * 4];
        for chunk in samples.chunks(BLOCK) {
            for (dst, sample) in block.as_chunks_mut::<4>().0.iter_mut().zip(chunk) {
                dst.copy_from_slice(&sample.to_le_bytes());
            }
            output.write_all(&block[..chunk.len() * 4])?;
        }
    }
    output.flush()?;
    Ok(())
}

pub(super) async fn read(
    input: &mut (impl AsyncRead + Unpin),
    rate: u32,
    count: u32,
) -> Result<Vec<f32>, ChannelError> {
    let count = count as usize;
    validate(rate, count).map_err(|_| ChannelError::Response)?;
    let mut samples = Vec::with_capacity(count);
    let mut block = vec![0; BLOCK * 4];
    while samples.len() < count {
        let len = (count - samples.len()).min(BLOCK) * 4;
        input.read_exact(&mut block[..len]).await?;
        for bytes in block[..len].as_chunks::<4>().0 {
            let sample = f32::from_le_bytes(*bytes);
            if !sample.is_finite() {
                return Err(ChannelError::Response);
            }
            samples.push(sample);
        }
    }
    Ok(samples)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::isolated::Channel;

    fn synthesis() -> Command {
        Command::Synthesize {
            unit: Synthesis::new("text", "voice", None, false, Default::default()),
        }
    }

    fn frame(rate: u32, count: u32, samples: Vec<f32>) -> Vec<u8> {
        let mut data = Vec::new();
        write_reply(
            &mut data,
            &Reply {
                version: VERSION,
                id: 1,
                outcome: Outcome::Audio {
                    sample_rate: rate,
                    count,
                    samples,
                },
            },
        )
        .unwrap();
        data
    }

    #[tokio::test]
    async fn fragmented_binary_preserves_rate_bits_and_next_frame() -> anyhow::Result<()> {
        for rate in [16_000, 22_050, 24_000, 48_000] {
            let original = [0.0, -0.25, f32::from_bits(0x3f0a0d00)].repeat(BLOCK + 1);
            let mut data = Vec::new();
            let outcome = encode(Pcm {
                samples: original.clone(),
                channels: 1,
                sample_rate: rate,
            });
            write_reply(
                &mut data,
                &Reply {
                    version: VERSION,
                    id: 1,
                    outcome,
                },
            )?;
            write_reply(
                &mut data,
                &Reply {
                    version: VERSION,
                    id: 2,
                    outcome: Outcome::Closed,
                },
            )?;
            let (mut send, recv) = tokio::io::duplex(97);
            let writer =
                tokio::spawn(
                    async move { tokio::io::AsyncWriteExt::write_all(&mut send, &data).await },
                );
            let mut channel = Channel::new(Vec::new(), tokio::io::BufReader::new(recv));
            let (
                1,
                Outcome::Audio {
                    sample_rate,
                    samples,
                    ..
                },
            ) = channel.exchange(synthesis()).await?
            else {
                panic!("expected audio")
            };
            assert_eq!(sample_rate, rate);
            assert_eq!(samples, original);
            assert!(matches!(
                channel.exchange(Command::Shutdown).await?,
                (2, Outcome::Closed)
            ));
            writer.await??;
        }
        Ok(())
    }

    #[tokio::test]
    async fn rejects_invalid_headers_truncation_and_corrupt_samples() {
        for data in [
            frame(0, 1, vec![0.0]),
            frame(24000, 0, vec![]),
            frame(8000, 180 * 8000 + 1, vec![]),
            frame(96000, u32::MAX, vec![]),
            frame(24000, 1, vec![f32::NAN]),
        ] {
            let mut channel = Channel::new(Vec::new(), data.as_slice());
            assert!(matches!(
                channel.exchange(synthesis()).await,
                Err(ChannelError::Response)
            ));
        }
        let data = frame(24000, 2, vec![0.5]);
        let mut channel = Channel::new(Vec::new(), data.as_slice());
        assert!(matches!(
            channel.exchange(synthesis()).await,
            Err(ChannelError::Pipe(_))
        ));
        let mut channel = Channel::new(Vec::new(), data.as_slice());
        assert!(matches!(
            channel.exchange(Command::Probe).await,
            Err(ChannelError::Response)
        ));
        for (channels, samples) in [(2, vec![0.5]), (1, vec![f32::INFINITY]), (1, vec![])] {
            assert!(matches!(
                encode(Pcm {
                    channels,
                    sample_rate: 24000,
                    samples
                }),
                Outcome::Failed {
                    reason: Failure::InvalidPcm
                }
            ));
        }
    }
}
