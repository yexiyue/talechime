//! One request in flight. Drop the channel after cancellation or a framing error.
use super::protocol::*;
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncReadExt, AsyncWrite, AsyncWriteExt};

#[derive(thiserror::Error, Debug)]
pub enum ChannelError {
    #[error("invalid inference request")]
    Request,
    #[error("inference transport failed")]
    Pipe(#[from] std::io::Error),
    #[error("invalid inference response")]
    Response,
    #[error("unexpected inference session or sequence")]
    Identity,
}

/// Correlate requests and replies without exposing native engine types or request text.
pub struct Channel<W, R> {
    input: W,
    output: R,
    sequence: u32,
}

impl<W: AsyncWrite + Unpin, R: AsyncBufRead + Unpin> Channel<W, R> {
    pub fn new(input: W, output: R) -> Self {
        Self {
            input,
            output,
            sequence: 0,
        }
    }

    pub async fn exchange(&mut self, command: Command) -> Result<(u32, Outcome), ChannelError> {
        let id = self.sequence.checked_add(1).ok_or(ChannelError::Request)?;
        let synthesis = matches!(command, Command::Synthesize { .. });
        let mut request = serde_json::to_vec(&Request {
            version: VERSION,
            id,
            command,
        })
        .map_err(|_| ChannelError::Request)?;
        request.push(b'\n');
        if request.len() > MAX_FRAME {
            return Err(ChannelError::Request);
        }
        self.sequence = id;
        self.input.write_all(&request).await?;
        self.input.flush().await?;
        let mut bytes = Vec::new();
        (&mut self.output)
            .take((MAX_REPLY + 1) as u64)
            .read_until(b'\n', &mut bytes)
            .await?;
        if bytes.is_empty() {
            return Err(std::io::Error::from(std::io::ErrorKind::UnexpectedEof).into());
        }
        if bytes.len() > MAX_REPLY || !bytes.ends_with(b"\n") {
            return Err(ChannelError::Response);
        }
        let mut reply: Reply =
            serde_json::from_slice(&bytes).map_err(|_| ChannelError::Response)?;
        if reply.version != VERSION || reply.id != id {
            return Err(ChannelError::Identity);
        }
        if let Outcome::Audio {
            sample_rate,
            count,
            samples,
        } = &mut reply.outcome
        {
            if !synthesis {
                return Err(ChannelError::Response);
            }
            *samples = super::audio::read(&mut self.output, *sample_rate, *count).await?;
        }
        Ok((id, reply.outcome))
    }
}
