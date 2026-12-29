//! One request in flight. Drop the channel after cancellation or a framing error.
use super::protocol::*;
use serde::Serialize;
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

    pub async fn exchange<T: Serialize>(
        &mut self,
        command: Command<T>,
    ) -> Result<(u32, Outcome), ChannelError> {
        let id = self.sequence.checked_add(1).ok_or(ChannelError::Request)?;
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
            .take((MAX_FRAME + 1) as u64)
            .read_until(b'\n', &mut bytes)
            .await?;
        if bytes.is_empty() {
            return Err(std::io::Error::from(std::io::ErrorKind::UnexpectedEof).into());
        }
        if bytes.len() > MAX_FRAME || !bytes.ends_with(b"\n") {
            return Err(ChannelError::Response);
        }
        let reply: Reply = serde_json::from_slice(&bytes).map_err(|_| ChannelError::Response)?;
        if reply.version != VERSION || reply.id != id {
            return Err(ChannelError::Identity);
        }
        Ok((id, reply.outcome))
    }
}
