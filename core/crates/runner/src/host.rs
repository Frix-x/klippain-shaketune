//! The client of the API socket of Klipper and Kalico: the only file that talks to a host. A message is a JSON
//! object ended by the byte 0x03. A request has an `id`, and the host answers with the same one; what the host
//! sends by itself (samples, moves, states, console) carries the `key` given in the `response_template`.

use std::io::{Read, Write};
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::thread;

use serde::Deserialize;
use serde_json::value::RawValue;
use serde_json::{Value, json};

use crate::error::{Code, Failure};

const END_OF_MESSAGE: u8 = 0x03;
/// The largest message is the config of the printer, with the text of every macro: under a megabyte
const MAX_MESSAGE_SIZE: usize = 32 << 20;

/// A message of the host
#[derive(Clone, Debug, Default, Deserialize)]
pub struct Message {
    pub id: Option<u64>,
    pub result: Option<Value>,
    pub error: Option<HostError>,
    pub key: Option<String>,
    /// Index of the accelerometer, in the template of its samples
    pub chip: Option<usize>,
    /// Read by who knows the key, as the samples are most of what a host sends
    pub params: Option<Box<RawValue>>,
}

#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
pub struct HostError {
    #[serde(default)]
    pub message: String,
}

/// What the connection gives, in the order of the host. Nothing comes after `Closed`
#[derive(Clone, Debug)]
pub enum Received {
    Message(Message),
    Closed,
}

/// The host sent what is not a message: nothing more can be trusted
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Malformed;

/// Finds the messages in the bytes of the socket, which can cut them anywhere
#[derive(Default)]
pub struct Splitter {
    partial: Vec<u8>,
}

impl Splitter {
    /// Give the next bytes
    pub fn push(&mut self, bytes: &[u8], mut on_message: impl FnMut(Message)) -> Result<(), Malformed> {
        for part in bytes.split_inclusive(|byte| *byte == END_OF_MESSAGE) {
            if let Some((_, content)) = part.split_last().filter(|(last, _)| **last == END_OF_MESSAGE) {
                let message = if self.partial.is_empty() {
                    serde_json::from_slice(content)
                } else {
                    self.partial.extend_from_slice(content);
                    serde_json::from_slice(&std::mem::take(&mut self.partial))
                };
                on_message(message.map_err(|_| Malformed)?);
            } else if self.partial.len() + part.len() > MAX_MESSAGE_SIZE {
                return Err(Malformed);
            } else {
                self.partial.extend_from_slice(part);
            }
        }
        Ok(())
    }
}

pub struct Host {
    stream: UnixStream,
    next_id: u64,
}

impl Host {
    /// Open the socket. Another thread reads it and gives each message to `on_received`
    pub fn connect(socket: &Path, mut on_received: impl FnMut(Received) + Send + 'static) -> Result<Self, Failure> {
        let unreachable = |error: std::io::Error| {
            Failure::with(Code::HostUnreachable, json!({ "socket": socket, "error": error.kind().to_string() }))
        };
        let stream = UnixStream::connect(socket).map_err(unreachable)?;
        let mut reader = stream.try_clone().map_err(unreachable)?;
        thread::spawn(move || {
            let mut splitter = Splitter::default();
            let mut bytes = vec![0; 1 << 16];
            loop {
                match reader.read(&mut bytes) {
                    Ok(count) if count > 0 => {
                        if splitter.push(&bytes[..count], |message| on_received(Received::Message(message))).is_err() {
                            break;
                        }
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
                    _ => break,
                }
            }
            on_received(Received::Closed);
        });
        Ok(Self { stream, next_id: 1 })
    }

    /// Send a request. Its answer comes later, with the returned `id`
    pub fn send(&mut self, method: &str, params: Value) -> Result<u64, Failure> {
        let mut ids = self.send_all(method, [params])?;
        ids.pop().ok_or_else(|| Failure::new(Code::Disconnected))
    }

    /// Send requests of one method in one write. The host reads a write of a few kilobytes at once and starts its
    /// requests in their order: nothing of another client comes between them
    pub fn send_all(&mut self, method: &str, params: impl IntoIterator<Item = Value>) -> Result<Vec<u64>, Failure> {
        let (mut requests, mut ids) = (Vec::new(), Vec::new());
        for params in params {
            let id = self.next_id;
            self.next_id += 1;
            requests.extend(json!({ "id": id, "method": method, "params": params }).to_string().into_bytes());
            requests.push(END_OF_MESSAGE);
            ids.push(id);
        }
        self.stream.write_all(&requests).map_err(|_| Failure::new(Code::Disconnected))?;
        Ok(ids)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::panic)]
mod tests {
    use super::*;

    fn split(bytes: &[u8], sizes: impl Iterator<Item = usize>) -> Result<Vec<Message>, Malformed> {
        let (mut splitter, mut messages, mut rest) = (Splitter::default(), Vec::new(), bytes);
        for size in sizes {
            let (now, later) = rest.split_at(size.min(rest.len()));
            splitter.push(now, |message| messages.push(message))?;
            rest = later;
        }
        Ok(messages)
    }

    #[test]
    fn messages_cut_anywhere_are_found() {
        let bytes = b"{\"id\":1,\"result\":{}}\x03{\"key\":\"samples\",\"params\":{\"data\":[[1.5,2,3,4]]}}\x03{\"id\":2,\"error\":{\"error\":\"WebRequestError\",\"message\":\"Unknown command\"}}\x03{\"id\":3";
        let whole = split(bytes, [bytes.len()].into_iter()).unwrap();
        let described = |messages: &[Message]| format!("{messages:?}");
        assert_eq!(whole.len(), 3);
        assert_eq!((whole[0].id, &whole[0].result), (Some(1), &Some(json!({}))));
        assert_eq!(
            (whole[1].key.as_deref(), whole[1].params.as_ref().unwrap().get()),
            (Some("samples"), r#"{"data":[[1.5,2,3,4]]}"#)
        );
        assert_eq!(whole[2].error.as_ref().unwrap().message, "Unknown command");
        for size in 1..bytes.len() {
            let cut = split(bytes, std::iter::repeat_n(size, bytes.len())).unwrap();
            assert_eq!(described(&cut), described(&whole), "pieces of {size} bytes");
        }
    }

    #[test]
    fn what_is_not_a_message_ends_the_connection() {
        assert!(split(b"not json\x03", [9].into_iter()).is_err());
        assert!(split(b"[1, 2]\x03", [7].into_iter()).is_err());
        let mut splitter = Splitter::default();
        let endless = vec![b' '; 1 << 20];
        assert!((0..40).any(|_| splitter.push(&endless, |_| ()).is_err()));
    }
}
