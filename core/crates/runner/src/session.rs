//! A connection to the host, as the steps of a test use it: requests that wait for their answer, while everything
//! that the host sends by itself goes to a listener. One thread runs a test; only the reading of the socket has
//! its own.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::time::{Duration, Instant};

use serde_json::{Value, json};

use crate::error::{Code, Failure};
use crate::host::{Host, Message, Received};

/// Longest wait before the stop request is looked at again
const TICK: Duration = Duration::from_millis(50);

/// A request to stop the test, from the standard input or from a signal
#[derive(Clone, Debug, Default)]
pub struct Stop(Arc<AtomicBool>);

impl Stop {
    pub fn request(&self) {
        self.0.store(true, Ordering::Relaxed);
    }

    pub fn is_requested(&self) -> bool {
        self.0.load(Ordering::Relaxed)
    }

    /// The flag that a signal handler sets
    pub fn flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.0)
    }
}

/// Receives what the host sends without being asked
pub trait Listener {
    fn notice(&mut self, message: Message);
}

/// For the steps where nothing is expected
pub struct Nobody;

impl Listener for Nobody {
    fn notice(&mut self, _: Message) {}
}

/// The answer of the host to a request: its result, or its error message
pub type Answer = (u64, Result<Value, String>);

pub struct Session {
    host: Host,
    received: Receiver<Received>,
}

impl Session {
    pub fn open(socket: &Path) -> Result<Self, Failure> {
        let (sender, received) = mpsc::channel();
        let host = Host::connect(socket, move |message| {
            // Nobody listens any more when the test is over
            let _ = sender.send(message);
        })?;
        Ok(Self { host, received })
    }

    pub fn send(&mut self, method: &str, params: Value) -> Result<u64, Failure> {
        self.host.send(method, params)
    }

    /// Send scripts that the host runs in a row, whatever another client sends. Their answers come later
    pub fn send_scripts(&mut self, scripts: &[String]) -> Result<Vec<u64>, Failure> {
        self.host.send_all("gcode/script", scripts.iter().map(|script| json!({ "script": script })))
    }

    /// Wait for the next answer, until the deadline or a stop request. Nothing is returned without an answer
    pub fn next(
        &mut self,
        deadline: Instant,
        stop: Option<&Stop>,
        listener: &mut dyn Listener,
    ) -> Result<Option<Answer>, Failure> {
        loop {
            let now = Instant::now();
            if now >= deadline || stop.is_some_and(Stop::is_requested) {
                return Ok(None);
            }
            match self.received.recv_timeout((deadline - now).min(TICK)) {
                Ok(Received::Message(Message { id: Some(id), result, error, .. })) => {
                    let answer = match error {
                        Some(error) => Err(error.message),
                        None => Ok(result.unwrap_or(Value::Null)),
                    };
                    return Ok(Some((id, answer)));
                }
                Ok(Received::Message(message)) => listener.notice(message),
                Ok(Received::Closed) | Err(RecvTimeoutError::Disconnected) => return Err(Code::Disconnected.into()),
                Err(RecvTimeoutError::Timeout) => {}
            }
        }
    }

    /// Send a request and wait for its answer. The answers to older requests are dropped
    pub fn call(
        &mut self,
        method: &str,
        params: Value,
        timeout: Duration,
        listener: &mut dyn Listener,
    ) -> Result<Value, Failure> {
        let id = self.send(method, params)?;
        let deadline = Instant::now() + timeout;
        loop {
            match self.next(deadline, None, listener)? {
                Some((answered, Ok(result))) if answered == id => return Ok(result),
                Some((answered, Err(message))) if answered == id => {
                    return Err(Failure::with(Code::HostError, json!({ "method": method, "message": message })));
                }
                Some(_) => {}
                None => {
                    return Err(Failure::with(
                        Code::LateAnswer,
                        json!({ "method": method, "seconds": timeout.as_secs_f64() }),
                    ));
                }
            }
        }
    }

    pub fn script(&mut self, script: &str, timeout: Duration, listener: &mut dyn Listener) -> Result<(), Failure> {
        self.call("gcode/script", json!({ "script": script }), timeout, listener).map(|_| ())
    }

    pub fn query(&mut self, objects: Value, listener: &mut dyn Listener) -> Result<Value, Failure> {
        let mut answer = self.call("objects/query", json!({ "objects": objects }), QUERY_TIMEOUT, listener)?;
        Ok(answer["status"].take())
    }
}

/// A query does not wait for the G-code of anybody: a host that is alive answers at once
pub const QUERY_TIMEOUT: Duration = Duration::from_secs(5);
