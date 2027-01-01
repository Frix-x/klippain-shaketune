//! Format of version 8: a stream of chunks, sent to the live analysis while they are written to the file. A stream cut
//! at any place is still valid up to its last complete chunk. The format is described in `core/FORMAT.md`.

use std::io::{self, BufRead, Read};

use miniz_oxide::inflate::stream::{InflateState, inflate};
use miniz_oxide::{DataFormat, MZFlush};
use serde::Deserialize;
use serde_json::Value;

use super::{Context, Details, MAX_DECOMPRESSED_SIZE, MAX_SAMPLES, Measurement, Sample, Subject, invalid_file};
use crate::Error;

/// To increase when a program made for the current format could not read the recordings anymore
pub const FORMAT: u32 = 2;
const NUMBER_SIZE: usize = size_of::<f64>();
const SAMPLE_SIZE: usize = size_of::<Sample>();
/// The longest line is the first one, with the pulses of every shaper of the host: a few kB
const MAX_LINE_SIZE: usize = 1 << 20;
/// Deflate cannot make data more than 1032 times smaller, so a higher ratio is a wrong number of samples
const MAX_COMPRESSION: u64 = 1032;

/// What a line says about its chunk, besides the size of its data
#[derive(Deserialize)]
#[serde(tag = "chunk", rename_all = "snake_case")]
enum Header {
    Measurement {
        name: String,
        subject: Subject,
        nominal_rate: f64,
    },
    Samples {
        count: usize,
    },
    Details(Details),
    End,
    #[serde(other)]
    Unknown,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Chunk {
    Start(Box<Context>),
    Measurement {
        name: String,
        subject: Subject,
        /// Samples per second announced by the accelerometer. The real rate is a bit different
        nominal_rate: f64,
    },
    /// Next samples of the current measurement
    Samples(Vec<Sample>),
    /// Details of the current measurement, sent once it is finished
    Details(Details),
    End,
}

/// Gives the chunks one by one, so that a test can be followed while it is recorded
pub struct ChunkReader<R> {
    content: R,
    is_started: bool,
    /// The samples of a measurement are one compressed stream, so each chunk needs the previous ones
    inflater: Box<InflateState>,
    decompressed: u64,
}

impl<R: BufRead> ChunkReader<R> {
    pub fn new(content: R) -> Self {
        Self { content, is_started: false, inflater: InflateState::new_boxed(DataFormat::Zlib), decompressed: 0 }
    }

    /// Nothing is returned at the end of the stream, or when the last chunk is not complete
    fn read_chunk(&mut self) -> Result<Option<Chunk>, Error> {
        loop {
            let Some(line) = self.read_line()? else {
                return Ok(None);
            };
            let mut header: Value = serde_json::from_slice(&line).map_err(invalid_file)?;
            if !self.is_started {
                self.is_started = true;
                return read_start(header).map(Some);
            }
            let size = match header["size"].take() {
                Value::Null => 0,
                size => size.as_u64().ok_or_else(|| Error::InvalidFile("invalid size of a chunk".to_string()))?,
            };
            let is_required = header["required"] == true;
            let name = header["chunk"].as_str().unwrap_or_default().to_string();
            let chunk = match serde_json::from_value(header).map_err(invalid_file)? {
                Header::Samples { count } => match self.read_samples(count, size)? {
                    Some(samples) => return Ok(Some(Chunk::Samples(samples))),
                    None => return Ok(None),
                },
                Header::Measurement { name, subject, nominal_rate } => {
                    self.inflater.reset(DataFormat::Zlib);
                    Some(Chunk::Measurement { name, subject, nominal_rate })
                }
                Header::Details(details) => Some(Chunk::Details(details)),
                Header::End => Some(Chunk::End),
                Header::Unknown if is_required => return Err(Error::NewerFormat(format!("chunk {name}"))),
                Header::Unknown => None,
            };
            // Data that this version does not know
            let skipped = io::copy(&mut self.content.by_ref().take(size), &mut io::sink()).map_err(invalid_file)?;
            if skipped < size {
                return Ok(None);
            }
            if chunk.is_some() {
                return Ok(chunk);
            }
        }
    }

    /// Nothing is returned when the end of the line is missing
    fn read_line(&mut self) -> Result<Option<Vec<u8>>, Error> {
        let mut line = Vec::new();
        let mut limited = self.content.by_ref().take(MAX_LINE_SIZE as u64 + 1);
        limited.read_until(b'\n', &mut line).map_err(invalid_file)?;
        if line.len() > MAX_LINE_SIZE {
            return Err(Error::TooLarge { what: "bytes in a line", limit: MAX_LINE_SIZE as u64 });
        }
        Ok(line.ends_with(b"\n").then_some(line))
    }

    fn read_samples(&mut self, count: usize, size: u64) -> Result<Option<Vec<Sample>>, Error> {
        if count > MAX_SAMPLES {
            return Err(Error::TooLarge { what: "samples in a measurement", limit: MAX_SAMPLES as u64 });
        }
        let decompressed_size = count * SAMPLE_SIZE;
        self.decompressed += decompressed_size as u64;
        if self.decompressed > MAX_DECOMPRESSED_SIZE {
            return Err(Error::TooLarge { what: "bytes", limit: MAX_DECOMPRESSED_SIZE });
        }
        let largest_size = decompressed_size + decompressed_size / 1000 + 64; // when nothing can be compressed
        if size > largest_size as u64 || decompressed_size as u64 > size.saturating_mul(MAX_COMPRESSION) {
            return Err(Error::InvalidFile("impossible size of the samples".to_string()));
        }
        let mut data = Vec::new();
        self.content.by_ref().take(size).read_to_end(&mut data).map_err(invalid_file)?;
        if (data.len() as u64) < size {
            return Ok(None);
        }
        let bytes = self.decompress(&data, decompressed_size)?;

        // The times are stored byte by byte: the first byte of each one, then the second byte of each one...
        let time = |row: usize| f64::from_le_bytes(std::array::from_fn(|byte| bytes[byte * count + row]));
        let acceleration = |column: usize, row: usize| {
            let mut number = [0; NUMBER_SIZE];
            number.copy_from_slice(&bytes[(column * count + row) * NUMBER_SIZE..][..NUMBER_SIZE]);
            f64::from_le_bytes(number)
        };
        let sample = |row: usize| [time(row), acceleration(1, row), acceleration(2, row), acceleration(3, row)];
        Ok(Some((0..count).map(sample).collect()))
    }

    /// Continue the compressed stream of the measurement. It must give exactly the expected number of bytes
    fn decompress(&mut self, data: &[u8], size: usize) -> Result<Vec<u8>, Error> {
        let corrupt = || Error::InvalidFile("corrupt samples".to_string());
        let mut bytes = vec![0; size];
        let (mut read, mut written) = (0, 0);
        while read < data.len() {
            let result = inflate(&mut self.inflater, &data[read..], &mut bytes[written..], MZFlush::None);
            if result.status.is_err() || result.bytes_consumed + result.bytes_written == 0 {
                return Err(corrupt());
            }
            read += result.bytes_consumed;
            written += result.bytes_written;
        }
        if written == size { Ok(bytes) } else { Err(corrupt()) }
    }
}

/// The first line tells the format, before anything that a newer format could change
fn read_start(mut header: Value) -> Result<Chunk, Error> {
    match (header["chunk"].as_str(), header["format"].as_u64()) {
        (Some("start"), Some(format)) if format == u64::from(FORMAT) => {}
        (Some("start"), Some(format)) if format > u64::from(FORMAT) => {
            return Err(Error::NewerFormat(format!("format {format}")));
        }
        _ => return Err(Error::InvalidFile("this is not a recording".to_string())),
    }
    match header["context"].take() {
        Value::Null => Ok(Chunk::Start(Box::default())),
        context => Ok(Chunk::Start(serde_json::from_value(context).map_err(invalid_file)?)),
    }
}

impl<R: BufRead> Iterator for ChunkReader<R> {
    type Item = Result<Chunk, Error>;

    fn next(&mut self) -> Option<Self::Item> {
        self.read_chunk().transpose()
    }
}

/// Puts the chunks of each measurement together
pub(super) struct Reader<'a> {
    chunks: ChunkReader<Box<dyn BufRead + 'a>>,
    /// Measurement whose start has been read
    current: Option<(Measurement, Details)>,
    is_ended: bool,
}

impl<'a> Reader<'a> {
    pub(super) fn open(content: Box<dyn BufRead + 'a>) -> Result<(Self, Context), Error> {
        let mut chunks = ChunkReader::new(content);
        let Some(Chunk::Start(context)) = chunks.next().transpose()? else {
            return Err(Error::InvalidFile("this is not a recording".to_string()));
        };
        Ok((Self { chunks, current: None, is_ended: false }, *context))
    }

    pub(super) fn next_measurement(&mut self) -> Result<Option<(Measurement, Details)>, Error> {
        while !self.is_ended
            && let Some(chunk) = self.chunks.next().transpose()?
        {
            match (chunk, &mut self.current) {
                (Chunk::Measurement { name, subject, .. }, current) => {
                    let measurement =
                        Measurement { name, subject, samples: Vec::new(), steady_periods: None, is_complete: false };
                    if let Some(finished) = current.replace((measurement, Details::default())) {
                        return Ok(Some(complete(finished)));
                    }
                }
                (Chunk::Samples(samples), Some((measurement, _))) => {
                    if measurement.samples.len() + samples.len() > MAX_SAMPLES {
                        return Err(Error::TooLarge { what: "samples in a measurement", limit: MAX_SAMPLES as u64 });
                    }
                    if measurement.samples.is_empty() {
                        measurement.samples = samples;
                    } else {
                        measurement.samples.extend(samples);
                    }
                }
                (Chunk::Details(new_details), Some((measurement, details))) => {
                    *details = new_details;
                    measurement.steady_periods = details.steady_periods.take();
                    measurement.is_complete = true;
                }
                (Chunk::End, current) => {
                    self.is_ended = true;
                    return Ok(current.take().map(complete));
                }
                _ => return Err(Error::InvalidFile("unexpected chunk".to_string())),
            }
        }
        Ok(self.current.take())
    }

    pub(super) fn is_truncated(&self) -> bool {
        !self.is_ended
    }
}

/// A measurement followed by another chunk has all its samples
fn complete((mut measurement, details): (Measurement, Details)) -> (Measurement, Details) {
    measurement.is_complete = true;
    (measurement, details)
}
