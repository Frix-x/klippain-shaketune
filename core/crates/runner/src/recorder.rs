//! Writes a recording in the format of version 8, described in `core/FORMAT.md`, while the samples arrive: nothing
//! is kept in memory, and a file cut at any place can be read up to its last chunk.

use std::io::Write;

use miniz_oxide::deflate::core::{CompressorOxide, create_comp_flags_from_zip_params};
use miniz_oxide::deflate::stream::deflate;
use miniz_oxide::{MZFlush, MZStatus};
use serde_json::{Value, json};
use shaketune_core::recording::{FORMAT, Sample, Subject};

use crate::machine::Point;
use crate::moves::Segment;

const COMPRESSION_LEVEL: i32 = 6;
const ZLIB_WINDOW_BITS: i32 = 15;

pub struct Recorder<W: Write> {
    output: W,
    /// One compressed stream for all the samples of a measurement
    compressor: Box<CompressorOxide>,
}

fn new_compressor() -> Box<CompressorOxide> {
    Box::new(CompressorOxide::new(create_comp_flags_from_zip_params(COMPRESSION_LEVEL, ZLIB_WINDOW_BITS, 0)))
}

/// Compress data up to a point where a reader can use all of it
fn compress(compressor: &mut CompressorOxide, mut data: &[u8], flush: MZFlush) -> std::io::Result<Vec<u8>> {
    let mut compressed = Vec::with_capacity(data.len() / 2 + 64);
    let mut buffer = [0; 1 << 14];
    loop {
        let result = deflate(compressor, data, &mut buffer, flush);
        if !matches!(result.status, Ok(MZStatus::Ok | MZStatus::StreamEnd)) {
            return Err(std::io::Error::other("compression failed"));
        }
        data = &data[result.bytes_consumed..];
        compressed.extend_from_slice(&buffer[..result.bytes_written]);
        if data.is_empty() && result.bytes_written < buffer.len() {
            return Ok(compressed);
        }
    }
}

impl<W: Write> Recorder<W> {
    /// Start a recording with what is known before the test
    pub fn start(mut output: W, context: &Value) -> std::io::Result<Self> {
        writeln!(output, "{}", json!({ "chunk": "start", "format": FORMAT, "context": context }))?;
        Ok(Self { output, compressor: new_compressor() })
    }

    fn chunk(&mut self, mut header: Value, data: &[u8]) -> std::io::Result<()> {
        if !data.is_empty() {
            header["size"] = json!(data.len());
        }
        let mut bytes = header.to_string().into_bytes();
        bytes.push(b'\n');
        bytes.extend_from_slice(data);
        self.output.write_all(&bytes)
    }

    pub fn measurement(&mut self, name: &str, subject: Subject, nominal_rate: f64) -> std::io::Result<()> {
        self.compressor = new_compressor();
        self.chunk(
            json!({ "chunk": "measurement", "name": name, "subject": subject, "nominal_rate": nominal_rate }),
            &[],
        )
    }

    /// Write the next samples of the measurement: the times byte by byte, then each axis
    pub fn samples(&mut self, samples: &[Sample]) -> std::io::Result<()> {
        if samples.is_empty() {
            return Ok(());
        }
        let mut columns = Vec::with_capacity(size_of_val(samples));
        for byte in 0..size_of::<f64>() {
            columns.extend(samples.iter().map(|sample| sample[0].to_le_bytes()[byte]));
        }
        for axis in 1..4 {
            columns.extend(samples.iter().flat_map(|sample| sample[axis].to_le_bytes()));
        }
        let data = compress(&mut self.compressor, &columns, MZFlush::Sync)?;
        self.chunk(json!({ "chunk": "samples", "count": samples.len() }), &data)
    }

    /// Write the commanded moves of the measurement, with the time of the first one in the clock of the printer
    pub fn segments(
        &mut self,
        movement: (&str, u32),
        direction: Point,
        time: f64,
        segments: &[Segment],
    ) -> std::io::Result<()> {
        let columns: [fn(&Segment) -> f64; 3] =
            [|segment| segment.start_speed, |segment| segment.accel, |segment| segment.seconds];
        let numbers =
            columns.iter().flat_map(|column| segments.iter().flat_map(move |segment| column(segment).to_le_bytes()));
        let data = compress(&mut new_compressor(), &numbers.collect::<Vec<u8>>(), MZFlush::Finish)?;
        let header = json!({
            "chunk": "segments",
            "movement": { "name": movement.0, "version": movement.1 },
            "direction": direction,
            "time": time,
            "count": segments.len(),
        });
        self.chunk(header, &data)
    }

    /// Write what is known at the end of the measurement
    pub fn details(&mut self, mut details: Value) -> std::io::Result<()> {
        details["chunk"] = json!("details");
        self.chunk(details, &[])
    }

    /// End the recording and give the output back
    pub fn end(mut self) -> std::io::Result<W> {
        self.chunk(json!({ "chunk": "end" }), &[])?;
        self.output.flush()?;
        Ok(self.output)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::panic)]
mod tests {
    use super::*;
    use shaketune_core::recording::{Axis, Chunk, ChunkReader};

    #[test]
    fn the_core_reads_what_is_written() {
        let samples: Vec<Sample> =
            (0..5000).map(|index| [1000.0 + f64::from(index) / 3200.0, f64::from(index % 7), -1.5, 9806.65]).collect();
        let mut recorder =
            Recorder::start(Vec::new(), &json!({ "host": "klipper", "test": { "kind": "input_shaper" } })).unwrap();
        recorder.measurement("axis_X", Subject::Axis(Axis::X), 3200.0).unwrap();
        recorder.samples(&samples[..320]).unwrap();
        recorder.samples(&[]).unwrap();
        recorder.samples(&samples[320..]).unwrap();
        let moves = [Segment { start_speed: 0.0, accel: 315.0, seconds: 0.05 }, Segment::rest(0.5)];
        recorder.segments(("sweep", 1), [1.0, 0.0, 0.0], 1000.25, &moves).unwrap();
        recorder.details(json!({ "sensor": { "name": "adxl345" } })).unwrap();
        recorder.measurement("axis_Y", Subject::Axis(Axis::Y), 3200.0).unwrap();
        recorder.samples(&samples[..10]).unwrap();
        let file = recorder.end().unwrap();

        let chunks: Vec<Chunk> = ChunkReader::new(&file[..]).map(Result::unwrap).collect();
        assert_eq!(chunks.len(), 8);
        let Chunk::Start(context) = &chunks[0] else { panic!("no start") };
        assert_eq!((context.host.as_deref(), &context.test["kind"]), (Some("klipper"), &json!("input_shaper")));
        assert_eq!(
            chunks[1],
            Chunk::Measurement { name: "axis_X".to_string(), subject: Subject::Axis(Axis::X), nominal_rate: 3200.0 }
        );
        assert_eq!(chunks[2], Chunk::Samples(samples[..320].to_vec()));
        assert_eq!(chunks[3], Chunk::Samples(samples[320..].to_vec()));
        let Chunk::Details(details) = &chunks[4] else { panic!("no details") };
        assert_eq!(details.sensor.as_ref().unwrap()["name"], "adxl345");
        assert_eq!(chunks[6], Chunk::Samples(samples[..10].to_vec()));
        assert_eq!(chunks[7], Chunk::End);

        // A reader that knows the chunk of the moves finds it after the samples of its measurement
        let position = file.windows(19).position(|window| window == b"{\"chunk\":\"segments\"").unwrap();
        let data_start = position + file[position..].iter().position(|byte| *byte == b'\n').unwrap() + 1;
        let header: Value = serde_json::from_slice(&file[position..data_start]).unwrap();
        assert_eq!(
            (&header["count"], &header["time"], &header["movement"]["name"]),
            (&json!(2), &json!(1000.25), &json!("sweep"))
        );
        let data = &file[data_start..data_start + header["size"].as_u64().unwrap() as usize];
        let numbers = miniz_oxide::inflate::decompress_to_vec_zlib(data).unwrap();
        let numbers: Vec<f64> = numbers.chunks(8).map(|bytes| f64::from_le_bytes(bytes.try_into().unwrap())).collect();
        assert_eq!(numbers, [0.0, 0.0, 315.0, 0.0, 0.05, 0.5]);
    }
}
