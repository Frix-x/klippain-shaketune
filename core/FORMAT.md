# Format of the recordings of version 8

A `.stdata` file is a list of chunks, written during the test and read by the live analysis at the same time. A file
cut at any place can be read up to its last complete chunk. The reader is `crates/core/src/recording/stream.rs`, the
writer of the program is `crates/runner/src/recorder.rs`, and `write_chunk` and `create_stream_file` of
`tools/references.py` are a writer in Python.

The files of versions 5 to 7 are still read. They are one Zstandard stream, so they start with the bytes `28 B5 2F FD`,
when a file of version 8 starts with `{`.

## Chunks

A chunk is a JSON object on one line of at most 1 MiB, ended by `\n`, then `size` bytes of data.

| Field | Meaning |
|---|---|
| `chunk` | Kind of the chunk |
| `size` | Number of bytes of data after the line. Missing: no data |
| `required` | `true`: a reader that does not know this kind refuses the recording. Missing: it skips the chunk and its data |

| Kind | Fields | Data |
|---|---|---|
| `start` | `format`: 2. `context`: what is known before the test, among `shaketune_version`, `host`, `shapers_probe`, `printer`, `sensor` and `test` | None |
| `measurement` | `name`, `subject`, and `nominal_rate`: the samples per second announced by the accelerometer | None |
| `samples` | `count`: number of samples | The next samples of the measurement |
| `segments` | The moves of the measurement, as commanded and as the planner of the host made them: `movement` (`name` and `version` of what computed them), `direction` (unit vector), `time` of the first one in the clock of the printer, as the times of the samples, and `count` | Below |
| `details` | What is known at the end of the measurement: `printer`, `sensor`, `test`, `steady_periods`, `shaketune_version` | None |
| `end` | | None |

- The first line is `start`. Then each measurement is a `measurement`, its `samples`, at most one `segments` and at
  most one `details`. The last chunk is `end`.
- Without `end`, the recording is truncated. A measurement is complete when a `details`, another `measurement` or `end`
  follows its samples.
- `subject` is `{"type": "axis", "value": "x"}` (`x`, `y` or `z`), `{"type": "belt", "value": "a"}` (`a`, `b`, `x` or
  `z`), `{"type": "speed", "value": {"angle": 45, "speed": 120}}` or `{"type": "unknown"}`.
- Unknown fields are ignored. The fields of `context` and `details` are all optional.

## Samples

A sample is four 64-bit floating point numbers in little-endian order: the time in seconds, then the accelerations on
X, Y and Z in mm/s². The data of a `samples` chunk is, before compression:

1. the times, byte by byte: the first byte of every time, then the second byte of every time, up to the eighth;
2. all the accelerations on X, then all the ones on Y, then all the ones on Z.

The data of all the `samples` chunks of a measurement is one zlib stream. It is flushed at the end of each chunk, so a
chunk can be read as soon as it is written, but only after the previous ones of its measurement.

```python
compressor = zlib.compressobj()  # one for each measurement
# batch: array('d') with the time, x, y and z of each sample. On a big-endian machine, call batch.byteswap() first
times = batch[0::4].tobytes()
columns = [times[byte::8] for byte in range(8)] + [batch[column::4].tobytes() for column in (1, 2, 3)]
data = compressor.compress(b''.join(columns)) + compressor.flush(zlib.Z_SYNC_FLUSH)
file.write(json.dumps({'chunk': 'samples', 'count': len(batch) // 4, 'size': len(data)}).encode() + b'\n' + data)
```

## Segments

A segment is a constant acceleration for some time: three 64-bit floating point numbers in little-endian order, its
start speed in mm/s, its acceleration in mm/s² and its duration in seconds. Speeds and accelerations are along
`direction`, and a segment without speed and acceleration is a rest. The segments follow each other from `time`, so
each sample is matched with the commanded move by its own time. The data of the chunk is one complete zlib stream of
all the start speeds, then all the accelerations, then all the durations.

The program only writes this chunk once the planner of the host made these moves: it compares them during the test,
and stops when they differ. A reader that does not know the chunk skips it.

## Changes of the format

- New information that older programs can ignore is a new field, or a new kind of chunk. Nothing else changes.
- New information that they must not ignore is a new kind of chunk with `"required": true`.
- `format` only increases when the chunks themselves change. A reader refuses a higher `format`.

Both refusals are the error `newer_format`. `shaketune version` gives the highest format that a program reads.

## Limits

A reader refuses, with the error `too_large`, more than 4,000,000 samples in a measurement, 2,000 measurements, or 2 GiB
of samples. They are in `crates/core/src/recording/mod.rs`, with the reason of each one.

## Why this compression

It was chosen for a writer that only has the standard library of Python, on a slow board, during the test. Sizes
of the recordings of a Voron (X axis of 429,457 samples, vibrations profile of 1,867,356 samples), and processor time of
the writer on a PC for each batch of 800 samples:

| Samples | X axis | Vibrations profile | Writer |
|---|---|---|---|
| Version 7: JSON text and Zstandard, not in the standard library | 4.24 MB | 14.77 MB | |
| Not compressed | 13.74 MB | 59.76 MB | 0.03 ms |
| zlib for each chunk alone, numbers as they are | 5.19 MB | 18.28 MB | 1.7 ms |
| zlib for each chunk alone, times byte by byte | 4.36 MB | 15.06 MB | 1.0 ms |
| **One zlib stream for each measurement, times byte by byte, level 6** | **3.13 MB** | **11.69 MB** | **1.2 ms** |
| The same at level 1 | 3.70 MB | 14.06 MB | 0.5 ms |
| Times as differences in microseconds, zlib for each chunk alone | 3.02 MB | 8.97 MB | 1.4 ms |
| Accelerations in single precision, which changes the values | 4.41 MB | 16.31 MB | 1.4 ms |

The times in microseconds are the smallest, but they create a Python number for each sample, and need a second
encoding for the times that are not rounded. They can be added later as a required chunk.
