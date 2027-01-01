# Shake&Tune

Shake&Tune is a plugin for the [Klipper](https://github.com/Klipper3d/klipper) and [Kalico](https://github.com/KalicoCrew/kalico) 3D printer firmwares. It moves the toolhead in controlled ways, records an accelerometer, and generates graphs that help users diagnose their mechanics and tune input shaping. It is written in Python and runs mostly on small ARM boards.

"Host" below means the Klipper or Kalico Python process (also called klippy) that loads the plugin.

## Commands

| G-code command | Graph type | Purpose |
|---|---|---|
| `AXES_MAP_CALIBRATION` | `axes map` | Find the accelerometer orientation |
| `COMPARE_BELTS_RESPONSES` | `belts comparison` | Compare both belts of a CoreXY or CoreXZ printer |
| `AXES_SHAPER_CALIBRATION` | `input shaper` | Recommend input shaper filters |
| `CREATE_VIBRATIONS_PROFILE` | `vibrations profile` | Find speeds and angles that vibrate |
| `EXCITATE_AXIS_AT_FREQ` | `static frequency` | Hold one frequency to locate a resonance |

The same graphs can be generated offline from recorded files with `python -m shaketune.cli`.

## Layout

```
shaketune/
  __init__.py             load_config(), the entry point called by the host
  shaketune.py            config options, command registration, web interface macros
  shaketune_config.py     settings and result folders
  worker_client.py        host side of the worker process
  worker.py               worker process: saves the samples, then creates the graph
  dummy_macros.cfg        macros injected so that commands appear in Mainsail and Fluidd
  cli.py                  offline graph generation
  commands/               one file per command: parameters, movements, recording
  helpers/
    recorder.py           streams accelerometer samples from the host to the worker
    worker_protocol.py    messages sent by the host to the worker
    stdata.py             .stdata and CSV files
    lost_samples.py       repairs the measurements with missing samples, rejects the ones of a stuck accelerometer
    printer_state.py      describes the printer, changes its motion settings during a test and restores them
    resonance_test.py     vibration sequences and their execution
    compat.py             differences between host versions
    motors_config_parser.py  TMC driver settings
  graph_creators/
    *_graph_creator.py    one per graph type, links a computation to a plotter
    computations/         signal processing, no plotting
    plotters/             matplotlib only, no signal processing
    computation_results.py  dataclasses passed from computations to plotters
core/                     analysis in Rust for version 8, not used by the plugin yet
tests/                    unit tests, plus tests/host/ which runs inside a real host
docs/                     user documentation, one page per command
install.sh                installer run by users on their printer
```

## How a command runs

Two processes share the work, so that the host does as little as possible:

```
Host process                                    Worker process (one per graph)
  command: moves the toolhead                     python -m shaketune.worker
  Recorder: takes samples from the host   ------> writes them to a .stdata file
            accelerometer every 0.25 s    stdin   once recorded, computes and plots the graph
  WorkerClient: prints to the console     <------ messages and errors
                                          stdout
```

1. The host calls the command handler in `shaketune.py`, which calls the function in `commands/` with a `start_worker` callable.
2. The command reads its parameters, starts a worker, and moves the toolhead inside `with recorder.record(name):` blocks.
3. `worker.create_graph(**options)` ends the recording. The options are passed to `configure()` of the graph creator, so they must be JSON compatible.
4. The worker loads the file, runs the computation, plots the result, saves a PNG, and deletes old results. The command waits for it through the host's reactor.

The worker is a new Python process, not a fork, so it shares neither memory nor open files with the host. It imports NumPy and Matplotlib only after the recording, and runs at the lowest priority. When its input closes before the end of the recording, the host is gone: it deletes its temporary file and exits.

A `.stdata` file is a Zstandard-compressed text file with one JSON object per line: `{"name": ..., "samples": [[time, x, y, z], ...]}`. Measurement names carry information that computations parse, such as the axis, belt, angle or speed. Optional fields describe how the measurement was made: `"sensor"`, `"printer"`, `"test"` (the parameters needed to compute its movements again), and `"steady_periods"` (the start and end times of the constant speed phases of a vibrations measurement). Commands add them to the dictionary given by `recorder.record()`.

## Rules that matter

- **Never block the host.** Its reactor is a single-threaded event loop that schedules motor steps ahead of time. A stall of a few hundred milliseconds during a movement can shut the printer down with "Timer too close". Wait with `reactor.pause()`, never `time.sleep()` or a blocking read.
- **Keep the host process light.** Heavy computation, plotting, compression and disk writes belong in the worker. Do not import NumPy, Matplotlib or `zstandard` in modules loaded by the host. Do not accumulate Python objects in the host either: garbage collection has to go through them, which causes stalls.
- **Support both hosts.** Every change must work on current Klipper and Kalico, and on the versions listed in `.github/workflows/test.yml`.
- **Leave the printer as it was found.** Use `motion_settings()` to change velocity limits or input shaping, as it restores them even after an error.
- **Raise host errors for user mistakes.** Use `gcmd.error()` or `printer.command_error()`. Any other exception raised in a command shuts the printer down.
- **Keep `.stdata` files readable.** Files recorded with older versions must still load.

## Host compatibility

- Detect features (`hasattr`, signature checks), not version numbers. Version checks fail on forks.
- Put these differences in `helpers/compat.py`, or in `graph_creators/__init__.py` for the shaper calibration code.
- Read the host source before using one of its functions. Host internals change without notice, and the two hosts differ.
- `toolhead.get_position()` can return more than four values when extra axes are configured.

## Adding or changing things

**A new command:** add a function in `commands/`, export it in `commands/__init__.py`, describe and register it in `shaketune.py`, declare its parameters in `dummy_macros.cfg`, then add a documentation page and a host test.

**A new graph type:** add a result dataclass, a computation, a plotter, and a graph creator decorated with `@GraphCreator.register('<type>')`. Add its result folder in `shaketune_config.py` and a subcommand in `cli.py`.

**A new command parameter:** update the command, `dummy_macros.cfg`, and the documentation page together.

**A new config option:** read it in `shaketune.py` and document it in `README.md`. Unknown options stop the host from starting, so never remove an option that users may have in their config.

## Development

```bash
uv sync                          # install the dependencies
uv run ruff check                # lint
uv run pytest                    # unit tests, host tests are skipped
```

Host tests run every command inside the real host code, with its motion planner but no hardware. The MCU is replaced by an output file, and `tests/host/virtual_accelerometer.py` simulates a machine with known resonances. They need a dedicated checkout of the host, because the setup script writes into it, and a Python environment with the requirements of both projects:

```bash
git clone https://github.com/Klipper3d/klipper /tmp/klipper
pip install -r /tmp/klipper/scripts/klippy-requirements.txt -r requirements.txt pytest pytest-xdist
tests/host/setup_host.sh /tmp/klipper
SHAKETUNE_HOST_DIR=/tmp/klipper pytest tests/host -n auto
```

These tests do not reproduce real timing. Changes to recording, process handling or movements must also be tested on a printer.

## Rust core

`core/` is the analysis of version 8. The same code runs on the printer, as the `shaketune` program, and in the browser, through WebAssembly. It has no access to files, network or clock.

```
core/
  check_layers.sh         fails when a module uses a higher layer
  compare.py              shows the results of Python and Rust side by side
  FORMAT.md               format of the recordings of version 8
  crates/core/src/        layers, from the lowest to the highest. Each one only uses the ones before it
    dsp/                  signal processing on plain numbers. Welch computes every spectrum
    shapers/              input shapers and selection rules, one table per host
    recording/            reads the files and the streams, repairs the samples
    analyses/  live.rs    one file per type of test, and the spectrum during a test
    findings/  result.rs  one file per detector, and what is stored
  crates/core/tests/      equality.rs (same results as Python), choices.rs (deliberate choices that look like mistakes), ...
  crates/cli/             the program of the printer
  crates/wasm/            the JavaScript interface
docs/issues/              one page per detector, included in the core
```

```bash
cd core
./check_layers.sh
cargo fmt --all
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace           # add "--test equality -- --nocapture" to see the differences with Python
cargo run --release -p shaketune-cli -- analyze '{"kind": "input_shaper"}' recording.stdata result.json
cargo build --release -p shaketune-wasm --target wasm32-unknown-unknown
```

- **Results are numbers and identifiers**, never sentences. A threshold or a zone shown on a graph is a field of the result. Adding a field is free, changing the meaning of one increases `SCHEMA`. `tests/references/schema.json` has the names and types of every field: a test fails when they change, and tells how to update it.
- **The plugin, the program and the page can have different versions.** `shaketune version` gives what the program reads and writes. An unknown parameter is ignored and named in the result, an unknown chunk of a recording is skipped unless it is required, and an error has a code and values besides its sentence.
- **A file can come from anyone.** `recording/mod.rs` has the limits of what is read, chosen from the largest real test. A recording whose end is missing gets the `truncated` warning, and the analyses of a sweep refuse it when the sweep is not complete.
- **Errors, never panics.** A file from a user can contain anything. `unwrap`, `expect` and `panic!` are refused outside of the tests.
- **Same results as Python.** `tests/references/` has the results of the Python code for synthetic recordings. After a change of the Python analysis or of a host, create them again for both hosts, in an environment with `requirements.txt`: `python core/crates/core/tests/references/generate.py klipper ~/klipper`, then the same with `kalico ~/kalico`.
- **Compare with Python:** `python core/compare.py klipper ~/klipper recording.stdata` analyzes a recording with both and shows each value side by side. It fails if one of them is different.
  It needs `requirements.txt` and the program built with `cargo build --release -p shaketune-cli`. Without any recording, the synthetic ones are used.
- **A new type of test:** a file in `analyses/` with `Parameters`, `Data` and `compute`, then one variant in both enums of `analyses/mod.rs`. The compiler shows the other places.
- **A new detector:** a file in `findings/`, a line in `DETECTORS`, and its page `docs/issues/<id>.md`.

## Conventions

- Python 3.9 is the oldest supported version. Lines are limited to 120 characters and strings use single quotes; the settings are in `pyproject.toml`.
- Comments are one line and explain what the code does when it is not obvious. They do not tell the history of a change.
- Frequencies are in Hz, distances in mm, accelerations in mm/s².
- `develop` is the integration branch and the target of pull requests. `main` is what users receive through Moonraker updates, so it only gets releases.
- Commit messages have one summary line, and a short paragraph if the change needs context.
