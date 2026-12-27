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
  shaketune_process.py    runs the graph generation in a child process
  dummy_macros.cfg        macros injected so that commands appear in Mainsail and Fluidd
  cli.py                  offline graph generation
  commands/               one file per command: parameters, movements, recording
  helpers/
    accelerometer.py      recording, .stdata reading and writing
    resonance_test.py     vibration sequences and their execution
    compat.py             differences between host versions
    motors_config_parser.py  TMC driver settings
  graph_creators/
    *_graph_creator.py    one per graph type, links a computation to a plotter
    computations/         signal processing, no plotting
    plotters/             matplotlib only, no signal processing
    computation_results.py  dataclasses passed from computations to plotters
tests/                    unit tests, plus tests/host/ which runs inside a real host
docs/                     user documentation, one page per command
install.sh                installer run by users on their printer
```

## How a command runs

1. The host calls the command handler in `shaketune.py`, which creates a graph creator and a `ShakeTuneProcess`.
2. The function in `commands/` reads the parameters, prepares the printer, and moves the toolhead while `Accelerometer` records.
3. `MeasurementsManager` sends the measurements to a writer process, which stores them in a `.stdata` file.
4. `ShakeTuneProcess` starts a low-priority child process that loads the file, runs the computation, plots the result, and saves a PNG.
5. The command waits for that process through the host's reactor.

A `.stdata` file is a Zstandard-compressed text file with one JSON object per line: `{"name": ..., "samples": [[time, x, y, z], ...]}`. Measurement names carry information that computations parse, such as the axis, belt, angle or speed.

## Rules that matter

- **Never block the host.** Its reactor is a single-threaded event loop that schedules motor steps ahead of time. A stall of a few hundred milliseconds during a movement can shut the printer down with "Timer too close". Wait with `reactor.pause()`, never `time.sleep()` or a blocking read.
- **Keep the host process light.** Heavy computation, plotting, compression and disk writes belong in a child process. Avoid keeping many Python objects alive in the host: garbage collection has to go through them, which causes stalls.
- **Support both hosts.** Every change must work on current Klipper and Kalico, and on the versions listed in `.github/workflows/test.yml`.
- **Leave the printer as it was found.** Restore velocity limits and input shaping after a test, including after an error.
- **Raise host errors for user mistakes.** Use `gcmd.error()`. Any other exception raised in a command shuts the printer down.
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

## Conventions

- Python 3.9 is the oldest supported version. Lines are limited to 120 characters and strings use single quotes; the settings are in `pyproject.toml`.
- Comments are one line and explain what the code does when it is not obvious. They do not tell the history of a change.
- Frequencies are in Hz, distances in mm, accelerations in mm/s².
- `develop` is the integration branch and the target of pull requests. `main` is what users receive through Moonraker updates, so it only gets releases.
- Commit messages have one summary line, and a short paragraph if the change needs context.
