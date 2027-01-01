# Shake&Tune

Shake&Tune measures the vibrations of 3D printers that run [Klipper](https://github.com/Klipper3d/klipper) or [Kalico](https://github.com/KalicoCrew/kalico): it moves the toolhead, records an accelerometer, and analyzes the recording. "Host" below means the Klipper or Kalico process.

This branch, `next`, is version 8, in development. Version 7 (a Python plugin of the host) is on `main` and is not here. Read `ARCHITECTURE.md` first: it says which parts exist and which are coming.

## Layout

```
core/                     Rust workspace
  rust-toolchain.toml     the version of Rust, the same for everybody
  deny.toml               rules of "cargo deny" for the crates
  check_layers.sh         fails when a module uses a higher layer
  FORMAT.md               format of the recordings of version 8
  crates/core/src/        layers, from the lowest to the highest. Each one only uses the ones before it
    dsp/                  signal processing on plain numbers. Welch computes every spectrum
    shapers/              input shapers and selection rules, one table per host
    recording/            reads the files and the streams, repairs the samples
    analyses/  live.rs    one file per type of test, and the spectrum during a test
    findings/  result.rs  one file per detector, and what is stored
  crates/core/tests/      equality.rs (same results as version 7.1), choices.rs (deliberate choices that look like mistakes), ...
    references/           results of version 7.1, made by tools/references.py; sources.json says from which commits
  crates/cli/             the program `shaketune`
  crates/wasm/            the JavaScript interface
docs/                     user documentation; docs/issues/<id>.md, one page per detector
install.py                the installer: detect() reads, plan() gives the steps as data, apply() runs them with a journal
klipper_stub/             module of the hosts that only accepts the [shaketune] section of version 7
tests/host/               G-code in the real planners of the hosts: conftest.py (run_gcode), moves_recorder.py (host module)
                          test_stub.py loads klipper_stub in a copy of the host
tests/installer/          conftest.py builds a printer in a temporary home; stand_in/ plays Moonraker and the host
  screens/                what the installer shows in each case, compared by the tests
  data/component/         a Moonraker component with only what the installer expects from the real one
tests/tools/              tests of the scripts of tools/
tools/
  dist.py  notices.py     build dist/: programs, WebAssembly, manifest.json, THIRD-PARTY.md
  commit_dist.py          makes the commit of a try/ or release branch: sources + dist/
  references.py  compare.py  v7.py    references of the core, from the Python code of version 7.1
  changed_parts.py        which checks a pull request needs
  check_links.py          links of the Markdown documents
.github/workflows/        checks.yml, trial.yml, release.yml, publish.yml
```

## Rules that matter

- **Nothing of ours runs inside the host.** No plugin, no macro. The host is driven by G-code and its API socket. `klipper_stub/` is loaded by the host of a printer that had version 7, and does nothing there.
- **The core has no access to files, network or clock**, and holds no sentence. A result is numbers and identifiers. A threshold or a zone shown on a graph is a field of the result.
- **The programs must only change when `core/` changes.** No version of Shake&Tune in them, and no file from outside `core/` included in them. `version` in `core/Cargo.toml` is the version of the core: increase it when the core computes, reads or writes something else.
- **Same results as version 7.1.** `tests/equality.rs` compares with the references. Do not change a number of the analysis without saying it in the title of the pull request.
- **Errors, never panics.** A file from a user can contain anything. `unwrap`, `expect` and `panic!` are refused outside of the tests.
- **Old files stay readable.** Recordings of versions 5 to 8 must load. Adding a field to a result is free; changing the meaning of one increases `SCHEMA`. `tests/references/schema.json` has the names and types of every field: a test fails when they change, and tells how to update it.
- **A file can come from anyone.** `recording/mod.rs` has the limits of what is read. A recording whose end is missing gets the `truncated` warning.
- **Support both hosts**, in the versions listed in `.github/workflows/checks.yml`. Detect features, not version numbers.
- **A dependency needs a reason.** The tools only use the standard library of Python.
- **The installer runs on machines that nobody sees.** One file, standard library only, Python 3.8, never root. It changes nothing before its question, and every change is written in the journal before it is made, with an undo that can run twice. A new step needs its undo, a failure test and a kill test. Its texts are for people who do not know git: short, calm, and they say how to go back.
- **The stub must never stop a host from starting.** It reads every option, whatever its name, and nothing can leave its callbacks. It must not contain the word that makes Kalico import a module at start (`COMPONENT_HOOK` in its `printer.py`).
- **Never run the installer on a real home folder** to try something: the tests build a temporary one.
- **Workflows**: actions are pinned by commit, a job only gets the permissions that it needs, and the logic is in `tools/`, with its tests.

## Commands

```bash
cd core
./check_layers.sh
cargo fmt --all
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace           # add "--test equality -- --nocapture" to see the differences with version 7.1
cargo run --release -p shaketune-cli -- analyze '{"kind": "input_shaper"}' recording.stdata result.json
```

```bash
ruff check && ruff format --check        # the Python files
pytest tests/tools
pytest tests/installer                   # add --write-screens after a wanted change of a text, and read the diff
python3 tools/check_links.py
python3 tools/dist.py --version test     # builds dist/, as the workflows do; needs rustup
```

Host tests need a dedicated checkout of the host, because the setup script writes into it:

```bash
git clone https://github.com/Klipper3d/klipper /tmp/klipper
pip install -r /tmp/klipper/scripts/klippy-requirements.txt pytest
tests/host/setup_host.sh /tmp/klipper
SHAKETUNE_HOST_DIR=/tmp/klipper pytest tests/host
```

They do not reproduce real timing. What moves a printer must also be tried on a printer, by the maintainer.

The installer is also tested with the real Moonraker, when its checkout is given and the Python has its requirements: `SHAKETUNE_MOONRAKER_DIR=/tmp/moonraker pytest tests/installer/test_moonraker.py`. The restart of the services needs systemd: it is only proven on a printer.

References of the core, after a change of a host: `pip install -r <(python3 tools/v7.py)`, then `python3 tools/references.py klipper ~/klipper`, and the same with `kalico ~/kalico`. `python3 tools/compare.py klipper ~/klipper recording.stdata` shows the values of version 7.1 and of the program side by side; it needs `cargo build --release -p shaketune-cli`.

## Adding or changing things

- **A new type of test:** a file in `analyses/` with `Parameters`, `Data` and `compute`, then one variant in both enums of `analyses/mod.rs`. The compiler shows the other places.
- **A new detector:** a file in `findings/`, a line in `DETECTORS`, and its page `docs/issues/<id>.md`. A test checks that the page exists.
- **A new crate:** it must pass `cargo deny check`, and its licence goes to `THIRD-PARTY.md` by itself.
- **A new built file:** `tools/dist.py`. Every file of `dist/` is in `manifest.json` with its SHA-256.
- **A new step of the installer:** its action in `ACTIONS`, its undo in `undo()`, its sentence in `describe_step()`. The tests that fail and kill at each step find it by themselves; update their lists of steps.

## Conventions

- Lines are limited to 120 characters. Python strings use single quotes; the settings are in `pyproject.toml`.
- Comments are one line and explain what the code does when it is not obvious. They do not tell the history of a change.
- Frequencies are in Hz, distances in mm, accelerations in mm/s².
- `next` is the target of pull requests. `beta` and `stable` are `next` with `dist/`, written only by a release. `main` and `develop` are version 7.
- Commit messages have one summary line, and a short paragraph if the change needs context.
