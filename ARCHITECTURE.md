# Architecture of Shake&Tune 8

Version 8 is being built. Each part below is marked **here** when it is in this repository, and **coming** when it is decided but not written yet. Nothing is said of a part beyond what is decided.

## 1. The idea

**Nothing of ours runs in Klipper.** A Rust program drives the printer from outside, with plain G-code, and a web page is the only way to use it.

```
 PRINTER
 ┌ Klipper / Kalico ───────────────┐  its API socket   ┌ shaketune (Rust program, one per test) ┐
 │ nothing of ours                 │<──────────────────│ run: checks, sends the moves as G-code, │
 │                                 │  G-code in pieces │      restores the printer, receives    │
 │                                 │──────────────────>│      the samples, writes the recording │
 └─────────────────────────────────┘  samples, state   │      and the result                    │
                                                       │ analyze, version                       │
 ┌ Moonraker ──────────────────────┐  starts it,       └───────┬────────────────────────────────┘
 │ its own API: files, database,   │  stop, events             │ same library
 │ emergency stop                  │<──────────────────┌───────┴───────────────────────┐
 │ + our component: serves the     │                   │ core (Rust): reads, computes, │
 │   page, starts and stops the    │                   │ decides. No file, no network  │
 │   program, relays its events    │                   └───────┬───────────────────────┘
 └──────────────┬──────────────────┘                           │
                │ http + websocket                             │
 BROWSER        v                                              │
 ┌ page (plain JavaScript modules) ┐  WebAssembly              │
 │ screens, graphs, simulation     │<──────────────────────────┘
 └─────────────────────────────────┘
```

| Part | Language | State | Owns | Must not |
|---|---|---|---|---|
| Core | Rust | Here | Reading recordings, every analysis, every limit that changes a word or an advice, findings, results | Touch files, network or clock; hold a sentence |
| Program | Rust | Here: `analyze`, `live`, `version` | The command line of the printer | Contain an analysis rule |
| Runner, in the program | Rust | Coming | One test from start to end: the moves, their check, recording, restoring the printer | Contain an analysis rule |
| Component | Python | Coming | Serving the page; starting and stopping the program; relaying its events | Read a result, compute, know a test |
| Page | JavaScript | Coming | Screens, graphs, the simulation; the only place where a test is started | Decide a word, a sign or an advice from a number |
| Installer | Python | Here: `install.py` | Installing, updating, removing, going back to version 7 | Run as root; edit `printer.cfg`; touch the folder of version 7 |
| Stub | Python | Here: `klipper_stub/` | Answering to the `[shaketune]` section that version 7 left in a `printer.cfg` | Do anything else |

## 2. Repository

```
core/                   Rust workspace
  crates/core           the analysis
  crates/cli            the program `shaketune`
  crates/wasm           the core for the browser
  FORMAT.md             format of the recordings
docs/                   user documentation; docs/issues/<id>.md, one page per finding
klipper_stub/           the module that does nothing, for the printers that had version 7
install.py              the installer: one file, standard library only
tests/
  host/                 G-code run in the real planners of Klipper and Kalico, and the stub loaded by them
  installer/            the installer on complete printers in temporary home folders
  tools/                tests of the scripts of tools/
tools/                  small Python scripts: built files, references, checks
.github/workflows/      checks, trial builds, releases
requirements.txt, system-dependencies.json    empty: Moonraker's update needs them to exist
```

Coming, each with the part that needs it: `core/crates/runner`, `moonraker_component/`, `web/`, and `dist/` on the branches of the users.

## 3. The core

The layers of `core/crates/core/src`, from the lowest to the highest. Each one only uses the ones before it, and `core/check_layers.sh` fails otherwise.

| Layer | Content |
|---|---|
| `dsp/` | Signal processing on plain numbers. Welch computes every spectrum |
| `shapers/` | Input shapers and selection rules, one table per host |
| `recording/` | Reads the files and the streams, repairs the lost samples |
| `analyses/`, `live.rs` | One file per type of test, and the spectrum during a test |
| `findings/`, `result.rs` | One file per detector, and what is stored |

The five tests are `axes_map`, `belts`, `input_shaper`, `static_frequency` and `vibrations_profile`.

**Same results as version 7.1.** `core/crates/core/tests/references/` has the results of the Python code of version 7.1, with the input shapers of each host, for synthetic recordings. The tests of the core compare with them. `tools/references.py` makes them again, with the code of version 7.1 taken from the history of the repository.

## 4. Contracts

| Contract | Format | Owner | Rule of change |
|---|---|---|---|
| Recording | `.stdata`: chunks, a JSON line then compressed samples | `core/FORMAT.md` | A new field or kind of chunk is free. `"required": true` or a higher `format` makes older readers refuse with `newer_format`. Files of versions 5 to 8 are read for ever |
| Result | `.json`: numbers and identifiers, no sentence | `core/crates/core/src/result.rs`; its shape is in `tests/references/schema.json` | Adding a field is free. Removing one or changing its meaning increases `SCHEMA` |
| Program | `shaketune analyze / live / version`; events as JSON lines on its output | `core/crates/cli` | `run`, `propose`, `moves` and `restore` are coming with the runner |
| Finding | `{id, severity, confidence, values, marks}` in a result | `core/crates/core/src/findings` | Its sentence is the `summary:` line of `docs/issues/<id>.md`, filled with `values` by what shows it |
| Built files | `dist/manifest.json`: version, what the core reads and writes, SHA-256 of each file | `tools/dist.py` | |

| Installed files | `~/shaketune` (a clone of one branch), a link in the components of Moonraker, two sections in `moonraker.conf`, and for a printer that had version 7 a link in Klipper | `install.py` | What it expects from the parts that are coming is in section 7 |

Coming with their parts: the events of a test, the G-code and the API socket of the hosts, the API between the page and Moonraker, the history of the results.

## 5. A test on the printer (coming)

Decided, and tried by hand on a real printer, but not written yet:

- Every test is a list of moves computed by the runner and sent as `G1` and `M204` lines to the API socket of the host. `TEST_RESONANCES` is not used. The samples come from the accelerometer endpoint of the same socket.
- Nothing is sent before the whole test was checked as text against the limits of the machine. Nothing is changed before the G-code that puts everything back is written in a file.
- The moves are fed in small pieces, so that a stop takes a few seconds, and so that a command of another client is seen.
- A test starts now or is refused. Nothing homes by itself.

What is here for it: `tests/host/` runs G-code in the real planner of both hosts and gives the moves that the planner made. Its first tests check what the moves of a test rely on, such as a tiny line that holds the lowest speed between two lines.

## 6. Delivery

```
main, develop   version 7. They never receive version 8
next            the sources of version 8. Target of pull requests
beta, stable    next + dist/, written only by merging a release pull request
try/<name>      a branch + dist/, so that a printer can try it before the merge
```

- Moonraker updates a printer with git, and runs nothing. So the built files are committed, in `dist/`, on the branches that the printers follow. On `next`, `dist/` does not exist.
- `dist/` has `bin/<aarch64|armv7|x86_64>/shaketune`, `wasm/`, `THIRD-PARTY.md` and `manifest.json`. `tools/dist.py` builds it, on a PC as in the workflows.
- **The programs hold no version of Shake&Tune and no text of the documentation.** They only change when `core/` changes; otherwise a release copies the programs of the previous one. The version of a release is only in `manifest.json`. The core has its own version, in `core/Cargo.toml`.
- "Trial build" is started by hand on a branch and makes `try/<branch>`. "Release" is started by hand on `next` and opens the pull request `release/<version>` towards `beta` or `stable`; merging it is the release, and "Publish" then makes the tag.
- Only the last job of these workflows can write to the repository, and it builds nothing.

## 7. Installation

`install.py` is one file that users paste a line to run. It needs Python 3.8 and nothing else, is never root, and restarts the services through Moonraker. It talks to Moonraker on its unix socket, which asks for no login.

```
detect()   reads the machine, changes nothing
plan()     what was found -> the list of steps, as data, or the reasons to refuse
apply()    runs the steps; before each one, writes in a journal how to undo it
```

- **What it installs.** A clone of one branch in `~/shaketune`; the link `components/shaketune` in the folder of Moonraker, to `moonraker_component/shaketune`; in `moonraker.conf`, `[update_manager shaketune]` (which restarts Moonraker only) and `[shaketune]`. After that, Moonraker's updates bring every new version.
- **A printer that had version 7.** Its `printer.cfg` has a `[shaketune]` section, and a host refuses to start when no module answers to a section. The installer does not edit `printer.cfg` and does not touch the folder of version 7. With one rename, it points the link that version 7 made in the host (`klippy/extras/shaketune`, or `klippy/plugins/shaketune` on a Kalico that has it there) to `klipper_stub/`. This module reads every option of the section and tells the user to remove it: in the warnings of the configuration, which Mainsail and Fluidd show, when the host has them, and once in the console, five seconds after the host is ready. The update section of version 7 is turned off with `#~ ` in front of its lines, so that `--back-to-v7` finds it again.
- **Order.** Download and check beside the final folder; link the component; edit `moonraker.conf`; restart Moonraker and check that it loaded the component; only then switch the link in the host and restart it. A component that does not load never costs a restart of the host.
- **The journal.** `~/.shaketune-install/<date>/` has the copies of the edited files, a log, and the journal: one line per change, written and flushed to the disk before the change, that says how to undo it. Every undo can be done twice. A step that fails, Ctrl+C or a stop makes the same run undo everything; after a kill or a power cut, the next run finds the open journal and undoes it before anything else. A closed SSH session does not stop a run.
- **At the end**, the host must be ready, Moonraker must run the version of `dist/manifest.json`, the page must answer, and a new `plan()` must be empty.
- **Refusals**, all before the first change: root; a print that runs or is paused; a host that is not ready; a Moonraker that does not answer, is older than 0.9.0, or cannot restart the services; a processor without a program; a user macro that replaces a command of version 7 with `rename_existing`; a Shake&Tune older than version 5; a module of version 7 that is a real folder.

What the installer expects from the parts that are coming:

| From | What |
|---|---|
| A release branch | `install.py`, `klipper_stub/`, `moonraker_component/shaketune/` (a folder that Moonraker can load), `dist/manifest.json` and `dist/bin/<processor>/shaketune` |
| The program | `shaketune version` ends with the code 0 and writes JSON |
| The component | Loaded for the `[shaketune]` section. `server.shaketune.propose` answers with `{"version": ...}`, the version of `dist/manifest.json`, also on a printer that cannot run a test. `/server/shaketune/` answers without a login |

`tests/installer/data/component` is a component that has only this, for the tests.

## 8. Rules that matter

1. **Nothing of ours runs inside Klipper.** The stub of a printer that had version 7 does nothing.
2. **The core decides; the page measures and draws.** A number that can change a word, a sign, an advice or a stored value is in the core.
3. **A result is numbers and identifiers.** Sentences live in `docs/`.
4. **Never remove** the reading of an old file.
5. **A dependency needs a reason in its pull request.** Today: 5 Rust crates in the core, 2 more for WebAssembly, no Python package.
6. **A movement starts from an explicit press or command, now, or it is refused.** Before a test sends a line, its whole path is checked; before it changes anything, the way back is written.
7. **Nothing is merged to be cleaned later**, and nothing is merged or released before it ran on a printer.
