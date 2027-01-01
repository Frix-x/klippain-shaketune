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
| Program | Rust | Here | The command line of the printer: `propose`, `run`, `restore`, `moves`, `analyze`, `version` | Contain an analysis rule |
| Runner, in the program | Rust | Here | One test from start to end: the moves, their check, recording, restoring the printer | Contain an analysis rule |
| Component | Python | Coming | Serving the page; starting and stopping the program; relaying its events | Read a result, compute, know a test |
| Page | JavaScript | Coming. Its interface with the core is here | Screens, graphs, the simulation; the only place where a test is started | Decide a word, a sign or an advice from a number |
| Installer | Python | Here: `install.py` | Installing, updating, removing, going back to version 7 | Run as root; edit `printer.cfg`; touch the folder of version 7 |
| Stub | Python | Here: `klipper_stub/` | Answering to the `[shaketune]` section that version 7 left in a `printer.cfg` | Do anything else |

## 2. Repository

```
core/                   Rust workspace
  crates/core           the analysis
  crates/runner         a test on a real printer: moves, check, host API client, recorder, restore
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

Coming, each with the part that needs it: `moonraker_component/`, `web/`, and `dist/` on the branches of the users.

## 3. The core

The layers of `core/crates/core/src`, from the lowest to the highest. Each one only uses the ones before it, and `core/check_layers.sh` fails otherwise.

| Layer | Content |
|---|---|
| `limits.rs`, `dsp/` | Every number that decides something. Signal processing on plain numbers: Welch computes every spectrum |
| `shapers/`, `ringing/` | Input shapers and selection rules, one table per host. What a corner leaves on a wall |
| `recording/` | Reads the files and the streams, repairs the lost samples |
| `analyses/`, `live.rs` | One file per type of test, and the spectrum during a test |
| `findings/`, `result.rs` | One file per detector, and what is stored |
| `decisions/` | Words and advice that depend on a stored result and on settings |

The five tests are `axes_map`, `belts`, `input_shaper`, `static_frequency` and `vibrations_profile`.

**One source for each rule.** The core decides; the page measures and draws.

| What | Where | Examples |
|---|---|---|
| A number that decides | A line of `limits.rs`: value, unit, reason, and `guess` when prints or users must confirm it. The page receives the list for its help | 20 Hz, 10 µm, 2 µm per mm |
| What depends on one recording | A field of its result, or a finding | The peaks that count with their exact frequency, the resonances of the axis, why each shaper leads or not, the quiet and the noisy speeds; findings `two_peaks`, `rocking_carriage`, `wrong_axes_map`, `motors_not_alike` |
| What also depends on settings, the ones of the printer or tried ones | A function of `decisions/`, fed with parts of the results under the same names | Ringing as a worst case, shapers that cannot be ranked, advised shaper and wall speed, a value at two dates |
| What needs a part | The same functions, fed with what the simulation of the page measured | Advised acceleration going down (two corner errors), two settings compared (corner error, print time) |

- **Ringing** is given "up to": the largest ripple for every wall speed up to the one of the outer walls, with the resonances as measured, 5% lower and 5% higher. `shown` is the only value that may be written: no decimal, two digits above 100, nothing under 10 µm.
- **The resonances of an axis** are a field of its result, with their origin. Today the origin is `spectrum_estimate`: one resonance for each peak, a gain from its height, the damping ratio of the main peak for all, and no resonance that moves against another. On the recordings of one printer it is 3% from a fit for an axis with one peak, and 43% too low for an axis with two. The fit of one resonance per visible peak, from the commanded moves, is coming: it will be another origin of the same field.
- **A constant tone**, as a fan makes, is a field of the result of an axis (`constant_tone`). No recording of a real fan exists yet, so it is not a finding, and it removes no peak.
- **The result of the motors** does not store its energies for each direction and speed: `energies_map` makes them again from the two curves that were measured.

**The interface of the page** is `core/crates/wasm/src/lib.rs`: every function that the page calls, with the types of `types.d.ts`, which `wasm-bindgen` writes in the built module. `analyze` and `version` use the JSON texts of the program. The other functions take and return plain objects; a whole curve is one call, with typed arrays. An error is thrown with its identifier as its name. `crates/wasm/tests/page.mjs` uses the built module in Node.js as the page does, and `tools/dist.py` runs it on what it builds.

**Same results as version 7.1.** `core/crates/core/tests/references/` has the results of the Python code of version 7.1, with the input shapers of each host, for synthetic recordings. The tests of the core compare with them. `tools/references.py` makes them again, with the code of version 7.1 taken from the history of the repository.

## 4. Contracts

| Contract | Format | Owner | Rule of change |
|---|---|---|---|
| Recording | `.stdata`: chunks, a JSON line then compressed samples | `core/FORMAT.md` | A new field or kind of chunk is free. `"required": true` or a higher `format` makes older readers refuse with `newer_format`. Files of versions 5 to 8 are read for ever |
| Result | `.json`: numbers and identifiers, no sentence | `core/crates/core/src/result.rs`; its shape is in `tests/references/schema.json` | One schema number for each test, in `SCHEMAS` of `analyses/mod.rs`. Adding a field is free. Removing one or changing its meaning increases the schema of this test only |
| Program | `shaketune propose / run / restore / moves / analyze / version`; `stop` on its input | `core/crates/cli` | Same commit as what starts it |
| Events | One JSON object per line on the output of the program: `status`, `hello`, `measurement`, `frame`, `warning`, `error`, `recording`, `result`, `proposal`, `moves`, `checked` | `core/crates/runner/src/events.rs`, the only description of them | Unknown events and fields are ignored. A frame may be lost: it is the whole spectrum so far |
| Refusals | A code and values, no sentence | `core/crates/runner/src/error.rs` | A code never changes its meaning |
| Host | G-code and the API socket of Klipper and Kalico: `info`, `gcode/script`, `gcode/subscribe_output`, `objects/query` and `subscribe`, `<chip>/dump_<chip>`, `motion_report/dump_trapq` | The hosts; `core/crates/runner/src/host.rs` is the only file that talks to them | We follow the hosts; our G-code runs in their real planners in the checks |
| Journal | A text file: the G-code that puts the printer back, one command per line. The first one restores the G-code state that the test saved, under a name that a restarted host does not know | `core/crates/runner/src/journal.rs` | |
| History | `history.jsonl` in the folder of the results: a line when a recording ends, one more when its result exists | `core/crates/runner/src/run.rs` | A reader skips a line that it cannot read |
| Finding | `{id, severity, confidence, subject, values, marks}` in a result | `core/crates/core/src/findings` | Its sentence is the `summary:` line of `docs/issues/<id>.md`, filled with `subject` and `values` by what shows it |
| Page and core | The functions of `core/crates/wasm/src/lib.rs`, typed by `types.d.ts` | `core/crates/wasm` | The page calls nothing else. A new function is free; the inputs are parts of the results, so they follow the schema of their test |
| Built files | `dist/manifest.json`: version, what the core reads and writes, SHA-256 of each file | `tools/dist.py` | |
| Installed files | `~/shaketune` (a clone of one branch), a link in the components of Moonraker, two sections in `moonraker.conf`, and for a printer that had version 7 a link in Klipper | `install.py` | What it expects from the parts that are coming is in section 7 |

Coming with its parts: the API between the page and Moonraker.

## 5. A test on the printer

`shaketune run` does one test, from outside the host. `core/crates/runner/src/lib.rs` lists its modules from the ones that know nothing of a printer to the ones that talk to it, and `core/check_layers.sh` keeps them in this order.

**The moves are part of the product.** Every test is a list of segments (a constant acceleration for some time) computed by `moves/<test>.rs`, written as `G1`, `M204` and `G4` lines by `gcode.rs`. `TEST_RESONANCES` is not used. The sweep is designed for G-code: above about 17 Hz a vibration only uses two opposite accelerations of the same size, and the slow back-and-forth comes from halves of unequal lengths, so a line holds an acceleration and its deceleration; the acceleration is raised by what the unequal halves lose, so the machine is excited as by version 7.

**The steps of a test**, in `run.rs`:

1. Read the printer through the API socket, and refuse with a code when it cannot start now: host not ready, print running or paused, axis not homed (nothing homes by itself), kinematics or accelerometer that are not known, bed mesh that could not be loaded again.
2. Compute the moves, write their lines and check them. Nothing was sent yet.
3. Probe: an empty script must come back within 0.3 s, else another command runs and the test is refused.
4. Start the streams of the samples and of the moves, then read the settings that only the answer of a command gives (input shaper, limits of each axis with Kalico, skew correction). A skew that no profile of the config gives again is refused.
5. Open the recording, named `.partial` until it is complete, and write the journal: the G-code that puts everything back. Nothing is changed before. Then probe again, so that the preparation follows the answer of a host that runs nothing.
6. Prepare, in one script: save the G-code state, absolute moves, speed factor of 100%, no G-code offset, no minimum cruise ratio, input shaper off, skew correction and bed mesh cleared. Then read back what it changed, and prove the place: the toolhead is still where the moves were computed from, and its G-code position is the one of the machine, which a `G92` or a transformation of the host would change. A resonance test of the host leaves an old G-code position: a line that stays in place corrects it first.
7. Feed the moves in pieces of a quarter of a second, four of them waiting in the host. Record the samples as they arrive, and send the live spectrum.
8. Restore, in every case: the wait for the moves already sent and every line of the journal go to the host in one write. Then remove the journal.
9. Analyze the recording with the core, write the result and the history.

**The check of the lines** (`envelope.rs`) reads the final text, follows the position line by line, and knows nothing of the code that wrote the lines. Its rules are at the top of the file: only five commands written as plain numbers, under names that a host reads as one word; every position inside the machine and inside the room that the test announced; every speed and acceleration under the limits, and under the Z limits for what moves along Z; no acceleration above 50,000 mm/s², whatever the test announced; the announced end and duration. It plans the lines as a host does (`planner.rs`) to know their duration, and what it planned is what the program expects from the host.

**What is never raised:** the speed limit of the printer and its Z limits. A test that needs more is refused. The acceleration limit is raised to what the test announced, at most 50,000 mm/s², and put back. On its way to a test, the toolhead goes up before it moves along X and Y, and down after: it is never low where the test did not ask it to be. The moves of a test stay 5 mm above Z=0, which is the bed wherever the Z axis ends: the place of a request is refused under it, and the one of the config is raised to it.

**During the moves**, the program stops feeding and restores when: the line `stop` arrives on its input, or a signal that ends it; the host uses too much processor or has too few moves planned ahead (the guard); the planner of the host did not make the expected moves, which happens when a piece came late or when another client moved the toolhead; the absolute mode, the speed factor, the offsets, the limits or the state of the print changed; the samples stopped. A command that changes none of these, such as a light, does not stop a test. The pieces already sent are still made: at most 4 s of moves, around the place of the test.

**A script that was sent will run.** The hosts run the scripts of every client in the order of their arrival, and keep the ones of a client that left. So the program never gives up on what it sent. When the answer to the preparation is late, because a long command of another client came in the instant after the probe, the lines of the journal are sent behind it: the printer is prepared and put back in a row when that command ends. The host reads the write of the restore at once, so nothing of another client runs between the last moves and the last line of the journal, and the program waits for the answers as long as the host answers to a query.

**A print that starts during a test is stopped.** A print gives way to the commands that wait in the host, so while pieces are fed it runs no line before the printer is restored. Between two rows of moves its first lines can run on a printer that is prepared for a test, and nothing can tell which case it was: the restore ends with `SDCARD_RESET_FILE`, and the test fails with `print_started`.

**What nothing here can see:** a `BED_MESH_OFFSET` (the hosts do not tell it, and loading the profile again does not bring it back), a part or a clip on the bed, and what a long command changed when it came in the instant between the probe and the preparation: the journal was written before it.

**A recording only holds moves that were made.** The host gives every move of its planner (`motion_report/dump_trapq`); the program compares them with the expected ones during the test (`follow.rs`), and writes them with their time in the clock of the printer, which is also the clock of the samples.

**When the program dies**, the moves already sent end and the toolhead rests, with the limits of the test. The journal is still there: `shaketune restore` plays it, and a test is refused until then. A host that restarted is back to its config by itself: it does not know the saved state of the first line of the journal, and nothing else is sent.

**In the checks**, `tests/host/` runs the lines of `shaketune moves` for every test, on several printers, in the real planner of both hosts, and compares the moves that the planner made with the expected ones. The tests of the runner use a fake host (`core/crates/runner/tests/common`) with a simulated machine: the recordings must give its resonances. It is as unkind as a real one where it matters: a G-code position that is not the one of the toolhead, a state that is only told when it changes, scripts that wait behind a long command, a print that starts.

These checks do not reproduce real timing. What moves a printer is tried on a printer by the maintainer before a release.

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
5. **A dependency needs a reason in its pull request.** Today: 5 Rust crates in the core, 1 more for the signals of the program, 2 more for WebAssembly, no Python package.
6. **A movement starts from an explicit press or command, now, or it is refused.** Before a test sends a line, its whole path is checked; before it changes anything, the way back is written.
7. **Nothing is merged to be cleaned later**, and nothing is merged or released before it ran on a printer.
