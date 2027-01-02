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
    limits.rs             every number that decides something, with its unit and its reason
    dsp/                  signal processing on plain numbers. Welch computes every spectrum
    shapers/              input shapers and selection rules, one table per host
    ringing/              what a corner leaves on a wall, from the resonances of an axis
    recording/            reads the files and the streams, repairs the samples
    analyses/  live.rs    one file per type of test, and the spectrum during a test
    findings/  result.rs  one file per detector, and what is stored
    decisions/            words and advice from a stored result and settings: filters, speed, acceleration, comparisons
  crates/core/tests/      equality.rs (same results as version 7.1), choices.rs (deliberate choices that look like mistakes), ...
    references/           results of version 7.1, made by tools/references.py; sources.json says from which commits
  crates/runner/src/      a test on a real printer. lib.rs lists the modules in the order of their layers
    moves/                one file per test: its parameters, what is proposed for them, its moves as segments
    gcode.rs  planner.rs  segments to lines and pieces; what the planner of a host makes of lines
    envelope.rs           the check of the lines as text, before anything is sent. It knows nothing of moves/ and gcode.rs
    host.rs  session.rs   the API socket of the host: the only file that talks to it, and the requests of a test
    run.rs                the steps of a test, and `restore`; follow.rs, recorder.rs, journal.rs, printer.rs help it
    events.rs  error.rs   what the program says: the only description of its events, and the codes of the refusals
  crates/runner/tests/    run.rs against the fake host of common/; moves.rs with random and hostile values
  crates/cli/             the program `shaketune`
  crates/wasm/            every function that the page calls (src/lib.rs), their types (src/types.d.ts), and
                          tests/page.mjs that uses the built module in Node.js
docs/                     user documentation; docs/issues/<id>.md, one page per detector; docs/tests/<kind>.md, one per test
web/                      the page: plain JavaScript modules, served as they are. No build, no framework
  main.js  index.html     start of the page. Folders from the lowest layer to the highest; each only imports the ones before
  vendor/                 lit-html, marked and the font, with vendor.json: version, licence and SHA-256 of each
  text.js  locales/       t(key, values), numbers and units; every sentence is a key of locales/en.json
  compute/                the core in a worker (client.js, worker.js), and result.d.ts, written by tools/result_types.py
  printer/                source.js (what a printer is for the page) and its three forms: moonraker.js (the only file
                          that knows Moonraker and the component), file.js, demo.js; run.js follows the events of a test
  review/                 from levels and identifiers to signs, to what to look at, and to the state of each goal. Compares no number
  app/                    store.js (the state), view.js (the state in the address), actions.js (what a press does)
  graphs/                 drawing.js (every drawing limit), plot.js, and plates/: a plate is {id, draw(context, box, result, options)}
  measurements/           for each test: its plates, the values beside them, the table behind them
  screens/                templates only: page, top, banner, left (the goals), stage, running, rail, doc; part.js is the
                          seam of the simulated part; figure.js is the graph element
  style/                  tokens.css (every colour and size), then one file per region
  tests/                  checks without a browser (node --test), and journeys/ in a real browser
install.py                the installer: detect() reads, plan() gives the steps as data, apply() runs them with a journal
klipper_stub/             module of the hosts that only accepts the [shaketune] section of version 7
moonraker_component/shaketune/   the package that Moonraker loads for the [shaketune] section of moonraker.conf
  __init__.py             the endpoints, the folders of a printer, and the codes of the refusals of the component
  files.py                the page, the core for the browser and the documentation, sent without a login
  program.py              the program of this processor: compared with dist/manifest.json, then started
  runs.py                 a program that runs: its events as they come, its stop, what is kept of it
tests/host/               G-code in the real planners of the hosts: conftest.py (run_gcode), moves_recorder.py (host module),
                          test_moves.py (the lines of `shaketune moves` for every test),
                          test_stub.py (loads klipper_stub in a copy of the host)
tests/component/          real_moonraker.py builds a release and starts the real Moonraker on it; fake_program.py plays
                          the program, and goes wrong as a test asks
tests/installer/          conftest.py builds a printer in a temporary home; stand_in/ plays Moonraker and the host
  screens/                what the installer shows in each case, compared by the tests
tests/tools/              tests of the scripts of tools/
tools/
  dist.py  notices.py     build dist/: programs, WebAssembly, manifest.json, THIRD-PARTY.md
  commit_dist.py          makes the commit of a try/ or release branch: sources + dist/
  references.py  compare.py  v7.py    references of the core, from the Python code of version 7.1
  changed_parts.py        which checks a pull request needs
  serve_page.py           serves the page at the addresses of the component, without a printer
  result_types.py         writes web/compute/result.d.ts from the shape of the results
  check_links.py          links of the Markdown documents
.github/workflows/        checks.yml, trial.yml, release.yml, publish.yml
```

## Rules that matter

- **Nothing of ours runs inside the host.** No plugin, no macro. The host is driven by G-code and its API socket. `klipper_stub/` is loaded by the host of a printer that had version 7, and does nothing there.
- **The core has no access to files, network or clock**, and holds no sentence. A result is numbers and identifiers. A threshold or a zone shown on a graph is a field of the result.
- **The core decides; the page measures and draws.** A number that can change a word, a sign, an advice or a stored value is a line of `limits.rs`. What depends on one recording is a field of its result, or a finding. What also depends on settings is a function of `decisions/`, which the page calls through `crates/wasm`: it is fed with parts of the results and with what the simulation of the page measured.
- **The programs must only change when `core/` changes.** No version of Shake&Tune in them, and no file from outside `core/` included in them. `version` in `core/Cargo.toml` is the version of the core: increase it when the core computes, reads or writes something else.
- **Same results as version 7.1.** `tests/equality.rs` compares with the references. Do not change a number of the analysis without saying it in the title of the pull request.
- **Errors, never panics.** A file from a user can contain anything. `unwrap`, `expect` and `panic!` are refused outside of the tests.
- **Old files stay readable.** Recordings of versions 5 to 8 must load. Adding a field to a result is free; removing one or changing its meaning increases the schema of its test, in `SCHEMAS` of `analyses/mod.rs`. `tests/references/schema.json` has the names and types of every field: a test fails when they change, and tells how to update it.
- **A file can come from anyone.** `recording/mod.rs` has the limits of what is read. A recording whose end is missing gets the `truncated` warning.
- **Nothing is sent before it is checked as text, and nothing is changed before the way back is written.** A new kind of line needs its rule in `envelope.rs`, with lines that break it. A new setting that a test changes needs its line in the journal, and the fake host must know it.
- **A script that was sent will run**, even when the program left: the hosts drop none. What undoes it is sent behind it, and waited for. The host only tells a state when it changes: what listens must never miss a message.
- **The speed limit and the Z limits of a printer are never raised.** A test that needs more is refused with a code. The limits that a test cannot pass, whatever its parameters, are in `machine.rs`.
- **A test starts now or is refused**, and nothing homes by itself. Only `host.rs` talks to a host.
- **Samples are written as they arrive**, never kept: the program runs on boards with little memory.
- **Support both hosts**, in the versions listed in `.github/workflows/checks.yml`. Detect features, not version numbers.
- **A dependency needs a reason.** The tools only use the standard library of Python.
- **The installer runs on machines that nobody sees.** One file, standard library only, Python 3.8, never root. It changes nothing before its question, and every change is written in the journal before it is made, with an undo that can run twice. A new step needs its undo, a failure test and a kill test. Its texts are for people who do not know git: short, calm, and they say how to go back.
- **The component knows no test.** It gives the `test` of the page to the program as it is, and relays the events as they are. It only reads their names: `frame`, and the ones that it keeps for a page that arrives later.
- **The component never ends a program, and never holds Moonraker.** The program is a plain child process, not one of asyncio, which kills its child processes when Moonraker restarts. It stops at `stop`, at a signal, or when nobody reads its events, and no timeout of ours ends it. What reads a file or starts a process runs in a thread. What waits must be held by something: Moonraker 0.9 keeps no reference to its tasks, and Python then drops a task that only waits for itself.
- **The component only uses Python 3.8, its standard library and what Moonraker ships.** It must work from Moonraker 0.9.0 to its main branch: read the code of both before using a function of Moonraker.
- **The stub must never stop a host from starting.** It reads every option, whatever its name, and nothing can leave its callbacks. It must not contain the word that makes Kalico import a module at start (`COMPONENT_HOOK` in its `printer.py`).
- **Never run the installer on a real home folder** to try something: the tests build a temporary one.
- **The page decides nothing from a number.** A word, a sign, an advice or a level comes from a field of a result or from a function of `crates/wasm`. A number that only chooses a drawing is in `web/graphs/drawing.js`, and a colour in `web/style/tokens.css`.
- **Every sentence of the page is a key of `web/locales/en.json`**, used through `t()`; the sentences of the findings and the explanations come from `docs/`. Each code of `error.rs`, of the runner and of the core, has two sentences: what happened, and what to do. A check fails on a missing or an unused key.
- **A lower folder of `web/` never imports a higher one**, and only `printer/moonraker.js` knows Moonraker. The state of the page is in the address; the screens read the store and change nothing.
- **The page has no build step and no package.** What is not ours is in `web/vendor/`, with its licence, its version and its SHA-256. `web/package.json` only has the tools of the checks.
- **A plate accepts a result without a newer field**, and draws the same on a canvas and on a page of a report: it only gets a drawing context and a box.
- **Workflows**: actions are pinned by commit, a job only gets the permissions that it needs, and the logic is in `tools/`, with its tests.

## Commands

```bash
cd core
./check_layers.sh
cargo fmt --all
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace           # add "--test equality -- --nocapture" to see the differences with version 7.1
cargo run --release -p shaketune-cli -- analyze '{"kind": "input_shaper"}' recording.stdata result.json
cargo run --release -p shaketune-cli              # the usage, with the requests of `run` and `moves`
```

The tests of the runner start a fake host whose clock counts its own ticks, 16 times faster than a real one: they take a minute, and a busy processor only makes them longer.

```bash
python3 tools/dist.py --wasm             # the core for the page, in dist/wasm; needs rustup
python3 tools/serve_page.py              # the page at http://127.0.0.1:8137/server/shaketune/#demo=voron
cd web && npm ci                         # the tools of the checks: TypeScript, and nothing else
npm run check                            # types, then layers, sentences, vendored files, sources, plates
npm run journeys                         # the journeys in Chromium at two sizes; add --sizes=all, or names of journeys
npm run measure -- recording.stdata      # first load, and the analysis of a recording, measured
```

The journeys start a headless Chromium of the machine (`CHROMIUM` names another program) and a printer of their own: the files of the page, and a Moonraker that plays the events of real tests. They wait for what the page says, never for a fixed time.

```bash
ruff check && ruff format --check        # the Python files
pytest tests/tools
pytest tests/installer                   # add --write-screens after a wanted change of a text, and read the diff
python3 tools/check_links.py
python3 tools/dist.py --version test     # builds dist/, as the workflows do; needs rustup and Node.js
node core/crates/wasm/tests/page.mjs dist/wasm   # uses the built module as the page does; dist.py runs it too
```

Host tests need a dedicated checkout of the host, because the setup script writes into it:

```bash
git clone https://github.com/Klipper3d/klipper /tmp/klipper
pip install -r /tmp/klipper/scripts/klippy-requirements.txt pytest
tests/host/setup_host.sh /tmp/klipper
(cd core && cargo build --release -p shaketune-cli)      # test_moves.py runs `shaketune moves`
SHAKETUNE_HOST_DIR=/tmp/klipper pytest tests/host
```

They do not reproduce real timing. What moves a printer must also be tried on a printer, by the maintainer.

The installer is also tested with the real Moonraker, when its checkout is given and the Python has its requirements: `SHAKETUNE_MOONRAKER_DIR=/tmp/moonraker pytest tests/installer/test_moonraker.py`. The restart of the services needs systemd: it is only proven on a printer.

The component is only tested in the real Moonraker, with the same checkout and Python. Its tests are skipped without them:

```bash
git clone https://github.com/Arksine/moonraker /tmp/moonraker
pip install -r /tmp/moonraker/scripts/moonraker-requirements.txt pytest
SHAKETUNE_MOONRAKER_DIR=/tmp/moonraker pytest tests/component
# With the real program too, which finds no host there
SHAKETUNE_PROGRAM=$PWD/core/target/release/shaketune SHAKETUNE_MOONRAKER_DIR=/tmp/moonraker pytest tests/component
```

Moonraker 0.9.0 itself needs Python 3.10 or newer, or 3.7: it runs on Python 3.8 from 0.9.1. `test_lease.py` waits for a lease to end, and `test_moonraker_stops.py` for Moonraker to leave: a minute each.

References of the core, after a change of a host: `pip install -r <(python3 tools/v7.py)`, then `python3 tools/references.py klipper ~/klipper`, and the same with `kalico ~/kalico`. `python3 tools/compare.py klipper ~/klipper recording.stdata` shows the values of version 7.1 and of the program side by side; it needs `cargo build --release -p shaketune-cli`.

## Adding or changing things

- **A new type of test:** a file in `analyses/` with `Parameters`, `Data` and `compute`, then one variant in both enums of `analyses/mod.rs`. The compiler shows the other places.
- **A new movement, or a change of one:** its file in `crates/runner/src/moves/`, with `Parameters`, `propose` and `plan`, and for a new test one variant in `Test` of `moves/mod.rs`. Add a case in `tests/host/test_moves.py` and in `crates/runner/tests/`. Increase the version of the movement when the same parameters give other segments.
- **A new event or code of refusal:** `events.rs` or `error.rs`. A code never changes its meaning. The component relays a new event by itself; name it in `KEPT` of `runs.py` when a page that arrives later needs the last one.
- **A new method of the component, or a change of one:** its handler in `moonraker_component/shaketune/__init__.py`, a test in `tests/component/` with what `fake_program.py` must play for it, and its line in section 4 of `ARCHITECTURE.md`. The page changes in the same commit.
- **A new command of the program that the component starts, or a new field of its request:** `test_real_program.py` must start it with the real program.
- **A new detector:** a file in `findings/`, a line in `DETECTORS`, and its page `docs/issues/<id>.md`. A test checks that the page exists.
- **A new limit:** a line in `limits.rs`, with `guess` when no host gives it and it was not measured on several printers.
- **A new answer for the page:** a function in `decisions/`, its function in `crates/wasm/src/lib.rs` with its types in `types.d.ts`, a known answer in `tests/decisions.rs`, and a line in `crates/wasm/tests/page.mjs`. A whole curve is one call, with arrays.
- **A new sentence of the page:** its key in `web/locales/en.json`, used with `t()`. A new code of `error.rs` needs `error.<code>.what` and `error.<code>.do`: a check names the missing ones.
- **A new graph:** a plate in `web/graphs/plates/`, its line in the file of its test in `web/measurements/`, its limits in `drawing.js`, and a line in `web/tests/plates.test.mjs`. A new field of a result: `python3 tools/result_types.py`.
- **A new thing that the page asks to Moonraker or to the component:** in `web/printer/moonraker.js`, with its fields typed there, the fake printer of `web/tests/journeys/printer.mjs`, and a journey.
- **A new vendored file:** the file as its authors publish it, its licence, and its entry in `web/vendor/vendor.json`.
- **A new crate:** it must pass `cargo deny check`, and its licence goes to `THIRD-PARTY.md` by itself.
- **A new built file:** `tools/dist.py`. Every file of `dist/` is in `manifest.json` with its SHA-256.
- **A new step of the installer:** its action in `ACTIONS`, its undo in `undo()`, its sentence in `describe_step()`. The tests that fail and kill at each step find it by themselves; update their lists of steps.

## Conventions

- Lines are limited to 120 characters. Python strings use single quotes; the settings are in `pyproject.toml`.
- Comments are one line and explain what the code does when it is not obvious. They do not tell the history of a change.
- Frequencies are in Hz, distances in mm, accelerations in mm/s².
- `next` is the target of pull requests. `beta` and `stable` are `next` with `dist/`, written only by a release. `main` and `develop` are version 7.
- Commit messages have one summary line, and a short paragraph if the change needs context.
