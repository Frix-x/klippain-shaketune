# Contributing to Shake&Tune

Thank you for helping. This page says what to install, where things live, and what to touch for the usual changes. How the parts fit together is in [ARCHITECTURE.md](./ARCHITECTURE.md).

Version 8 is being built: a part of the page is not here yet. This page only describes what can be changed today. For version 7, see the `main` branch.

## What you need

| You want to change | Install | Run |
|---|---|---|
| A text, a documentation page | Nothing. Edit the file on GitHub | The checks run on your pull request |
| An analysis, a limit, a finding, a shaper | [Rust](https://rustup.rs), with `rustup` | In `core/`: `cargo test --workspace`, `./check_layers.sh` |
| G-code in the real planners | Also a checkout of Klipper or Kalico | See "Host tests" below |
| A script of `tools/` | Python 3.12 or newer, `ruff`, `pytest` | `ruff check`, `ruff format`, `pytest tests/tools` |
| The page: a sentence, a graph, a screen | [Node.js](https://nodejs.org) 22 or newer, Chromium or Chrome, and Rust for the core of the page | In `web/`: `npm ci`, `npm run check`, `npm run journeys`; see "The page" below |
| The installer, or the module for the printers that had version 7 | Python 3.8 or newer, `git`, `ruff`, `pytest` | `pytest tests/installer`; see "Installer tests" below |
| The Moonraker component | Python 3.8 or newer, a checkout of Moonraker and its requirements, `ruff`, `pytest` | See "Component tests" below |

`rustup` installs the version of Rust that `core/rust-toolchain.toml` names. You never need a printer to open a pull request. Say in it what you could not test.

## Where things live

```
core/           every computation and every limit (crates/core), a test on a printer (crates/runner), the program
                (crates/cli), the browser side (crates/wasm)
docs/           what users read
web/            the page: plain JavaScript modules, with its checks in web/tests/
install.py      the installer
klipper_stub/   the module that accepts the [shaketune] section of version 7, and does nothing else
moonraker_component/   what Moonraker loads: it serves the page, starts and stops the program, relays its events
tests/host/     G-code in the real planners of Klipper and Kalico, and the stub loaded by them
tests/component/  the component in the real Moonraker
tests/installer/  the installer on printers built in temporary home folders
tests/tools/    tests of the scripts
tools/          scripts: built files, references of the core, checks
```

Pull requests target `next`. `beta` and `stable` are made by the release; `main` is version 7.

## Rules

1. **Nothing of ours runs inside Klipper.**
2. **The core decides.** A number that can change a word, a sign, an advice or a stored value lives in the core, in `limits.rs`.
3. **No sentence in the core.** A finding is an identifier and numbers; its sentence is in `docs/issues/`.
4. **No version of Shake&Tune in the core**, and no file of `docs/` included in it: the programs must only change when `core/` changes. Increase `version` in `core/Cargo.toml` when you change what the core computes, reads or writes.
5. **Never remove** the reading of an old file.
6. **A new dependency needs a reason** in the pull request. The usual answer is no.
7. **Errors, never panics.** A file from a user can contain anything.
8. Comments are one line and say what the code does. No history in comments.
9. Units: Hz, mm, mm/s², seconds.
10. **The page decides nothing from a number**, and holds no sentence in its code: a word or a sign comes from a result, a sentence from `web/locales/en.json` or from `docs/`.

## How to add things

### A finding (something the analysis flags)
1. `docs/issues/<id>.md`: `title:`, `summary:` (the sentence shown, with `{values}`), then *What it means*, *Likely causes*, *Check first*, *Confirm*. You can stop here and open the pull request: describing the problem and the rule is already a contribution.
2. `core/crates/core/src/findings/<id>.rs`: the check. It receives the numbers of the analysis and returns "does not apply", "clear", or the finding: its values, and where to look on a graph.
3. One line in `DETECTORS`, in `findings/mod.rs`.
4. A test with a signal that has the problem, and one that does not.

Steps 2 to 4 need Rust; a maintainer can write them from a good step 1 and a recording.

### A value in a result
1. The field in `core/crates/core/src/analyses/<test>.rs`.
2. `cargo test` tells you to replace `tests/references/schema.json`. A new field is free; removing one or changing its meaning increases the schema of this test in `SCHEMAS`, in `analyses/mod.rs`.

### A limit (a number that decides something)
One line in `core/crates/core/src/limits.rs`: its reason, its name, its value, its unit, and `guess` when no host gives it and it was not measured on several printers. The code uses the constant, and the page receives the list for its help.

### A word or an advice that depends on settings
1. A function in `core/crates/core/src/decisions/`. It takes parts of the stored results, under the same names, and numbers; it returns numbers and identifiers.
2. Its function in `core/crates/wasm/src/lib.rs`, and its types in `types.d.ts` beside it.
3. A test with a known answer in `tests/decisions.rs`, and a line in `crates/wasm/tests/page.mjs`, which uses the built module as the page does.

### A sentence of the page
Edit `web/locales/en.json`. A sentence is short and calm; an error has two of them, what happened (`error.<code>.what`) and what to do (`error.<code>.do`). The explanation of a test or of a finding is its page in `docs/tests/` or `docs/issues/`: the page shows it beside the graph.

### A graph
1. `web/graphs/plates/<name>.js`: a plate, `{id, axis, draw(context, box, result, options)}`. It draws with the functions of `plot.js`, takes its colours from `options.palette`, and returns the part of its horizontal axis that it shows. It must accept a result without the fields that came after the first version 8.
2. Its line in the file of its test, in `web/measurements/`: as the main graph, or in the drawer.
3. A number that only chooses a drawing goes to `web/graphs/drawing.js`. A number that could change a word does not belong to the page: see "A limit".
4. A line in `web/tests/plates.test.mjs`, and a step of the `graphs` journey.

### A value beside a graph, or in its table
`facts` and `tables` of the file of the test, in `web/measurements/`. They only format the fields of the result.

### A shaper that a new host version adds or changes
1. `core/crates/core/src/shapers/<host>.rs`: add the row, or a new set when existing shapers changed.
2. `python3 tools/references.py <host> <host folder>` makes the references again from the real host code. Commit them.

A weekly check compares with the main branch of both hosts.

### A new type of test
1. Its analysis: a file in `core/crates/core/src/analyses/` with its parameters, its data and `compute`, then one variant in both enums of `analyses/mod.rs`. The compiler names every place that must know it.
2. Its moves: a file in `core/crates/runner/src/moves/` with its `Parameters`, `propose` (every value chosen from the config, with the reason of each) and `plan` (the moves, as segments: a constant acceleration for some time, along one line). Then one variant in `Test` of `moves/mod.rs`. You write no G-code: `gcode.rs` writes the lines, and `envelope.rs` checks them.
3. A case in `tests/host/test_moves.py`, which runs the lines in the real planner of both hosts, and one in `core/crates/runner/tests/run.rs`, which runs the test against a fake host.
4. Its place in the page: a file in `web/measurements/` with its graphs, its slot in `web/printer/source.js`, its names in `web/locales/en.json`, and its page `docs/tests/<kind>.md`.

### A method or a behaviour of the Moonraker component
1. `moonraker_component/shaketune/`: the methods are in `__init__.py`, the files of the page in `files.py`, what starts the program in `program.py`, and what follows it in `runs.py`. The component knows no test: what a test is belongs to the program.
2. A test in `tests/component/`, which runs in the real Moonraker. `fake_program.py` plays the program: give it what your case needs.
3. Its line in section 4 of `ARCHITECTURE.md`, which is what the page relies on.

Read the code of Moonraker 0.9.0 and of its main branch before you use one of its functions: the component must work with both.

### A change of what moves a printer
Say in the pull request what you could not try on a printer. The checks prove that the lines stay inside the machine and that the planners of the hosts make the expected moves; they do not reproduce real timing, and the maintainer tries every such change on a printer before a release.

## Tests

| Where | What | Time |
|---|---|---|
| `core/` | Known answers, equality with version 7.1, format of the results, cut and hostile files, the ringing against the prototype of the page | 2 minutes |
| `core/crates/runner/` | Each rule of the check of the lines with lines that break it; every movement with random and hostile values; a test from start to end against a fake host: refusals, stop, errors, restore | 1 minute |
| `core/crates/wasm/tests/page.mjs` | The built WebAssembly module used as the page does, in Node.js. `tools/dist.py` runs it | seconds |
| `web/tests/` | The page without a browser: types, layers, sentences, vendored files, the printer sources against a Moonraker in memory, the signs, every plate on a canvas that records its words. Needs `python3 tools/dist.py --wasm` for the tests that call the core | seconds |
| `web/tests/journeys/` | What users do, in a real Chromium with real presses, at two sizes: the demonstration, dropped files, and a Moonraker that plays the events of real tests | 1 minute |
| `tests/host/` | The moves of every test in the real planners of Klipper and Kalico, no hardware. Needs `cargo build --release -p shaketune-cli` | seconds |
| `tests/tools/` | The scripts of `tools/` | seconds |
| `tests/component/` | The component in the real Moonraker: the files of the page and what is never sent; a test started, stopped, killed, flooding; Moonraker stopped, restarted and killed during a test; a program that is not the released one | 2 minutes |
| `tests/installer/` | Every way forward and back on a complete printer in a temporary home; a failure and a kill at each step | 2 minutes |

### The page

```bash
python3 tools/dist.py --wasm       # the core for the page, in dist/wasm
python3 tools/serve_page.py        # then open http://127.0.0.1:8137/server/shaketune/#demo=voron
cd web && npm ci && npm run check && npm run journeys
```

- No printer is needed. `#demo=voron` after the address shows the results of a real printer, `#demo=empty` a printer where nothing is measured, and a `.stdata` recording or a `.json` result can be dropped on the page.
- The page has no build: edit a file and reload. `npm ci` only installs TypeScript, which checks the types written in comments.
- The journeys need no package either: `web/tests/journeys/browser.mjs` drives the Chromium of the machine through its debugging port (set `CHROMIUM` to use another program), and `printer.mjs` is the printer. `npm run journeys -- graphs --sizes=all --shots=/tmp/shots` runs one journey at the six sizes and keeps a picture of each step: look at them after a change of a screen.
- The results of the demonstration, in `web/printer/demo/`, are recordings of one real printer analyzed with `shaketune analyze '{"kind": "<test>"}' recording.stdata <slot>.json`. `proposals.json` and the events of `web/tests/fixtures/` come from the program run against the fake host of its tests. Make them again when the core changes what it writes; they hold no name and no path of a person.
- A vendored file is replaced by the one that its authors publish, with its new version and SHA-256 in `web/vendor/vendor.json`; say in the pull request where it comes from.

### Host tests

They need a dedicated checkout of the host, because the setup script writes into it, and a Python environment with the requirements of the host:

```bash
git clone https://github.com/Klipper3d/klipper /tmp/klipper
pip install -r /tmp/klipper/scripts/klippy-requirements.txt pytest
tests/host/setup_host.sh /tmp/klipper
SHAKETUNE_HOST_DIR=/tmp/klipper pytest tests/host
```

The `run_gcode` fixture runs G-code lines in the host and returns the moves that its planner made. These tests do not reproduce real timing.

### Component tests

They run in the real Moonraker, which is started in a temporary folder with its own port: your own Moonraker is never used. They need a checkout of Moonraker, and a Python that has its requirements:

```bash
git clone https://github.com/Arksine/moonraker /tmp/moonraker
pip install -r /tmp/moonraker/scripts/moonraker-requirements.txt pytest
SHAKETUNE_MOONRAKER_DIR=/tmp/moonraker pytest tests/component
```

Each test builds the folder of a release around the component: a page, built files, and `fake_program.py` in the place of the program. The test gives it what to play in the `test` of `start`: a number of frames, a stop that it ignores, its own death. `test_real_program.py` uses the real program when `SHAKETUNE_PROGRAM` gives its path, after `cargo build --release -p shaketune-cli` in `core/`; no host answers there, so it only proves that the program reads what the component gives it.

The checks run them with Moonraker 0.9.0, with 0.9.3 on Python 3.8, and with the main branch.

### Installer tests

`pytest tests/installer` needs nothing but git. Each test builds a printer in a temporary home folder: the files of Klipper, Moonraker and version 7, real git repositories with the real component, and a stand-in that answers as Moonraker and the host do. Your own home folder is never used, and no test uses the network.

- `screens/` has what the installer shows in each case. When you change a text, run `pytest tests/installer --write-screens` and read the difference as a user would.
- A step fails, or the installer is killed, at each point of an installation; the home folder must then be equal, file by file, to the one before.
- `test_moonraker.py` runs with the real Moonraker when you give its checkout, from a Python that has its requirements:

```bash
git clone https://github.com/Arksine/moonraker /tmp/moonraker
pip install -r /tmp/moonraker/scripts/moonraker-requirements.txt pytest
SHAKETUNE_MOONRAKER_DIR=/tmp/moonraker pytest tests/installer/test_moonraker.py
```

Never try the installer on your own printer's home folder by hand while you change it. On a real printer, the maintainer tries it before a release.

### References of the core

The references are the results of the Python code of version 7.1. This code is no longer on this branch: the tools take it from the history of the repository, and need its packages.

```bash
pip install -r <(python3 tools/v7.py)
python3 tools/references.py klipper /tmp/klipper     # makes the references again
python3 tools/compare.py klipper /tmp/klipper recording.stdata    # version 7.1 and the program, side by side
```

The references change only in a pull request whose title says so.

## Pull requests

- One subject per pull request. A change of behaviour comes with its test and its documentation.
- A pull request is finished when it is merged: nothing is merged to be cleaned later.
- Before a merge, a maintainer tries the branch on a real printer: the "Trial build" workflow gives it the built files, on the branch `try/<branch>`. Texts and documentation can be merged from the checks alone.
- Commit messages: one summary line, and a short paragraph if the change needs context.
- `dist/` is made by the release: never commit into it.
- A change to the analysis needs a recording that shows the problem: attach the `.stdata` file.

## Documents we keep, and the ones we do not

Kept: `README.md` and `docs/` (users), `ARCHITECTURE.md`, `CONTRIBUTING.md`, `AGENTS.md` (rules and commands), `core/FORMAT.md` (recordings).
Not kept: design notes of one feature, meeting notes, diagrams of the code. The code, its tests and the pull request say it.
