# Shake&Tune

Shake&Tune measures the vibrations of a 3D printer that runs [Klipper](https://github.com/Klipper3d/klipper) or [Kalico](https://github.com/KalicoCrew/kalico). It moves the toolhead, records an accelerometer, and helps to find mechanical problems and to set the input shaper.

![logo banner](./docs/banner.png)

## This branch is version 8, in development

**Version 8 cannot be installed yet.** The version to use today is version 7: its code, its documentation and its installation line are on the [`main` branch](https://github.com/Frix-x/klippain-shaketune/tree/main).

Version 8 is a new design:

- Nothing of Shake&Tune runs inside Klipper. A program drives the printer from outside, with plain G-code.
- Every test is started from a web page, which draws the results. There are no console commands and no images.
- The analysis is written in Rust. The same code runs on the printer and in the browser.

| Part | State |
|---|---|
| The analysis of the five tests, with the same results as version 7.1 | Here, in `core/` |
| The program `shaketune`, which analyzes a recording | Here |
| The analysis for the browser (WebAssembly) | Here |
| The tests on the printer, run by the program | Coming |
| The web page, and the Moonraker component that serves it | Coming |
| The installer, which also brings a printer back to version 7 | Coming |

## Try the analysis

With [Rust](https://rustup.rs) installed, a recording (`.stdata` file) of version 5, 6 or 7 can be analyzed:

```bash
cd core
cargo run --release -p shaketune-cli -- analyze '{"kind": "input_shaper"}' recording.stdata result.json
```

The result is a JSON file of numbers. Nothing draws it yet.

## Documents

- [ARCHITECTURE.md](./ARCHITECTURE.md): how version 8 is built.
- [CONTRIBUTING.md](./CONTRIBUTING.md): how to change it.
- [core/FORMAT.md](./core/FORMAT.md): the format of the recordings.
- [docs/](./docs/is_tuning_generalities.md): what users read. Only the pages that are true for version 8 are here; the others are on `main`.

Shake&Tune is free software, under the [GNU General Public License, version 3](./LICENSE).
