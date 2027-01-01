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
| The installer, which also brings a printer back to version 7 | Here, in `install.py`. It has nothing to install before the first release |

## Installation (coming)

**This does not work yet:** version 8 has no release, so the line below finds nothing to download. It is written here so that it can be reviewed. Use version 7 until then.

Connect to the printer with SSH, as the user that runs Klipper, and paste this line:

```bash
wget -qO- https://raw.githubusercontent.com/Frix-x/klippain-shaketune/stable/install.py | python3 -
```

The installer first only looks. It shows what it found, then each thing that it will do: the folder that it downloads, the links that it makes, the lines of `moonraker.conf` that it changes, and the restarts. Then it asks one question, and changes nothing without a "y".

- It is never root and never asks for a password. Klipper and Moonraker are restarted through Moonraker.
- It refuses to start during a print.
- If something fails, or if you stop it, it puts everything back as it was. After a power cut, run it again: it finishes putting things back first.
- Running it again is always safe. When everything is right it says so, and does nothing.

### If you have version 7

Your `printer.cfg` is not changed, and the folder of version 7 (`~/klippain_shaketune`) is not touched: version 8 goes into its own folder, `~/shaketune`. The console commands of version 7 no longer exist in version 8; the installer lists the macros of your configuration that call them.

Klipper refuses to start when nothing answers to a section of its configuration. So the installer puts, in the place of the module of version 7, a module that does nothing but accept your `[shaketune]` section and tell you, in the console and in the warnings of Mainsail and Fluidd, that you can remove it.

To come back to version 7, at any time:

```bash
python3 ~/shaketune/install.py --back-to-v7
```

### Options

They go at the end of the line, after `python3 -`, or after `python3 ~/shaketune/install.py`.

| Option | What it does |
|---|---|
| `--dry-run` | Shows what would be done, and stops |
| `--yes` | Does not ask the question. Needed when there is no terminal |
| `--beta` | Follows the versions that are being tested |
| `--branch <name>` | Follows another branch, to try a change before it is merged |
| `--remove` | Removes version 8 |
| `--back-to-v7` | Removes version 8 and brings version 7 back |
| `~/printer_2_data` | The data folder of the printer, when the machine has several. One run for each printer |

### How the file is fetched, and what is checked

- The line downloads one file, `install.py`, from the `stable` branch of this repository, over HTTPS. This branch only changes when a maintainer merges a release.
- A download that is cut in the middle does nothing: Python reads the whole file before it runs it, and the file only starts its work on its last line.
- To read the file before running it, download it with `wget https://raw.githubusercontent.com/Frix-x/klippain-shaketune/stable/install.py`, read it, then run `python3 install.py`.
- The installer then downloads the same branch with git, into a folder beside the final one. It compares every built file with its SHA-256 in `dist/manifest.json`, and starts the program once. Only after that does the first thing change on the printer.
- At the end it checks that Klipper is ready, that Moonraker loaded the new version, that the page answers, and that a new look at the machine finds nothing left to do. If not, it puts everything back.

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
