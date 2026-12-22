# Adaptive Game Music Tools

Two Python tools for preparing and arranging adaptive game music.

- **Music Loop Maker** (`loop-maker/`) creates seamless, bar-exact WAV loops with optional reverb and tail crossfades. See the [Loop Maker guide](loop-maker/README.md) for audio preparation and workflow details.
- **Adaptive Music Arranger** (`arranger/`) arranges WAV sections, previews transitions and renders music arrangements.

## Setup

Both applications share a single virtual environment at the repository root. You need Python 3.10 or newer with Tkinter and audio playback support.

Run the following commands from the repository root.

### macOS (Homebrew)

```bash
brew install python@3.12 python-tk@3.12
"$(brew --prefix python@3.12)/bin/python3.12" -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Use the Homebrew interpreter explicitly because macOS can resolve `python3` to the Xcode-provided Python, whose Tkinter may crash when opening a window. If you already created `.venv` with Xcode Python, deactivate it, rename it to `.venv-xcode-backup`, and repeat the setup above.

To check Tkinter, run `python -m tkinter` in the activated environment. A small test window should appear.

### Windows (PowerShell)

Install Python from [python.org](https://www.python.org/downloads/) with Tcl/Tk support included.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, use `.\.venv\Scripts\python.exe` in place of `python` in the commands below, including the installation command.

### Linux (Debian or Ubuntu)

```bash
sudo apt install python3 python3-venv python3-tk libportaudio2 libsndfile1
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run the applications

Activate the virtual environment as shown above whenever you open a new terminal. From the repository root, run either application.

```bash
python loop-maker/music_loop_maker.py
```

```bash
python arranger/music_arranger.py
```

The Loop Maker also supports a command-line workflow. Run the following for all available options.

```bash
python loop-maker/music_loop_maker.py --help
```

Run `deactivate` when you are finished using the virtual environment.
