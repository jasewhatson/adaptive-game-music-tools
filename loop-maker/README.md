# Music Loop Maker

A small Python app that turns a WAV bounced from any DAW (Logic Pro, Ableton Live, FL Studio, Reaper and so on) into a bar-exact, seamlessly repeating loop, with an optional reverb that carries the end of the section over into the start.

![Loop maker window](loopmarker.png)

## The problem it solves

If you cut 8 bars out of a song and repeat them, the join usually gives itself away:

- the reverb and release tails stop dead at the cut,
- the jump in the waveform clicks,
- the last bar doesn't lead anywhere, so the restart sounds abrupt.

The app cuts the section to an exact length from tempo and bar count, carries the tail across the join, and lets you audition the result on repeat before saving it.

## Run the GUI

You need Python 3 with Tkinter. Open a terminal in the folder that holds `loop_maker.py`.

### First-time setup

**macOS (Homebrew)**

```bash
brew install python python-tk
python3 -m venv .venv
source .venv/bin/activate
pip install numpy soundfile sounddevice
```

**Windows (PowerShell, with Python from python.org)**

```powershell
py -m venv .venv
.venv\Scripts\python -m pip install numpy soundfile sounddevice
```

**Linux (Debian or Ubuntu)**

```bash
sudo apt install python3-venv python3-tk libportaudio2
python3 -m venv .venv
source .venv/bin/activate
pip install numpy soundfile sounddevice
```

### Start the app

macOS and Linux:

```bash
source .venv/bin/activate
python3 loop_maker.py
```

Windows:

```powershell
.venv\Scripts\python loop_maker.py
```

Run it with **no arguments** to open the window.

## Preparing the audio (any DAW)

1. Set the export range to start at the top of your section.
2. If you want to use the bounced tail, end the export after the section, for example 1 bar later. Make sure no new notes or clips play in that extra bar, so it holds only the ring-out. Then set **Logic tail bars** in the app to match; it defaults to 0.
3. Export a stereo WAV (24-bit is a good choice), with normalisation off.
4. Note the project tempo and time signature.

**Logic Pro example:** choose **File > Bounce > Project or Section**, set **Start** and **End** as above, pick **PCM** and **WAVE**, and set **Normalize** to **Off**. For 8 bars starting at bar 1 with a 1-bar tail, the end is bar 10.

In other DAWs, use the export or render command with the same range and format.

The file must be at least this long:

```
start offset + section + tail
```

At 80 BPM in 4/4, one bar is 3 s, so 8 bars with a 1-bar tail needs at least 27 s. Mono is converted to stereo, and only the first two channels of larger files are used. The sample rate is kept.

The window says "Logic" in places (**Open Logic Bounce…**, **Logic tail bars**). These work with a bounce from any DAW.

## Using the window

1. Click **Open Logic Bounce…**
2. Set the tempo, bars and reverb settings.
3. Click **Build / Preview**, then **Play**. Click any bar to jump to it.
4. Adjust the mix sliders while it plays.
5. Click **Save Mixed Loop…** to write a 24-bit WAV.

Changes to the text fields need **Build / Preview** again. The sliders apply immediately.

| Setting | Meaning | Default |
|---|---|---|
| Tempo BPM, Bars, Beats/bar | Define the loop length | 80, 8, 4 |
| Start sec | Where the section begins in the file | 0 |
| Logic tail bars | Length of the bounced-tail crossfade (0 turns it off) | 0 |
| Reverb build bars | How much of the end feeds the reverb | 2 |
| Intro bridge bars | How long the reverb carries into the start | 6 |
| Reverb wet (0–1) | Amount of generated reverb | 1 |
| Decay (0–4) | Reverb length | 4 |
| Low cut / High cut Hz | Tone of the generated reverb only | 2000 / 5000 |
| Original audio mix | 0–100% | **0%** |
| Reverb mix | 0–800% | 400% |
| Bounced audio tail | 0–100% | 100% |

**Raise Original audio mix before saving a normal loop.** At 0% the file holds only the reverb and any bounced tail.

The reverb graph is zoomed to fill its height. Check the "zoomed ×" figure before judging loudness from it.

## Command line

```bash
python3 loop_maker.py input.wav loop.wav --bpm 80 --bars 8 \
    --crossfade-bars 1 --reverb-layer-gain 2
```

The command-line defaults differ from the window: tail 1 bar, low cut 20 Hz, high cut 20000 Hz, original 1.0, reverb 4.0. Run `python3 loop_maker.py --help` for all options.

## How the loop join works

**With a bounced tail** (tail bars above 0), the audio after the section is laid over the intro. The tail fades out on a cosine curve while the intro fades in on a sine curve (an equal-power crossfade). The tail's level is gently adjusted to suit the intro (at most ±25%; `--no-level-match` turns this off).

**With tail bars at 0**, a 10 ms crossfade removes the click without an audible fade. If the file ends exactly where the section does, both edges are faded over 5 ms instead.

## The reverb algorithm

The reverb is a feedback delay network, rendered to an impulse response and applied by FFT convolution.

1. **Send.** Only the last *build* bars feed the reverb. The level rises on a sine-squared curve and is released over the final 50 ms (less for very short builds).
2. **Echo network.** Eight delay lines, about 34–106 ms long, feed back into each other through an 8×8 Hadamard matrix. This mixes every echo into all the lines, so the echoes multiply quickly.
3. **Decay.** Each line's feedback gain is `10^(-3 × delay / (sample_rate × RT60))`, so all lines fade at the same rate. RT60 (the time to drop by 60 dB) is the larger of `0.5 + 1.5 × decay` seconds and the intro bridge length.
4. **Damping.** A 3-point average (¼, ½, ¼) in the feedback path removes a little more treble on each pass. No random noise is used.
5. **Stereo.** Two different sign patterns across the delay lines give the left and right outputs, with a little crossfeed from the input (0.22).
6. **Tone.** Your low and high cuts are applied offline without phase shift, plus a fixed gentle treble rolloff from about 4.5 kHz.
7. **Wrap-around.** Reverb during the build stays at the end of the loop. What rings on past the end is added to the start and faded out over the *bridge* bars. This is why the reverb continues across the join.

## Limitations

- The reverb echoes whatever is in the last bars, so sharp drum hits can be heard repeating.
- A high low cut, such as 2000 Hz, makes the reverb thin and quiet.
- The mix is turned down automatically if it would clip, so raising one slider can lower the overall level.
- Input is expected to be a WAV file at a steady tempo.