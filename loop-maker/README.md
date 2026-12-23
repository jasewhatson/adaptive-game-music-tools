# Music Loop Maker

A small Python app that turns a WAV bounced from any DAW (Logic Pro, Ableton Live, FL Studio, Reaper and so on) into a bar-exact, seamlessly repeating loop, with an optional reverb that carries the end of the section over into the start.

![Original Loop Maker window](loopmaker.png)

## The problem it solves

If you cut 8 bars out of a song and repeat them, the join usually gives itself away:

- the reverb and release tails stop dead at the cut,
- the jump in the waveform clicks,
- the last bar doesn't lead anywhere, so the restart sounds abrupt.

The app cuts the section to an exact length from tempo and bar count, carries the tail across the join, and lets you audition the result on repeat before saving it.

## Run the GUI

Follow the [repository setup guide](../README.md) to create the shared virtual environment with Python and Tkinter.

### Start the app

From the repository root on macOS and Linux:

```bash
source .venv/bin/activate
python loop-maker/music_loop_maker.py
```

Windows:

```powershell
.venv\Scripts\python loop-maker\music_loop_maker.py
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
4. Adjust the mix and EQ sliders while it plays.
5. Click **Save Mixed Loop…** to write a 24-bit WAV.

Changes to the text fields need **Build / Preview** again (or press Enter in a field). The window shows when settings are waiting to be applied. Mix and EQ sliders apply while playback continues. Hover over any control or diagram for its tooltip, including the disabled bounced-tail control.

| Setting | Meaning | Default |
|---|---|---|
| Tempo BPM, Bars, Beats/bar | Define the loop length | 80, 8, 4 |
| Start sec | Where the section begins in the file | 0 |
| Logic tail bars | Length of the bounced audio that fades out over the intro (0 turns it off) | 0 |
| Original fade-in bars | Independent fade-in duration for the original audio (0 keeps only the short seam fade) | 0 |
| Reverb build bars | How much of the end feeds the reverb | 2 |
| Intro bridge bars | How long the reverb carries into the start | 6 |
| Reverb wet (0–1) | Amount of generated reverb | 1 |
| Decay (0–4) | Reverb length | 4 |
| Low cut / High cut | Live logarithmic frequency sliders for the generated reverb. Each filter has a 12 dB/octave stopband slope and is approximately −3 dB at its cutoff. High cut must stay above low cut. | 2000 / 5000 Hz |
| Original audio mix | 0–100% | **0%** |
| Reverb mix | 0–800% | 400% |
| Bounced audio tail | Level of the extra audio after the section. Enabled after building with Logic tail bars above 0. | 100% |

**Raise Original audio mix before saving a normal loop.** At 0% the file holds only the reverb and any bounced tail.

To audition the bounced tail by itself, set Original audio mix and Reverb mix to 0%, build with Logic tail bars above 0, and play from bar 1. The slider reaches its selected level within the first 10 ms to preserve a smooth loop join.

To hear the effect of High cut, set Original audio mix and Bounced audio tail to 0%, lower the Low cut to 20 Hz, and compare High cut at 1000 Hz and 10000 Hz while the loop plays. The reverb already has some treble damping, so the difference between higher cutoffs can be subtle.

### Waveforms and spectrum

- Green shows the original audio, blue shows the bounced tail, and purple shows the generated reverb. Each waveform reflects its mix gain and any final peak protection. The peak in dBFS and vertical zoom factor appear above each lane.
- The amber line over the purple waveform shows the filtered stereo reverb spectrum at the playback cursor. The bottom axis shows logarithmic frequency in Hz, the right axis shows dBFS, and the dashed LC and HC lines mark the selected cutoffs.
- Click any waveform at a bar marker to seek to that bar. During playback the spectrum and cursors refresh approximately 20 times per second. With playback stopped, the spectrum reflects the current cursor position and EQ.
- EQ adjustments reuse the cached reverb and apply a short audio crossfade when the filtered result is ready. Save Mixed Loop includes the latest selected EQ even if an update is still processing.

## Command line

```bash
python loop-maker/music_loop_maker.py input.wav loop.wav --bpm 80 --bars 8 \
    --crossfade-bars 1 --original-fade-in-bars 0 --reverb-layer-gain 2
```

The command-line defaults differ from the window: tail 1 bar, low cut 20 Hz, high cut 20000 Hz, original 1.0, reverb 4.0. Run `python loop-maker/music_loop_maker.py --help` for all options.

## How the loop join works

**With a bounced tail** (tail bars above 0), the audio after the section is laid over the intro and fades out on a cosine curve. Its level is gently adjusted to suit the intro (at most ±25%; `--no-level-match` turns this off).

**Original fade-in bars** sets the duration of the original track's independent sine-shaped fade-in. It defaults to 0, so even a long bounced tail is accompanied by a full-volume original after the short seam fade. Set the original fade-in and Logic tail bars to the same positive duration to create an equal-power crossfade.

**With tail bars at 0**, a short seam crossfade removes the click. If the file ends exactly where the section does, the default seam fades are 5 ms at each end. Starting playback or seeking also uses a separate 10 ms de-click fade.

## The reverb algorithm

The reverb is a feedback delay network, rendered to an impulse response and applied by FFT convolution.

1. **Send.** Only the last *build* bars feed the reverb. The level rises on a sine-squared curve and is released over the final 50 ms (less for very short builds).
2. **Echo network.** Eight delay lines, about 34–106 ms long, feed back into each other through an 8×8 Hadamard matrix. This mixes every echo into all the lines, so the echoes multiply quickly.
3. **Decay.** Each line's feedback gain is `10^(-3 × delay / (sample_rate × RT60))`, so all lines fade at the same rate. RT60 (the time to drop by 60 dB) is the larger of `0.5 + 1.5 × decay` seconds and the intro bridge length.
4. **Damping.** A 3-point average (¼, ½, ¼) in the feedback path removes a little more treble on each pass. No random noise is used.
5. **Stereo.** Two different sign patterns across the delay lines give the left and right outputs, with a little crossfeed from the input (0.22).
6. **Tone.** The low and high cuts use zero-phase second-order Butterworth magnitude responses with 12 dB/octave stopband slopes, plus a fixed gentle treble rolloff from about 4.5 kHz. The GUI caches the reverb spectrum, so adjusting the cuts does not rerun the echo network.
7. **Wrap-around.** Reverb during the build stays at the end of the loop. What rings on past the end is added to the start and faded out over the *bridge* bars. This is why the reverb continues across the join.

## Limitations

- The reverb echoes whatever is in the last bars, so sharp drum hits can be heard repeating.
- A high low cut, such as 2000 Hz, makes the reverb thin and quiet.
- The mix is turned down automatically if it would clip, so raising one slider can lower the overall level.
- Input is expected to be a WAV file at a steady tempo.
