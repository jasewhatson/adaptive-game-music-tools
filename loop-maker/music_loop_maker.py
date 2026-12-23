#!/usr/bin/env python3
"""Bar-exact loop maker with a Logic-tail crossfade and optional extra reverb.

Run with no arguments for the Tkinter audition UI. The original command-line
workflow is also available; see ``--help``. Logic tail bars controls the
baked tail, and Original fade-in bars independently controls the intro
fade (a short seam fade remains to prevent a click).

Requires: pip install numpy soundfile sounddevice
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
from pathlib import Path
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
import soundfile as sf

try:
    import sounddevice as sd
except ImportError:
    sd = None


def _echo_network_ir(frames: int, sample_rate: int, rt60: float) -> np.ndarray:
    """Stereo impulse response from eight cross-fed delay lines (no noise)."""
    delays = np.array([1499, 1889, 2381, 2999, 3299, 3761, 4217, 4663])
    delays = np.maximum(8, np.round(delays * sample_rate / 44100.0).astype(int))
    hadamard = np.array([[1.0]])
    for _ in range(3):
        hadamard = np.block([[hadamard, hadamard], [hadamard, -hadamard]])
    hadamard /= math.sqrt(8.0)
    gains = 10.0 ** (-3.0 * delays / (sample_rate * rt60))
    lines = np.zeros((frames, 8))
    lines[0] = 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, -1.0, -1.0
    echoes = np.zeros((frames, 8))
    # A block shorter than the shortest delay only reads finished samples.
    block = int(delays.min()) - 2
    for start in range(0, frames, block):
        end = min(frames, start + block)
        for k, delay in enumerate(delays):
            at = np.arange(start, end) - delay
            # The 3-point average damps highs a little more on every pass.
            for offset, weight in ((1, 0.25), (0, 0.5), (-1, 0.25)):
                index = at + offset
                valid = index >= 0
                echoes[start:end, k][valid] += weight * lines[index[valid], k]
        lines[start:end] += (echoes[start:end] * gains) @ hadamard
    left = np.array([1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0])
    right = np.array([1.0, -1.0, 1.0, -1.0, -1.0, 1.0, -1.0, 1.0])
    return echoes @ np.stack([left, right], axis=1)


def _reverb_spectrum(send: np.ndarray, sample_rate: int, decay: float,
                     bridge_seconds: float) -> np.ndarray:
    """Stereo reverb via FFT convolution with an echo-network IR."""
    # Keep an IR alive across the chosen intro bridge, even when the bridge
    # exceeds the decay slider's nominal room size.
    duration = max(0.35 + 3.65 * float(np.clip(decay, 0.0, 4.0)),
                   max(0.0, bridge_seconds) * 1.2)
    ir_frames = max(64, round(duration * sample_rate))
    rt60 = max(0.5 + 1.5 * float(np.clip(decay, 0.0, 4.0)), bridge_seconds)
    ir = _echo_network_ir(ir_frames, sample_rate, rt60)
    # Normalize total impulse energy so the wet level stays predictable
    # whatever the decay setting.
    ir_energy = float(np.sqrt(np.sum(ir * ir)))
    if ir_energy > 1e-12:
        ir *= 0.2 / ir_energy

    total = len(send) + ir_frames - 1
    fft_size = 1 << (total - 1).bit_length()
    result = np.zeros((len(send), 2), dtype=np.float64)
    ir_fft = [np.fft.rfft(ir[:, ch], fft_size) for ch in range(2)]
    for out_ch in range(2):
        # Both channels feed a stereo room; crossfeed is intentionally subtle.
        wet_fft = np.zeros(fft_size // 2 + 1, dtype=np.complex128)
        for in_ch in range(send.shape[1]):
            weight = 1.0 if in_ch == out_ch else 0.22
            wet_fft += weight * np.fft.rfft(send[:, in_ch], fft_size) * ir_fft[out_ch]
        result[:, out_ch] = np.fft.irfft(wet_fft, fft_size)[:len(send)]
    # Offline zero-phase tone shaping for the generated reverb bus. The added
    # gentle air rolloff makes the late reflections softer;
    # the user's high-cut remains the stronger adjustable ceiling.
    freqs = np.fft.rfftfreq(len(result), 1.0 / sample_rate)
    air_rolloff = 1.0 / np.sqrt(1.0 + (freqs / 4500.0) ** 2)
    return np.fft.rfft(result, axis=0) * air_rolloff[:, None]


def _eq_response(freqs, low, high):
    hp = 1.0 / np.sqrt(1.0 + (low / np.maximum(freqs, 1.0)) ** 4)
    lp = 1.0 / np.sqrt(1.0 + (freqs / high) ** 4)
    return hp * lp


def _spectrum_db(audio, sample_rate, position, window, upper, points):
    indices = (position - len(window) // 2 + np.arange(len(window))) % len(audio)
    windowed = audio[indices] * window[:, None]
    amplitudes = 2 * np.abs(np.fft.rfft(windowed, axis=0)) / window.sum()
    amplitude = np.sqrt(np.mean(amplitudes ** 2, axis=1))
    freqs = np.fft.rfftfreq(len(window), 1 / sample_rate)
    display_freqs = np.geomspace(20, upper, points)
    # Interpolate sparse low bins, but retain narrow high-frequency peaks
    # when several FFT bins fall inside a single logarithmic display pixel.
    display = np.interp(display_freqs, freqs, amplitude)
    valid = (freqs >= 20) & (freqs <= upper)
    bins = np.rint(np.log(freqs[valid] / 20) / math.log(upper / 20) * (points - 1)).astype(int)
    np.maximum.at(display, bins, amplitude[valid])
    return 20 * np.log10(np.maximum(display, 1e-5))


@dataclass
class ReverbEQ:
    spectrum: np.ndarray
    sample_rate: int
    section_frames: int
    ramp_frames: int
    bridge_frames: int
    wet: float

    def render(self, low, high):
        length = self.section_frames + self.bridge_frames
        freqs = np.fft.rfftfreq(length, 1.0 / self.sample_rate)
        response = _eq_response(freqs, low, high)
        audio = np.fft.irfft(self.spectrum * response[:, None], n=length, axis=0)
        reverb = np.zeros((self.section_frames, 2), dtype=np.float64)
        reverb[-self.ramp_frames:] += audio[self.section_frames - self.ramp_frames:self.section_frames] * self.wet
        bridge_gain = np.cos(np.linspace(0.0, math.pi / 2.0, self.bridge_frames)) ** 2
        reverb[:self.bridge_frames] += audio[self.section_frames:] * (self.wet * bridge_gain)[:, None]
        return reverb


def make_tracks(source: np.ndarray, sample_rate: int, bpm: float, bars: float,
              beats_per_bar: int = 4, start_seconds: float = 0.0,
              crossfade_bars: float = 1.0, preserve_level: bool = True,
              extra_reverb_wet: float = 1.0,
              extra_reverb_decay: float = 4.0,
              extra_reverb_ramp_bars: float = 2.0,
              extra_reverb_bridge_bars: float = 6.0,
              original_layer_gain: float = 1.0,
              reverb_layer_gain: float = 4.0,
              reverb_low_cut_hz: float = 20.0,
              reverb_high_cut_hz: float = 20000.0, *,
              original_fade_in_bars: float = 0.0,
              eq_cache: list[ReverbEQ] | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float | int]]:
    """Render separate source and transition-reverb tracks."""
    if bpm <= 0 or bars <= 0 or beats_per_bar <= 0:
        raise ValueError("BPM, bars, and beats per bar must be positive")
    if start_seconds < 0 or crossfade_bars < 0:
        raise ValueError("Start and crossfade bars must be nonnegative")
    if not math.isfinite(original_fade_in_bars) or not 0 <= original_fade_in_bars <= bars:
        raise ValueError("Original fade-in bars must be between 0 and the section length")
    if not 0 <= extra_reverb_wet <= 1 or not 0 <= extra_reverb_decay <= 4:
        raise ValueError("Extra reverb wet must be 0–1 and decay must be 0–4")
    if (reverb_low_cut_hz < 20 or reverb_low_cut_hz >= sample_rate * 0.45
            or reverb_high_cut_hz <= reverb_low_cut_hz or reverb_high_cut_hz >= sample_rate * 0.5):
        raise ValueError("Reverb high cut must be above the low cut, and low cut must be at least 20 Hz")
    if not 0 <= original_layer_gain <= 1:
        raise ValueError("Original layer level must be between 0 and 1")
    if not 0 <= reverb_layer_gain <= 8:
        raise ValueError("Reverb layer mix must be between 0 and 8 (0–800%)")
    if source.ndim == 1:
        source = np.repeat(source[:, None], 2, axis=1)
    elif source.shape[1] == 1:
        source = np.repeat(source, 2, axis=1)
    elif source.shape[1] > 2:
        source = source[:, :2]

    spb = beats_per_bar * 60.0 / bpm
    section_frames = round(bars * spb * sample_rate)
    fade_frames = round(crossfade_bars * spb * sample_rate)
    original_fade_frames = round(original_fade_in_bars * spb * sample_rate)
    ramp_frames = round(extra_reverb_ramp_bars * spb * sample_rate)
    bridge_frames = round(extra_reverb_bridge_bars * spb * sample_rate)
    start_frame = round(start_seconds * sample_rate)
    if fade_frames == 1 or fade_frames >= section_frames:
        raise ValueError("Baked-tail crossfade must be 0, or at least 2 samples and shorter than the section")
    if original_fade_in_bars > 0 and original_fade_frames < 2:
        raise ValueError("Original fade-in must be 0 or at least 2 samples")
    if ramp_frames < 2 or ramp_frames >= section_frames:
        raise ValueError("Extra reverb ramp must be at least 2 samples and shorter than the section")
    if bridge_frames < 2 or bridge_frames > section_frames:
        raise ValueError("Extra reverb bridge must be at least 2 samples and no longer than the section")
    if len(source) < start_frame + section_frames + fade_frames:
        available = max(0, len(source) - start_frame - section_frames) / sample_rate
        raise ValueError(
            f"The bounce needs the full section plus {fade_frames / sample_rate:.2f}s of baked tail; "
            f"it contains {available:.2f}s of tail. Export a longer bounce, or shorten the section or tail."
        )

    # V1 seam: keep this baked-tail-to-intro transition as the foundation.
    original = source[start_frame:start_frame + section_frames].astype(np.float64, copy=True)
    reverb = np.zeros_like(original)
    baked_transition = np.zeros_like(original)
    # With 0 tail bars, still crossfade 10 ms of the audio that follows the
    # section into the intro: too short to hear as a fade, but removes the click.
    blend_frames = fade_frames or min(round(0.01 * sample_rate),
                                      max(0, len(source) - start_frame - section_frames))
    if blend_frames >= 2:
        baked_tail = source[start_frame + section_frames:start_frame + section_frames + blend_frames].astype(np.float64)
        intro = original[:blend_frames]
        phase = np.linspace(0.0, math.pi / 2.0, blend_frames, endpoint=True)
        baked_wet = baked_tail * np.cos(phase)[:, None]
        if preserve_level and fade_frames:
            target_rms = float(np.sqrt(np.mean(intro * intro)))
            wet_rms = float(np.sqrt(np.mean(baked_wet * baked_wet)))
            if target_rms > 1e-8 and wet_rms > 1e-8:
                correction = float(np.clip(target_rms / wet_rms, 0.75, 1.25))
                baked_wet *= np.linspace(1.0, correction, blend_frames)[:, None]
        # A real tail goes on the transition track. The 10 ms de-click blend
        # is part of the original, so it follows the original's mix slider.
        seam_track = baked_transition if fade_frames else original
        # The musical fade-in is independent of the tail. At zero bars,
        # retain only a short seam ramp to prevent a discontinuity.
        intro_frames = original_fade_frames or min(blend_frames, max(2, round(0.01 * sample_rate)))
        original[:intro_frames] *= np.sin(np.linspace(0.0, math.pi / 2.0, intro_frames))[:, None]
        seam_track[:blend_frames] += baked_wet
        # The tail must start at the same level the original ends on.
        baked_transition[:blend_frames] *= (
            original_layer_gain + (1.0 - original_layer_gain) * np.sin(phase) ** 2
        )[:, None]
    else:
        # Nothing exists after the section: fade both edges over 5 ms instead.
        blend_frames = 0
        edge = min(section_frames, max(2, round(0.005 * sample_rate)))
        intro_frames = original_fade_frames or edge
        if original_fade_frames:
            original[:intro_frames] *= np.sin(np.linspace(0.0, math.pi / 2.0, intro_frames))[:, None]
        else:
            original[:edge] *= np.linspace(0.0, 1.0, edge)[:, None]
        original[-edge:] *= np.linspace(1.0, 0.0, edge)[:, None]

    # Optional extra reverb: send rises near the end, generated tail continues
    # over the baked seam, and a cosine-shaped bridge fades it away at the start.
    if extra_reverb_wet > 0:
        dry = source[start_frame:start_frame + section_frames].astype(np.float64, copy=False)
        send = np.zeros((section_frames + bridge_frames, dry.shape[1]), dtype=np.float64)
        send_phase = np.linspace(0.0, math.pi / 2.0, ramp_frames, endpoint=True)
        send_gain = np.sin(send_phase) ** 2
        send[section_frames - ramp_frames:section_frames] = (
            dry[section_frames - ramp_frames:section_frames] * send_gain[:, None]
        )
        # Release the send smoothly. Cutting it off at full level puts a step
        # into the reverb, and every early echo repeats it as a click.
        release = min(round(0.05 * sample_rate), ramp_frames // 2)
        release_gain = np.cos(np.linspace(0.0, math.pi / 2.0, release)) ** 2
        send[section_frames - release:section_frames] *= release_gain[:, None]
        cache = ReverbEQ(_reverb_spectrum(send, sample_rate, extra_reverb_decay,
                                         bridge_frames / sample_rate),
                         sample_rate, section_frames, ramp_frames, bridge_frames, extra_reverb_wet)
        reverb = cache.render(reverb_low_cut_hz, reverb_high_cut_hz)
        if eq_cache is not None:
            eq_cache.append(cache)

    peak = float(np.max(np.abs(original * original_layer_gain + reverb * reverb_layer_gain + baked_transition))) if original.size else 0.0
    output_gain = min(1.0, 0.999 / peak) if peak > 0 else 1.0
    original *= output_gain * original_layer_gain
    reverb *= output_gain * reverb_layer_gain
    baked_transition *= output_gain
    return original.astype(np.float32), reverb.astype(np.float32), baked_transition.astype(np.float32), {
        "sample_rate": sample_rate,
        "section_frames": section_frames,
        "fade_frames": blend_frames,
        "section_seconds": section_frames / sample_rate,
        "fade_seconds": blend_frames / sample_rate,
        "original_fade_in_seconds": original_fade_frames / sample_rate,
        "reverb_ramp_seconds": ramp_frames / sample_rate,
        "reverb_bridge_seconds": bridge_frames / sample_rate,
        "original_layer_gain": original_layer_gain,
        "reverb_layer_gain": reverb_layer_gain,
        "reverb_low_cut_hz": reverb_low_cut_hz,
        "reverb_high_cut_hz": reverb_high_cut_hz,
        "output_gain": output_gain,
    }


def make_loop(source: np.ndarray, sample_rate: int, bpm: float, bars: float,
              beats_per_bar: int = 4, start_seconds: float = 0.0,
              crossfade_bars: float = 1.0, preserve_level: bool = True,
              extra_reverb_wet: float = 1.0, extra_reverb_decay: float = 4.0,
              extra_reverb_ramp_bars: float = 2.0,
              extra_reverb_bridge_bars: float = 6.0,
              original_layer_gain: float = 1.0,
              reverb_layer_gain: float = 4.0,
              reverb_low_cut_hz: float = 20.0,
              reverb_high_cut_hz: float = 20000.0, *,
              original_fade_in_bars: float = 0.0) -> tuple[np.ndarray, dict[str, float | int]]:
    original, reverb, baked_transition, info = make_tracks(
        source, sample_rate, bpm, bars, beats_per_bar, start_seconds,
        crossfade_bars, preserve_level, extra_reverb_wet, extra_reverb_decay,
        extra_reverb_ramp_bars, extra_reverb_bridge_bars, original_layer_gain,
        reverb_layer_gain,
        reverb_low_cut_hz, reverb_high_cut_hz, original_fade_in_bars=original_fade_in_bars,
    )
    return original + reverb + baked_transition, info


class LoopMakerUI:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("Music Loop Maker — baked tail + extra reverb")
        root.geometry("900x720")
        self.input_path: Path | None = None
        self.output_path: Path | None = None
        self.audio: np.ndarray | None = None
        self.sample_rate = 0
        self.loop: np.ndarray | None = None
        self.loop_rate = 0
        self.playing = False
        self.play_started = 0.0
        self.playhead_id: int | None = None
        self.variables = {
            "bpm": tk.StringVar(value="80"), "bars": tk.StringVar(value="8"),
            "beats": tk.StringVar(value="4"), "start": tk.StringVar(value="0"),
            "baked": tk.StringVar(value="1"), "original_fade": tk.StringVar(value="0"), "ramp": tk.StringVar(value="2"),
            "bridge": tk.StringVar(value="6"), "wet": tk.StringVar(value="1"),
            "decay": tk.StringVar(value="4"), "original_gain": tk.StringVar(value="1"),
            "low_cut": tk.StringVar(value="20"), "high_cut": tk.StringVar(value="20000"),
        }
        self.status = tk.StringVar(value="Choose a Logic bounce WAV to begin.")
        self._build()

    def _build(self) -> None:
        main = ttk.Frame(self.root, padding=14)
        main.pack(fill="both", expand=True)
        top = ttk.Frame(main)
        top.pack(fill="x")
        ttk.Button(top, text="Open Logic Bounce…", command=self.open_file).pack(side="left")
        self.file_label = ttk.Label(top, text="No file selected")
        self.file_label.pack(side="left", padx=10)

        controls = ttk.LabelFrame(main, text="Loop and transition", padding=10)
        controls.pack(fill="x", pady=(12, 8))
        entries = [
            ("Tempo (BPM)", "bpm"), ("Section bars", "bars"), ("Beats / bar", "beats"),
            ("Start offset (sec)", "start"), ("Baked Logic tail blend (bars)", "baked"),
            ("Original fade-in bars", "original_fade"),
            ("Extra reverb build (bars)", "ramp"), ("Extra reverb fade at start (bars)", "bridge"),
            ("Extra reverb amount (0–1)", "wet"), ("Extra reverb decay (0–1)", "decay"),
            ("Original layer level (0–1)", "original_gain"),
        ]
        for i, (label, key) in enumerate(entries):
            row, col = divmod(i, 3)
            cell = ttk.Frame(controls)
            cell.grid(row=row, column=col, sticky="ew", padx=5, pady=4)
            ttk.Label(cell, text=label).pack(anchor="w")
            ttk.Entry(cell, textvariable=self.variables[key], width=15).pack(anchor="w")
            controls.columnconfigure(col, weight=1)

        buttons = ttk.Frame(main)
        buttons.pack(fill="x", pady=6)
        ttk.Button(buttons, text="Build / Preview", command=self.build).pack(side="left")
        ttk.Button(buttons, text="Play Loop", command=self.play).pack(side="left", padx=6)
        ttk.Button(buttons, text="Stop", command=self.stop).pack(side="left")
        ttk.Button(buttons, text="Save Loop As…", command=self.save).pack(side="right")

        self.canvas = tk.Canvas(main, height=260, background="#111923", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True, pady=(10, 6))
        ttk.Label(main, textvariable=self.status, wraplength=850).pack(anchor="w")
        self.canvas.bind("<Configure>", lambda _event: self.draw())

    def open_file(self) -> None:
        path = filedialog.askopenfilename(filetypes=[("Audio WAV", "*.wav"), ("All files", "*.*")])
        if not path:
            return
        try:
            self.audio, self.sample_rate = sf.read(path, dtype="float32", always_2d=True)
            self.input_path = Path(path)
            self.file_label.configure(text=self.input_path.name)
            self.loop = None
            self.status.set(f"Loaded {self.audio.shape[0] / self.sample_rate:.2f}s at {self.sample_rate} Hz. Set section length and build.")
            self.draw()
        except Exception as exc:
            messagebox.showerror("Could not open audio", str(exc))

    def _settings(self) -> dict:
        v = self.variables
        return {
            "bpm": float(v["bpm"].get()), "bars": float(v["bars"].get()),
            "beats_per_bar": int(v["beats"].get()), "start_seconds": float(v["start"].get()),
            "crossfade_bars": float(v["baked"].get()),
            "original_fade_in_bars": float(v["original_fade"].get()),
            "extra_reverb_ramp_bars": float(v["ramp"].get()),
            "extra_reverb_bridge_bars": float(v["bridge"].get()),
            "extra_reverb_wet": float(v["wet"].get()),
            "extra_reverb_decay": float(v["decay"].get()),
            "original_layer_gain": float(v["original_gain"].get()),
            "reverb_low_cut_hz": float(v["low_cut"].get()),
            "reverb_high_cut_hz": float(v["high_cut"].get()),
        }

    def build(self) -> None:
        if self.audio is None:
            messagebox.showinfo("Choose audio", "Open a Logic bounce WAV first.")
            return
        if self.playing:
            self.stop()
        try:
            self.loop, info = make_loop(self.audio, self.sample_rate, **self._settings())
            self.loop_rate = self.sample_rate
            self.status.set(
                f"Built {info['section_seconds']:.3f}s loop. Baked Logic tail blend: "
                f"{info['fade_seconds']:.2f}s. Extra reverb builds over "
                f"{info['reverb_ramp_seconds']:.2f}s and fades over {info['reverb_bridge_seconds']:.2f}s."
            )
            self.draw()
        except Exception as exc:
            messagebox.showerror("Could not build loop", str(exc))

    def play(self) -> None:
        if self.loop is None:
            self.build()
        if self.loop is None:
            return
        if sd is None:
            messagebox.showerror("Playback unavailable", "Install sounddevice to audition in this window: pip install sounddevice")
            return
        sd.stop()
        sd.play(self.loop, self.loop_rate, loop=True)
        self.playing = True
        self.play_started = time.monotonic()
        self.draw()
        self._move_playhead()
        self.status.set("Playing the processed loop repeatedly. Stop to end playback.")

    def stop(self) -> None:
        if sd is not None:
            sd.stop()
        self.playing = False
        if self.playhead_id is not None:
            self.canvas.itemconfigure(self.playhead_id, state="hidden")
        self.status.set("Playback stopped.")

    def _move_playhead(self) -> None:
        if not self.playing or self.loop is None or self.playhead_id is None:
            return
        duration = len(self.loop) / self.loop_rate
        fraction = ((time.monotonic() - self.play_started) % duration) / duration
        width = max(self.canvas.winfo_width(), 100)
        x = 15 + fraction * (width - 30)
        self.canvas.coords(self.playhead_id, x, 30, x, max(34, self.canvas.winfo_height() - 18))
        self.canvas.itemconfigure(self.playhead_id, state="normal")
        self.root.after(30, self._move_playhead)

    def save(self) -> None:
        if self.loop is None:
            self.build()
        if self.loop is None:
            return
        initial = (self.input_path.stem + "_loop.wav") if self.input_path else "seamless_loop.wav"
        path = filedialog.asksaveasfilename(defaultextension=".wav", initialfile=initial,
                                            filetypes=[("24-bit WAV", "*.wav")])
        if not path:
            return
        try:
            sf.write(path, self.loop, self.loop_rate, subtype="PCM_24")
            self.output_path = Path(path)
            self.status.set(f"Saved 24-bit loop: {self.output_path}")
        except Exception as exc:
            messagebox.showerror("Could not save loop", str(exc))

    def draw(self) -> None:
        if not hasattr(self, "canvas"):
            return
        c = self.canvas
        c.delete("all")
        self.playhead_id = None
        width, height = max(c.winfo_width(), 100), max(c.winfo_height(), 100)
        c.create_text(12, 12, anchor="nw", fill="#dce6f2", text="Loop waveform · shaded areas show transition processing")
        audio = self.loop if self.loop is not None else self.audio
        if audio is None or len(audio) == 0:
            c.create_text(width / 2, height / 2, fill="#91a2b7", text="Open a WAV, then build the loop")
            return
        mono = audio.mean(axis=1)
        plot_top, plot_bottom = 34, height - 18
        mid = (plot_top + plot_bottom) / 2
        # Keep drawing bounded for long source bounces.
        points = min(width - 30, 1800)
        stride = max(1, len(mono) // points)
        upper, lower = [], []
        for i in range(0, len(mono), stride):
            segment = mono[i:min(i + stride, len(mono))]
            value = float(np.max(np.abs(segment))) if len(segment) else 0.0
            x = 15 + i / max(1, len(mono) - 1) * (width - 30)
            upper.extend((x, mid - value * (mid - plot_top)))
            lower.extend((x, mid + value * (plot_bottom - mid)))
        # Shade approximate start/end processing regions for the loop preview.
        if self.loop is not None:
            try:
                cfg = self._settings()
                total = len(self.loop)
                bridge = round(cfg["extra_reverb_bridge_bars"] * cfg["beats_per_bar"] * 60 / cfg["bpm"] * self.loop_rate)
                ramp = round(cfg["extra_reverb_ramp_bars"] * cfg["beats_per_bar"] * 60 / cfg["bpm"] * self.loop_rate)
                left = 15
                right = width - 15
                c.create_rectangle(left, plot_top, left + (right-left)*bridge/total, plot_bottom, fill="#263c52", outline="")
                c.create_rectangle(right - (right-left)*ramp/total, plot_top, right, plot_bottom, fill="#49344b", outline="")
            except Exception:
                pass
            try:
                n_bars = float(self.variables["bars"].get())
                left, right = 15, width - 15
                for bar in range(max(1, math.ceil(n_bars)) + 1):
                    x = left + (right - left) * min(bar / n_bars, 1.0)
                    c.create_line(x, plot_top, x, plot_bottom, fill="#364858", dash=(2, 4))
                    if bar < n_bars:
                        c.create_text(x + 3, plot_top + 1, anchor="nw", fill="#aab9c9",
                                      text=str(bar + 1), font=("TkDefaultFont", 8))
            except Exception:
                pass
        c.create_line(*upper, fill="#5ec5ad", width=1)
        c.create_line(*lower, fill="#5ec5ad", width=1)
        c.create_line(15, mid, width - 15, mid, fill="#334353")
        if self.loop is not None:
            c.create_text(18, plot_top + 5, anchor="nw", fill="#b7d8f2", text="extra reverb fade-out")
            c.create_text(width - 18, plot_bottom - 6, anchor="se", fill="#e2bfdc", text="extra reverb build")
            self.playhead_id = c.create_line(15, 30, 15, plot_bottom, fill="#ffe66d", width=2, state="hidden")


class Tooltip:
    """Delayed hover help, including labels beside disabled widgets."""

    def __init__(self, widget, text):
        self.widget = widget
        self.text = text
        self.timer = None
        self.window = None
        widget.bind("<Enter>", self.schedule, add="+")
        widget.bind("<Leave>", self.hide, add="+")
        widget.bind("<ButtonPress>", self.hide, add="+")
        widget.bind("<Destroy>", self.hide, add="+")

    def schedule(self, _event=None):
        self.hide()
        self.timer = self.widget.after(450, self.show)

    def show(self):
        self.timer = None
        if not self.widget.winfo_exists():
            return
        text = self.text() if callable(self.text) else self.text
        self.window = tk.Toplevel(self.widget)
        self.window.wm_overrideredirect(True)
        label = tk.Label(self.window, text=text, justify="left", wraplength=330,
                         bg="#263648", fg="#f0f5fa", padx=10, pady=7)
        label.pack()
        self.window.update_idletasks()
        x = min(self.widget.winfo_pointerx() + 14,
                self.widget.winfo_screenwidth() - self.window.winfo_reqwidth() - 8)
        y = self.widget.winfo_pointery() + 20
        if y + self.window.winfo_reqheight() > self.widget.winfo_screenheight():
            y = self.widget.winfo_pointery() - self.window.winfo_reqheight() - 10
        self.window.wm_geometry(f"+{max(0, x)}+{max(0, y)}")

    def hide(self, _event=None):
        if self.timer is not None:
            self.widget.after_cancel(self.timer)
            self.timer = None
        if self.window is not None:
            self.window.destroy()
            self.window = None


class TrackLoopMakerUI:
    """Three-track audition UI with live reverb EQ and frequency analysis."""

    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("Music Loop Maker — Original / Bounced Tail / Reverb")
        root.geometry("1060x900")
        root.minsize(760, 730)
        self.input_path = None
        self.audio = None
        self.sample_rate = 0
        self.original = self.reverb = self.baked_transition = self.mix = None
        self.lane_audio = (None, None, None)
        self.stream = None
        self.playing = False
        self.position = 0
        self.fade_left = 0
        self.previous_mix = None
        self.crossfade_left = 0
        self.lock = threading.Lock()
        self.playheads = []
        self.built_bars = 0
        self.eq_cache = None
        self.eq_job = None
        self.applied_eq = None
        self.eq_error = None
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.eq_max = 20000.0
        self.values = {k: tk.StringVar(value=v) for k, v in {
            "bpm": "80", "bars": "8", "beats": "4", "start": "0",
            "baked": "0", "original_fade": "0", "ramp": "2", "bridge": "6", "wet": "1", "decay": "4",
            "low": "2000", "high": "5000",
        }.items()}
        self.eq_positions = {key: tk.DoubleVar(value=math.log10(float(self.values[key].get())))
                             for key in ("low", "high")}
        self.eq_scales = {}
        self.eq_labels = {key: tk.StringVar(value=f"{float(self.values[key].get()):g} Hz")
                          for key in ("low", "high")}
        self.original_mix = tk.DoubleVar(value=0.0)
        self.reverb_mix = tk.DoubleVar(value=4.0)
        self.baked_mix = tk.DoubleVar(value=1.0)
        self.original_pct = tk.StringVar(value="0%")
        self.reverb_pct = tk.StringVar(value="400%")
        self.baked_pct = tk.StringVar(value="100%")
        self.baked_fade_frames = 0
        self.build_status = tk.StringVar(value="Build / Preview applies timing and reverb settings.")
        self.eq_status = tk.StringVar(value="EQ applies live to generated reverb.")
        self.status = tk.StringVar(value="Open a bounce, set timing and build the loop.")
        self.tooltips = []
        self.spectrum_size = 8192
        self.spectrum_window = np.hanning(self.spectrum_size)
        self._build_ui()
        for key, value in self.values.items():
            if key not in ("low", "high"):
                value.trace_add("write", self._settings_changed)
        self.timer = root.after(50, self._tick)
        root.protocol("WM_DELETE_WINDOW", self.close)

    def _tip(self, text, *widgets):
        for widget in widgets:
            self.tooltips.append(Tooltip(widget, text))

    def _button(self, parent, text, command, tip, **pack):
        button = ttk.Button(parent, text=text, command=command)
        button.pack(**pack)
        self._tip(tip, button)
        return button

    def _build_ui(self):
        main = ttk.Frame(self.root, padding=12)
        main.pack(fill="both", expand=True)
        top = ttk.Frame(main)
        top.pack(fill="x")
        self._button(top, "Open Logic Bounce…", self.open_file,
                     "Load a mono or stereo WAV bounced from your DAW. Include extra audio after the section if you want a bounced tail.",
                     side="left")
        self.filename = ttk.Label(top, text="No file selected")
        self.filename.pack(side="left", padx=10)
        box = ttk.LabelFrame(main, text="Timing, tail, and reverb", padding=6)
        box.pack(fill="x", pady=5)
        fields = [
            ("Tempo BPM", "bpm", "Tempo in beats per minute (> 0). Match your DAW to produce a bar-exact loop."),
            ("Bars", "bars", "Number of bars in the repeating section (> 0). Excludes any bounced tail."),
            ("Beats/bar", "beats", "Beats per bar (positive whole number). For example, 4 for 4/4."),
            ("Start sec", "start", "Offset in seconds (0 or greater) from the beginning of the loaded WAV."),
            ("Logic tail bars", "baked", "Length of the extra bounced audio after the section that fades out over the intro, in bars. 0 disables the tail. A positive value must be shorter than the section, and that much extra audio must exist in the WAV."),
            ("Original fade-in bars", "original_fade", "Independent fade-in of the original audio at the loop start, from 0 to the section length in bars. 0 gives full level after the short seam fade. The bounced tail and the playback/seek de-click fade are controlled separately."),
            ("Reverb build bars", "ramp", "Length in bars of the rising reverb send at the end. Must be positive and shorter than the section."),
            ("Intro bridge bars", "bridge", "Length in bars of the generated reverb continuation at the start. Must be positive and at most the section length."),
            ("Reverb wet 0–1", "wet", "Generated reverb amount from 0 (off) to 1 (full). Use Reverb mix to adjust the built reverb live."),
            ("Decay 0–4", "decay", "Controls the reverb decay time. Higher values give a longer ring-out; the intro bridge sets a minimum decay time."),
        ]
        for i, (label, key, tip) in enumerate(fields):
            row, col = divmod(i, 4)
            cell = ttk.Frame(box)
            cell.grid(row=row, column=col, sticky="ew", padx=4, pady=2)
            title = ttk.Label(cell, text=label)
            title.pack(anchor="w")
            entry = ttk.Entry(cell, width=13, textvariable=self.values[key])
            entry.pack(anchor="w")
            entry.bind("<Return>", lambda _event: self.build())
            self._tip(tip + " Click Build / Preview or press Enter to apply.", cell, title, entry)
            box.columnconfigure(col, weight=1)
        eq = ttk.LabelFrame(main, text="Generated reverb EQ — live", padding=5)
        eq.pack(fill="x", pady=3)
        eq.columnconfigure(1, weight=1)
        for row, (key, title, direction) in enumerate((
                ("low", "Low cut", "below"), ("high", "High cut", "above"))):
            label = ttk.Label(eq, text=title)
            label.grid(row=row, column=0, sticky="w", padx=(0, 8))
            scale = ttk.Scale(eq, from_=math.log10(20), to=math.log10(self.eq_max),
                              variable=self.eq_positions[key],
                              command=lambda value, key=key: self._eq_changed(key, value))
            scale.grid(row=row, column=1, sticky="ew", padx=4)
            readout = ttk.Label(eq, textvariable=self.eq_labels[key], width=10)
            readout.grid(row=row, column=2, sticky="e")
            self.eq_scales[key] = scale
            self._tip(f"Attenuates generated reverb frequencies {direction} the cutoff. "
                      "Second-order Butterworth response, approximately −3 dB at the cutoff and "
                      "12 dB/octave in the stopband. Applies live. The separate fixed air rolloff "
                      "adds 6 dB/octave of treble attenuation above about 4.5 kHz. "
                      "Range: 20 Hz to the audio's supported upper limit.",
                      label, scale, readout)
        ttk.Label(eq, textvariable=self.eq_status).grid(row=2, column=0, columnspan=3, sticky="w")
        mixes = ttk.Frame(main)
        mixes.pack(fill="x", pady=4)
        mixes.columnconfigure(1, weight=1)
        mixes.columnconfigure(4, weight=1)
        controls = [
            (0, 0, "Original audio mix", self.original_mix, self.original_pct, 1.0,
             "Original section level, 0–100%. At 0% only the transition tracks are audible."),
            (0, 3, "Reverb mix", self.reverb_mix, self.reverb_pct, 8.0,
             "Generated reverb level, 0–800%. 100% is unity gain; higher values amplify it."),
            (1, 0, "Bounced audio tail", self.baked_mix, self.baked_pct, 1.0, self._tail_tip),
        ]
        for row, col, title, var, pct, maximum, tip in controls:
            label = ttk.Label(mixes, text=title)
            label.grid(row=row, column=col, sticky="w", padx=(0, 6), pady=2)
            scale = ttk.Scale(mixes, from_=0, to=maximum, variable=var, command=self._mix_changed)
            scale.grid(row=row, column=col + 1, columnspan=4 if row else 1, sticky="ew", padx=4)
            readout = ttk.Label(mixes, textvariable=pct, width=5)
            readout.grid(row=row, column=5 if row else col + 2, padx=(2, 8))
            self._tip(tip, label, scale, readout)
            if row:
                self.baked_scale = scale
                scale.configure(state="disabled")
        ttk.Label(main, textvariable=self.build_status).pack(anchor="w")
        buttons = ttk.Frame(main)
        buttons.pack(fill="x", pady=4)
        self._button(buttons, "Build / Preview", self.build,
                     "Apply timing, bounce-tail and reverb-generation settings, then render the three tracks for audition.", side="left")
        self._button(buttons, "Play", self.play, "Play the current mix on repeat from the playback cursor.", side="left", padx=5)
        self._button(buttons, "Stop", self.stop, "Stop playback at the current cursor position.", side="left")
        self._button(buttons, "Save Mixed Loop…", self.save, "Export the current mix, including the latest EQ, as a bar-exact 24-bit WAV.", side="right")
        ttk.Label(main, textvariable=self.status, wraplength=1000).pack(side="bottom", anchor="w", pady=(4, 0))
        tracks = ttk.Frame(main)
        tracks.pack(fill="both", expand=True)
        tracks.columnconfigure(0, weight=1)
        self.original_canvas = tk.Canvas(tracks, height=85, background="#101923", highlightthickness=0)
        self.baked_canvas = tk.Canvas(tracks, height=85, background="#101923", highlightthickness=0)
        self.reverb_canvas = tk.Canvas(tracks, height=175, background="#101923", highlightthickness=0)
        self.canvases = (self.original_canvas, self.baked_canvas, self.reverb_canvas)
        for row, (canvas, tip) in enumerate(zip(self.canvases, (
                "Green waveform: audible original section. Top numbers are time in bars. Click a bar to seek.",
                "Blue waveform: audible bounced ring-out folded into the intro. Enable Logic tail bars and build to hear it. Click any bar to seek.",
                "Purple waveform: generated reverb across the loop. Amber line: live stereo-average frequency spectrum (Hz along bottom, dBFS at right). Dashed amber lines mark the cuts. Click a bar to seek."))):
            tracks.rowconfigure(row, weight=2 if row == 2 else 1, minsize=110 if row == 2 else 55)
            canvas.grid(row=row, column=0, sticky="nsew", pady=2)
            canvas.bind("<Configure>", lambda _e: self.draw_tracks())
            canvas.bind("<Button-1>", self.seek_click)
            self._tip(tip, canvas)

    def _tail_tip(self):
        if self.baked_scale.instate(["disabled"]):
            return ("Bounced audio tail is disabled. Choose a positive Logic tail bars value, make sure "
                    "the WAV has enough extra audio after the loop, then click Build / Preview.")
        return ("Adjust bounced ring-out level from 0–100% in real time. The first 10 ms matches the "
                "original at the seam to avoid a click.")

    def settings(self):
        v = self.values
        return dict(
            bpm=float(v["bpm"].get()), bars=float(v["bars"].get()),
            beats_per_bar=int(v["beats"].get()), start_seconds=float(v["start"].get()),
            crossfade_bars=float(v["baked"].get()),
            original_fade_in_bars=float(v["original_fade"].get()),
            extra_reverb_ramp_bars=float(v["ramp"].get()),
            extra_reverb_bridge_bars=float(v["bridge"].get()),
            extra_reverb_wet=float(v["wet"].get()),
            extra_reverb_decay=float(v["decay"].get()),
            original_layer_gain=1.0, reverb_layer_gain=1.0,
            reverb_low_cut_hz=float(v["low"].get()), reverb_high_cut_hz=float(v["high"].get()),
        )

    def _settings_changed(self, *_args):
        self.build_status.set("Settings changed. Click Build / Preview (or press Enter) to apply.")

    def _current_eq(self):
        return tuple(float(self.values[key].get()) for key in ("low", "high"))

    def _set_eq(self, low, high):
        max_low = min(self.eq_max / 1.01, self.sample_rate * 0.449 if self.sample_rate else self.eq_max)
        high = float(np.clip(high, 20.2, self.eq_max))
        low = float(np.clip(low, 20, min(max_low, high / 1.01)))
        self.values["low"].set(f"{low:.8g}")
        self.values["high"].set(f"{high:.8g}")
        for key, value in (("low", low), ("high", high)):
            self.eq_positions[key].set(math.log10(value))
            self.eq_labels[key].set(f"{value:,.0f} Hz" if value < 1000 else f"{value / 1000:.2f} kHz")

    def _eq_changed(self, key, value):
        low, high = self._current_eq()
        frequency = 10 ** float(value)
        if key == "low":
            low = min(frequency, high / 1.01)
        else:
            high = max(frequency, low * 1.01)
        self._set_eq(low, high)
        self.eq_error = None
        if self.eq_cache is not None and self._current_eq() != self.applied_eq:
            self.eq_status.set("Updating reverb EQ…")
        self._draw_spectrum()

    def _poll_eq(self):
        if self.eq_job is not None:
            cache, cuts, future = self.eq_job
            if not future.done():
                return
            self.eq_job = None
            if cache is self.eq_cache and (cuts == self._current_eq() or self.applied_eq != self._current_eq()):
                try:
                    self._apply_eq(future.result(), cuts)
                except Exception as exc:
                    self.eq_error = cuts
                    self.eq_status.set(f"EQ update failed: {exc}")
        cuts = self._current_eq()
        if self.eq_cache is not None and cuts != self.applied_eq and cuts != self.eq_error:
            self.eq_job = (self.eq_cache, cuts, self.executor.submit(self.eq_cache.render, *cuts))

    def _apply_eq(self, reverb, cuts):
        self.reverb = np.asarray(reverb, dtype=np.float32)
        self.applied_eq = cuts
        self._update_mix()
        self.draw_tracks()
        if cuts == self._current_eq():
            self.eq_status.set("EQ applied live to generated reverb.")

    def open_file(self):
        path = filedialog.askopenfilename(filetypes=[("WAV audio", "*.wav"), ("All files", "*.*")])
        if not path:
            return
        try:
            audio, sample_rate = sf.read(path, dtype="float32", always_2d=True)
            if sample_rate <= 45:
                raise ValueError("Audio sample rate is too low for the reverb EQ.")
            self.stop()
            if self.stream is not None:
                self.stream.close()
                self.stream = None
            self.audio, self.sample_rate = audio, sample_rate
            self.eq_max = min(20000.0, sample_rate * 0.49)
            for scale in self.eq_scales.values():
                scale.configure(to=math.log10(self.eq_max))
            self._set_eq(*self._current_eq())
            self.input_path = Path(path)
            self.filename.configure(text=self.input_path.name)
            self.original = self.reverb = self.baked_transition = self.mix = None
            self.lane_audio = (None, None, None)
            self.eq_cache = self.applied_eq = self.eq_error = None
            self.baked_scale.configure(state="disabled")
            self.build_status.set("Build / Preview applies timing and reverb settings.")
            self.eq_status.set("EQ applies live after building generated reverb.")
            self.status.set(f"Loaded {len(self.audio) / self.sample_rate:.2f}s. Set the section bars and build.")
            self.draw_tracks()
        except Exception as exc:
            messagebox.showerror("Could not open audio", str(exc))

    def build(self):
        if self.audio is None:
            messagebox.showinfo("Choose audio", "Open a Logic bounce WAV first.")
            return
        self.stop()
        try:
            cache = []
            settings = self.settings()
            original, reverb, baked, info = make_tracks(self.audio, self.sample_rate, **settings, eq_cache=cache)
            # The GUI sets the final peak protection after its live faders.
            gain = info["output_gain"]
            self.original, self.reverb, self.baked_transition = original / gain, reverb / gain, baked / gain
            self.eq_cache = cache[0] if cache else None
            self.applied_eq = self._current_eq()
            self.eq_error = None
            self.built_bars = settings["bars"]
            self.baked_fade_frames = int(info["fade_frames"]) if settings["crossfade_bars"] > 0 else 0
            self.baked_scale.configure(state="normal" if self.baked_fade_frames else "disabled")
            tail_status = "Bounced tail enabled." if self.baked_fade_frames else "Bounced tail off (Logic tail bars = 0)."
            self.build_status.set(f"{tail_status} Original fade-in: {settings['original_fade_in_bars']:g} bar(s).")
            self.eq_status.set("EQ applied live to generated reverb." if self.eq_cache else "Generated reverb is off (Reverb wet = 0).")
            self.position = 0
            self._update_mix()
            self.draw_tracks()
            self.status.set(f"Built {info['section_seconds']:.2f}s / {self.built_bars:g} bars. Click any lane to seek.")
        except Exception as exc:
            messagebox.showerror("Could not build loop", str(exc))

    def _mix_changed(self, _value=None):
        self.original_pct.set(f"{round(self.original_mix.get() * 100)}%")
        self.reverb_pct.set(f"{round(self.reverb_mix.get() * 100)}%")
        self.baked_pct.set(f"{round(self.baked_mix.get() * 100)}%")
        self._update_mix()
        if self.mix is not None:
            self.draw_tracks()

    def _update_mix(self):
        if self.original is None or self.reverb is None:
            return
        original = self.original * self.original_mix.get()
        reverb = self.reverb * self.reverb_mix.get()
        baked = self.baked_transition * self.baked_mix.get()
        fade = min(self.baked_fade_frames, round(0.01 * self.sample_rate))
        if fade > 1:
            phase = np.linspace(0, math.pi / 2, fade)
            tail = self.baked_mix.get()
            baked[:fade] = self.baked_transition[:fade] * (tail + (self.original_mix.get() - tail) * np.cos(phase) ** 2)[:, None]
        mixed = original + baked + reverb
        peak = float(np.max(np.abs(mixed)))
        if peak > 0.999:
            gain = 0.999 / peak
            mixed *= gain
            original *= gain
            baked *= gain
            reverb *= gain
        self.lane_audio = original, baked, reverb
        with self.lock:
            if self.playing and self.mix is not None and len(self.mix) == len(mixed):
                self.previous_mix = self.mix
                self.crossfade_left = max(1, round(0.01 * self.sample_rate))
            self.mix = np.asarray(mixed, dtype=np.float32)

    def _callback(self, outdata, frames, _time_info, _status):
        with self.lock:
            if not self.playing or self.mix is None:
                outdata.fill(0)
                return
            n = len(self.mix)
            indices = (np.arange(frames, dtype=np.int64) + self.position) % n
            outdata[:] = self.mix[indices]
            self.position = (self.position + frames) % n
            total = max(1, round(0.01 * self.sample_rate))
            if self.crossfade_left and self.previous_mix is not None:
                count = min(frames, self.crossfade_left)
                weight = (np.arange(count) + total - self.crossfade_left) / total
                outdata[:count] = (self.previous_mix[indices[:count]] * (1 - weight[:, None]) +
                                   outdata[:count] * weight[:, None])
                self.crossfade_left -= count
                if not self.crossfade_left:
                    self.previous_mix = None
            if self.fade_left > 0:
                count = min(frames, self.fade_left)
                outdata[:count] *= ((np.arange(count) + total - self.fade_left) / total)[:, None]
                self.fade_left -= count

    def play(self):
        if self.mix is None:
            self.build()
        if self.mix is None:
            return
        if sd is None:
            messagebox.showerror("Playback unavailable", "Install sounddevice: pip install sounddevice")
            return
        try:
            if self.stream is None:
                self.stream = sd.OutputStream(samplerate=self.sample_rate, channels=2,
                                              dtype="float32", callback=self._callback)
            if not self.playing:
                self.fade_left = max(1, round(0.01 * self.sample_rate))
            self.playing = True
            if not self.stream.active:
                self.stream.start()
            self.status.set("Playing loop. Mix and EQ sliders apply live.")
        except Exception as exc:
            self.playing = False
            messagebox.showerror("Playback unavailable", str(exc))

    def stop(self):
        self.playing = False
        if self.stream is not None:
            try:
                self.stream.stop()
            except Exception:
                pass
        with self.lock:
            self.previous_mix = None
            self.crossfade_left = 0
        self._update_playheads()
        self.status.set("Stopped.")

    def close(self):
        self.root.after_cancel(self.timer)
        self.stop()
        if self.stream is not None:
            self.stream.close()
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()

    def seek_click(self, event):
        if self.mix is None:
            self.build()
        if self.mix is None:
            return
        left, right, _, _ = self._plot_bounds(event.widget)
        fraction = float(np.clip((event.x - left) / (right - left), 0, 1))
        bars = self.built_bars
        bar = min(int(fraction * bars), math.ceil(bars) - 1)
        with self.lock:
            self.position = round(bar / bars * len(self.mix)) % len(self.mix)
            self.fade_left = max(1, round(0.01 * self.sample_rate))
        self._update_playheads()
        self._draw_spectrum()
        if not self.playing:
            self.play()
        self.status.set(f"Jumped to bar {bar + 1}.")

    def _tick(self):
        self._poll_eq()
        if self.playing:
            self._update_playheads()
            self._draw_spectrum()
        self.timer = self.root.after(50, self._tick)

    def _plot_bounds(self, canvas):
        width, height = max(canvas.winfo_width(), 130), max(canvas.winfo_height(), 45)
        return 42, width - 57, 32, max(44, height - (25 if canvas is self.reverb_canvas else 10))

    def _update_playheads(self):
        if self.mix is None:
            return
        with self.lock:
            fraction = self.position / len(self.mix)
        for canvas, item in zip(self.canvases, self.playheads):
            left, right, top, bottom = self._plot_bounds(canvas)
            x = left + fraction * (right - left)
            canvas.coords(item, x, top, x, bottom)
            canvas.itemconfigure(item, state="normal")

    def draw_tracks(self):
        self.playheads = []
        for canvas, audio, label, colour in zip(self.canvases, self.lane_audio,
                ("ORIGINAL / SOURCE", "BOUNCED AUDIO TAIL", "GENERATED REVERB"),
                ("#58c6a7", "#75b7ff", "#bd9be1")):
            self._draw_lane(canvas, audio, label, colour)
        self._update_playheads()
        self._draw_spectrum()

    def _draw_lane(self, canvas, audio, label, colour):
        canvas.delete("all")
        left, right, top, bottom = self._plot_bounds(canvas)
        mid = (top + bottom) / 2
        canvas.create_text(left, 9, anchor="w", fill="#dbe7f2", text=label)
        if audio is None:
            canvas.create_text((left + right) / 2, mid, fill="#90a4b8", text="Build the loop to render this track")
            return
        for bar in range(math.ceil(self.built_bars) + 1):
            x = left + (right - left) * min(bar / self.built_bars, 1)
            canvas.create_line(x, top, x, bottom, fill="#35485a", dash=(2, 4))
            if bar < self.built_bars:
                canvas.create_text(x + 3, top - 3, anchor="sw", fill="#afbece", text=str(bar + 1), font=("TkDefaultFont", 8))
        amplitude = np.max(np.abs(audio), axis=1)
        peak = float(amplitude.max())
        zoom = 1.0 if canvas is self.original_canvas else 1.0 / max(peak, 0.04)
        db = 20 * math.log10(peak) if peak else -math.inf
        level = f"{db:.1f} dBFS" if peak else "silent"
        canvas.create_text(right, 9, anchor="e", fill="#90a4b8",
                           text=f"Peak {level} · ×{zoom:.1f}")
        if canvas is self.baked_canvas and not self.baked_fade_frames:
            canvas.create_text((left + right) / 2, mid, fill="#90a4b8",
                               text="Tail off — set Logic tail bars > 0 and build.")
        else:
            stride = max(1, math.ceil(len(amplitude) / max(1, right - left)))
            starts = np.arange(0, len(amplitude), stride)
            peaks = np.maximum.reduceat(amplitude, starts) * zoom
            xs = left + starts / max(1, len(amplitude) - 1) * (right - left)
            upper = np.column_stack((xs, mid - peaks * (mid - top))).ravel()
            lower = np.column_stack((xs, mid + peaks * (bottom - mid))).ravel()
            if len(xs) > 1:
                canvas.create_line(*upper, fill=colour)
                canvas.create_line(*lower, fill=colour)
        canvas.create_line(left, mid, right, mid, fill="#304151")
        self.playheads.append(canvas.create_line(left, top, left, bottom, fill="#ffe66d", width=2, state="hidden"))

    def _draw_spectrum(self):
        canvas = self.reverb_canvas
        canvas.delete("spectrum")
        if self.lane_audio[2] is None:
            return
        left, right, top, bottom = self._plot_bounds(canvas)
        colour = "#ffc36c"
        upper = self.eq_max
        def x_at(frequency):
            return left + math.log10(frequency / 20) / math.log10(upper / 20) * (right - left)
        def y_at(db):
            return bottom - (np.clip(db, -100, 0) + 100) / 100 * (bottom - top)
        for frequency in (20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000):
            if frequency <= upper:
                text = f"{frequency / 1000:g}k" if frequency >= 1000 else str(frequency)
                canvas.create_text(x_at(frequency), bottom + 12, text=text, fill=colour,
                                   font=("TkDefaultFont", 8), tags="spectrum")
        canvas.create_text(right + 8, bottom + 12, text="Hz", anchor="w", fill=colour, tags="spectrum")
        for db in (0, -25, -50, -75, -100):
            y = y_at(db)
            canvas.create_text(right + 7, y, text=str(db), anchor="w", fill=colour,
                               font=("TkDefaultFont", 8), tags="spectrum")
        canvas.create_text(right + 7, top - 12, text="dBFS", anchor="w", fill=colour, tags="spectrum")
        for name, frequency, anchor in zip(("LC", "HC"), self._current_eq(), ("ne", "nw")):
            x = x_at(float(np.clip(frequency, 20, upper)))
            canvas.create_line(x, top, x, bottom, fill=colour, dash=(3, 4), tags="spectrum")
            canvas.create_text(x, top + 3, text=name, anchor=anchor, fill=colour, tags="spectrum")
        audio = self.lane_audio[2]
        with self.lock:
            position = self.position
        db = _spectrum_db(audio, self.sample_rate, position, self.spectrum_window,
                          upper, max(2, int(right - left)))
        coords = np.column_stack((np.linspace(left, right, len(db)), y_at(db))).ravel()
        canvas.create_line(*coords, fill=colour, width=2, tags="spectrum")
        if len(self.playheads) == 3:
            canvas.tag_raise(self.playheads[2])

    def save(self):
        if self.mix is None:
            self.build()
        if self.mix is None:
            return
        default = self.input_path.stem + "_loop.wav" if self.input_path else "seamless_loop.wav"
        path = filedialog.asksaveasfilename(defaultextension=".wav", initialfile=default,
                                            filetypes=[("24-bit WAV", "*.wav")])
        if path:
            try:
                cuts = self._current_eq()
                if self.eq_cache is not None and cuts != self.applied_eq:
                    self._apply_eq(self.eq_cache.render(*cuts), cuts)
                sf.write(path, self.mix, self.sample_rate, subtype="PCM_24")
                self.status.set(f"Saved mixed loop to {path}")
            except Exception as exc:
                messagebox.showerror("Could not save", str(exc))



def run_cli(args: argparse.Namespace) -> int:
    audio, sample_rate = sf.read(args.input, dtype="float32", always_2d=True)
    loop, info = make_loop(
        audio, sample_rate, args.bpm, args.bars, args.beats_per_bar, args.start,
        args.crossfade_bars, not args.no_level_match, args.extra_reverb_wet,
        args.extra_reverb_decay, args.extra_reverb_ramp_bars, args.extra_reverb_bridge_bars,
        args.original_layer_gain, args.reverb_layer_gain,
        args.reverb_low_cut_hz, args.reverb_high_cut_hz, original_fade_in_bars=args.original_fade_in_bars,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(args.output, loop, sample_rate, subtype="PCM_24")
    print(f"Wrote: {args.output}")
    print(f"Loop: {info['section_seconds']:.6f}s, {args.bars:g} bars at {args.bpm:g} BPM")
    print(f"Baked Logic tail blend: {info['fade_seconds']:.3f}s")
    print(f"Original fade-in: {info['original_fade_in_seconds']:.3f}s")
    print(f"Extra reverb build/fade: {info['reverb_ramp_seconds']:.3f}s / {info['reverb_bridge_seconds']:.3f}s")
    print(f"Reverb cuts: {info['reverb_low_cut_hz']:g} Hz / {info['reverb_high_cut_hz']:g} Hz")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path)
    parser.add_argument("output", nargs="?", type=Path)
    parser.add_argument("--bpm", type=float, default=80.0)
    parser.add_argument("--bars", type=float, default=8.0)
    parser.add_argument("--beats-per-bar", type=int, default=4)
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--crossfade-bars", type=float, default=1.0,
                        help="Logic tail blend in bars; 0 disables it (default: 1.0)")
    parser.add_argument("--original-fade-in-bars", type=float, default=0.0,
                        help="Independent original audio fade-in in bars; 0 keeps only the short seam fade (default: 0)")
    parser.add_argument("--extra-reverb-wet", type=float, default=1.0)
    parser.add_argument("--extra-reverb-decay", type=float, default=4.0)
    parser.add_argument("--extra-reverb-ramp-bars", type=float, default=2.0)
    parser.add_argument("--extra-reverb-bridge-bars", type=float, default=6.0)
    parser.add_argument("--original-layer-gain", type=float, default=1.0,
                        help="Original audio mix, 0..1 (default: 1.0)")
    parser.add_argument("--reverb-layer-gain", type=float, default=4.0,
                        help="Reverb track mix, 0..8 (default: 4.0)")
    parser.add_argument("--reverb-low-cut-hz", type=float, default=20.0)
    parser.add_argument("--reverb-high-cut-hz", type=float, default=20000.0)
    parser.add_argument("--no-level-match", action="store_true")
    args = parser.parse_args()
    if args.input is None and args.output is None:
        root = tk.Tk()
        TrackLoopMakerUI(root)
        root.mainloop()
        return 0
    if args.input is None or args.output is None or args.bpm is None or args.bars is None:
        parser.error("CLI mode needs input, output, --bpm, and --bars")
    try:
        return run_cli(args)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
