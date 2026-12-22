#!/usr/bin/env python3
"""Bar-exact loop maker with a Logic-tail crossfade and optional extra reverb.

Run with no arguments for the Tkinter audition UI. The original command-line
workflow is also available; see ``--help``. Set the Logic tail bars to 0 to
disable the baked tail and the intro fade-in (a 10 ms seam
crossfade remains to prevent a click).

Requires: pip install numpy soundfile sounddevice
"""
from __future__ import annotations

import argparse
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


def _extra_reverb(send: np.ndarray, sample_rate: int, decay: float,
                  low_cut_hz: float, high_cut_hz: float,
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
    spectrum = np.fft.rfft(result, axis=0)
    freqs = np.fft.rfftfreq(len(result), 1.0 / sample_rate)
    low = float(np.clip(low_cut_hz, 20.0, sample_rate * 0.45))
    high = float(np.clip(high_cut_hz, low * 1.1, sample_rate * 0.49))
    hp = 1.0 / np.sqrt(1.0 + (low / np.maximum(freqs, 1.0)) ** 4)
    lp = 1.0 / np.sqrt(1.0 + (freqs / high) ** 4)
    air_rolloff = 1.0 / np.sqrt(1.0 + (freqs / 4500.0) ** 2)
    result = np.fft.irfft(spectrum * (hp * lp * air_rolloff)[:, None], n=len(result), axis=0)
    return result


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
              reverb_high_cut_hz: float = 20000.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float | int]]:
    """Render separate source and transition-reverb tracks."""
    if bpm <= 0 or bars <= 0 or beats_per_bar <= 0:
        raise ValueError("BPM, bars, and beats per bar must be positive")
    if start_seconds < 0 or crossfade_bars < 0:
        raise ValueError("Start and crossfade bars must be nonnegative")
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
    ramp_frames = round(extra_reverb_ramp_bars * spb * sample_rate)
    bridge_frames = round(extra_reverb_bridge_bars * spb * sample_rate)
    start_frame = round(start_seconds * sample_rate)
    if fade_frames == 1 or fade_frames >= section_frames:
        raise ValueError("Baked-tail crossfade must be 0, or at least 2 samples and shorter than the section")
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
        # Restore v1's equal-power intro ramp. Together with baked_wet*cos, this
        # makes the original and tail sum continuously at the loop boundary.
        original[:blend_frames] *= np.sin(phase)[:, None]
        seam_track[:blend_frames] += baked_wet
        # The tail must start at the same level the original ends on.
        baked_transition[:blend_frames] *= (
            original_layer_gain + (1.0 - original_layer_gain) * np.sin(phase) ** 2
        )[:, None]
    else:
        # Nothing exists after the section: fade both edges over 5 ms instead.
        blend_frames = 0
        edge = round(0.005 * sample_rate)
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
        wet = _extra_reverb(send, sample_rate, extra_reverb_decay,
                            reverb_low_cut_hz, reverb_high_cut_hz,
                            bridge_frames / sample_rate)
        # Add generated reverb to its own track. It builds at the end and
        # fades across the start bridge, extending the Logic tail when the
        # original has a slow fade-in.
        # The send envelope already rises over this ramp; applying another
        # rising gain here would make the tail far quieter at the end than at
        # the loop start. Keeping this gain steady makes the generated tail
        # meet its own continuation across the seam.
        reverb[section_frames - ramp_frames:section_frames] += (
            wet[section_frames - ramp_frames:section_frames] * extra_reverb_wet
        )
        bridge_phase = np.linspace(0.0, math.pi / 2.0, bridge_frames, endpoint=True)
        bridge_gain = np.cos(bridge_phase) ** 2
        reverb[:bridge_frames] += (
            wet[section_frames:section_frames + bridge_frames] * (extra_reverb_wet * bridge_gain)[:, None]
        )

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
              reverb_high_cut_hz: float = 20000.0) -> tuple[np.ndarray, dict[str, float | int]]:
    original, reverb, baked_transition, info = make_tracks(
        source, sample_rate, bpm, bars, beats_per_bar, start_seconds,
        crossfade_bars, preserve_level, extra_reverb_wet, extra_reverb_decay,
        extra_reverb_ramp_bars, extra_reverb_bridge_bars, original_layer_gain,
        reverb_layer_gain,
        reverb_low_cut_hz, reverb_high_cut_hz,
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
            "baked": tk.StringVar(value="1"), "ramp": tk.StringVar(value="2"),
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


class TrackLoopMakerUI:
    """Two-lane audition UI with bar-quantized click-to-seek."""
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("Music Loop Maker — Original / Reverb")
        root.geometry("1060x840")
        self.input_path = None
        self.audio = None
        self.sample_rate = 0
        self.original = None
        self.reverb = None
        self.baked_transition = None
        self.mix = None
        self.stream = None
        self.playing = False
        self.position = 0
        self.fade_left = 0
        self.lock = threading.Lock()
        self.playheads = []
        self.values = {k: tk.StringVar(value=v) for k, v in {
            "bpm": "80", "bars": "8", "beats": "4", "start": "0",
            "baked": "0", "ramp": "2", "bridge": "6", "wet": "1",
            "decay": "4", "low": "2000", "high": "5000",
        }.items()}
        self.original_mix = tk.DoubleVar(value=0.0)
        self.reverb_mix = tk.DoubleVar(value=4.0)
        self.baked_mix = tk.DoubleVar(value=1.0)
        self.original_pct = tk.StringVar(value="0%")
        self.reverb_pct = tk.StringVar(value="400%")
        self.baked_pct = tk.StringVar(value="100%")
        self.baked_fade_frames = 0
        self.status = tk.StringVar(value="Open the Logic bounce, build the tracks, then click a bar to jump.")
        self._build_ui()

    def _build_ui(self):
        main = ttk.Frame(self.root, padding=12)
        main.pack(fill="both", expand=True)
        top = ttk.Frame(main); top.pack(fill="x")
        ttk.Button(top, text="Open Logic Bounce…", command=self.open_file).pack(side="left")
        self.filename = ttk.Label(top, text="No file selected"); self.filename.pack(side="left", padx=10)
        box = ttk.LabelFrame(main, text="Timing, tail, and reverb", padding=8)
        box.pack(fill="x", pady=8)
        fields = [
            ("Tempo BPM", "bpm"), ("Bars", "bars"), ("Beats/bar", "beats"), ("Start sec", "start"),
            ("Logic tail bars", "baked"), ("Reverb build bars", "ramp"),
            ("Intro bridge bars", "bridge"), ("Reverb wet 0–1", "wet"),
            ("Decay 0–4", "decay"),
            ("Reverb low cut Hz", "low"), ("Reverb high cut Hz", "high"),
        ]
        for i, (label, key) in enumerate(fields):
            row, col = divmod(i, 4)
            cell = ttk.Frame(box); cell.grid(row=row, column=col, sticky="ew", padx=4, pady=3)
            ttk.Label(cell, text=label).pack(anchor="w")
            ttk.Entry(cell, width=13, textvariable=self.values[key]).pack(anchor="w")
            box.columnconfigure(col, weight=1)
        mixes = ttk.Frame(box)
        mixes.grid(row=3, column=0, columnspan=4, sticky="ew", padx=4, pady=(8, 2))
        mixes.columnconfigure(1, weight=1)
        mixes.columnconfigure(4, weight=1)
        ttk.Label(mixes, text="Original audio mix").grid(row=0, column=0, sticky="w", padx=(0, 6))
        ttk.Scale(mixes, from_=0.0, to=1.0, variable=self.original_mix,
                  command=self._mix_changed)\
            .grid(row=0, column=1, sticky="ew", padx=4)
        ttk.Label(mixes, textvariable=self.original_pct, width=5).grid(row=0, column=2, padx=(2, 18))
        ttk.Label(mixes, text="Reverb mix").grid(row=0, column=3, sticky="w", padx=(0, 6))
        ttk.Scale(mixes, from_=0.0, to=8.0, variable=self.reverb_mix,
                  command=self._mix_changed)\
            .grid(row=0, column=4, sticky="ew", padx=4)
        ttk.Label(mixes, textvariable=self.reverb_pct, width=5).grid(row=0, column=5, padx=(2, 0))
        ttk.Label(mixes, text="Bounced audio tail").grid(row=1, column=0, sticky="w", padx=(0, 6), pady=(6, 0))
        ttk.Scale(mixes, from_=0.0, to=1.0, variable=self.baked_mix,
                  command=self._mix_changed).grid(row=1, column=1, columnspan=4, sticky="ew", padx=4, pady=(6, 0))
        ttk.Label(mixes, textvariable=self.baked_pct, width=5).grid(row=1, column=5, padx=(2, 0), pady=(6, 0))
        buttons = ttk.Frame(main); buttons.pack(fill="x", pady=4)
        ttk.Button(buttons, text="Build / Preview", command=self.build).pack(side="left")
        ttk.Button(buttons, text="Play", command=self.play).pack(side="left", padx=5)
        ttk.Button(buttons, text="Stop", command=self.stop).pack(side="left")
        ttk.Button(buttons, text="Save Mixed Loop…", command=self.save).pack(side="right")
        self.original_canvas = tk.Canvas(main, height=110, background="#101923", highlightthickness=0)
        self.original_canvas.pack(fill="x", pady=(8, 3))
        self.reverb_canvas = tk.Canvas(main, height=220, background="#101923", highlightthickness=0)
        self.reverb_canvas.pack(fill="both", expand=True, pady=3)
        self.root.geometry("1060x980")
        for canvas in (self.original_canvas, self.reverb_canvas):
            canvas.bind("<Configure>", lambda _e: self.draw_tracks())
            canvas.bind("<Button-1>", self.seek_click)
        ttk.Label(main, textvariable=self.status, wraplength=1000).pack(anchor="w", pady=(4, 0))

    def settings(self):
        v = self.values
        return dict(
            bpm=float(v["bpm"].get()), bars=float(v["bars"].get()),
            beats_per_bar=int(v["beats"].get()), start_seconds=float(v["start"].get()),
            crossfade_bars=float(v["baked"].get()),
            extra_reverb_ramp_bars=float(v["ramp"].get()),
            extra_reverb_bridge_bars=float(v["bridge"].get()),
            extra_reverb_wet=float(v["wet"].get()),
            extra_reverb_decay=float(v["decay"].get()),
            # Render full-strength lanes; the two UI sliders apply their mix
            # live during playback and to the saved final mix.
            original_layer_gain=1.0,
            reverb_layer_gain=1.0,
            reverb_low_cut_hz=float(v["low"].get()), reverb_high_cut_hz=float(v["high"].get()),
        )

    def open_file(self):
        path = filedialog.askopenfilename(filetypes=[("WAV audio", "*.wav"), ("All files", "*.*")])
        if not path: return
        try:
            self.stop()
            self.audio, self.sample_rate = sf.read(path, dtype="float32", always_2d=True)
            self.input_path = Path(path); self.filename.configure(text=self.input_path.name)
            self.original = self.reverb = self.baked_transition = self.mix = None
            self.status.set(f"Loaded {len(self.audio) / self.sample_rate:.2f}s. Set the section bars and build.")
            self.draw_tracks()
        except Exception as exc:
            messagebox.showerror("Could not open audio", str(exc))

    def build(self):
        if self.audio is None:
            messagebox.showinfo("Choose audio", "Open a Logic bounce WAV first."); return
        self.stop()
        try:
            self.original, self.reverb, self.baked_transition, info = make_tracks(
                self.audio, self.sample_rate, **self.settings()
            )
            self.baked_fade_frames = int(info["fade_frames"])
            self._update_mix()
            self.position = 0
            self.draw_tracks()
            self.status.set(
                f"Built {info['section_seconds']:.2f}s / {self.values['bars'].get()} bars. "
                f"Logic tail crossfades over {self.values['baked'].get()} bar(s); generated reverb bridges "
                f"the intro for {self.values['bridge'].get()} bar(s). "
                "Click any bar on either lane to jump."
            )
        except Exception as exc:
            messagebox.showerror("Could not build loop", str(exc))

    def _mix_changed(self, _value=None):
        self.original_pct.set(f"{round(self.original_mix.get() * 100)}%")
        self.reverb_pct.set(f"{round(self.reverb_mix.get() * 100)}%")
        self.baked_pct.set(f"{round(self.baked_mix.get() * 100)}%")
        self._update_mix()

    def _update_mix(self):
        if self.original is None or self.reverb is None:
            return
        baked_gain = np.full(len(self.baked_transition), float(self.baked_mix.get()), dtype=np.float64)
        fade = min(self.baked_fade_frames, len(baked_gain))
        if fade > 1:
            phase = np.linspace(0.0, math.pi / 2.0, fade, endpoint=True)
            # At the wrap point the tail must match the original's level, then
            # it glides to the tail slider's setting across the fade.
            tail = float(self.baked_mix.get())
            baked_gain[:fade] = tail + (float(self.original_mix.get()) - tail) * np.cos(phase) ** 2
        mixed = (self.original * float(self.original_mix.get()) +
                 self.baked_transition * baked_gain[:, None] +
                 self.reverb * float(self.reverb_mix.get()))
        peak = float(np.max(np.abs(mixed))) if mixed.size else 0.0
        if peak > 0.999:
            mixed *= 0.999 / peak
        with self.lock:
            self.mix = np.asarray(mixed, dtype=np.float32)

    def _callback(self, outdata, frames, _time_info, _status):
        if not self.playing or self.mix is None:
            outdata.fill(0); return
        with self.lock:
            n = len(self.mix); pos = self.position
            outdata[:] = self.mix[(np.arange(frames, dtype=np.int64) + pos) % n]
            self.position = (pos + frames) % n
            if self.fade_left > 0:
                total = round(0.01 * self.sample_rate)
                count = min(frames, self.fade_left)
                done = total - self.fade_left
                outdata[:count] *= (np.arange(done, done + count) / total)[:, None]
                self.fade_left -= count

    def play(self):
        if self.mix is None: self.build()
        if self.mix is None: return
        if sd is None:
            messagebox.showerror("Playback unavailable", "Install sounddevice: pip install sounddevice"); return
        try:
            if self.stream is None:
                self.stream = sd.OutputStream(samplerate=self.sample_rate, channels=2,
                                              dtype="float32", callback=self._callback)
            if not self.playing:
                self.fade_left = round(0.01 * self.sample_rate)
            self.playing = True
            if not self.stream.active: self.stream.start()
            self._animate()
            self.status.set("Playing both tracks. The Logic tail stays at seam level; the reverb slider controls added reverb.")
        except Exception as exc:
            self.playing = False; messagebox.showerror("Playback unavailable", str(exc))

    def stop(self):
        self.playing = False
        if self.stream is not None:
            try: self.stream.stop()
            except Exception: pass
        for canvas, item in zip((self.original_canvas, self.reverb_canvas), self.playheads):
            try: canvas.itemconfigure(item, state="hidden")
            except Exception: pass
        self.status.set("Stopped.")

    def seek_click(self, event):
        if self.mix is None: self.build()
        if self.mix is None: return
        fraction = float(np.clip((event.x - 15) / max(1, event.widget.winfo_width() - 30), 0, 1))
        bars = float(self.values["bars"].get())
        bar = min(max(0, int(fraction * bars)), max(0, math.ceil(bars) - 1))
        with self.lock:
            self.position = round(bar / bars * len(self.mix)) % len(self.mix)
            self.fade_left = round(0.01 * self.sample_rate)
        self._update_playheads()
        if not self.playing: self.play()
        self.status.set(f"Jumped to bar {bar + 1}.")

    def _animate(self):
        if not self.playing: return
        self._update_playheads()
        self.root.after(30, self._animate)

    def _update_playheads(self):
        if self.mix is None: return
        with self.lock: fraction = self.position / max(1, len(self.mix))
        for canvas, item in zip((self.original_canvas, self.reverb_canvas), self.playheads):
            x = 15 + fraction * (max(canvas.winfo_width(), 100) - 30)
            canvas.coords(item, x, 25, x, max(30, canvas.winfo_height() - 12))
            canvas.itemconfigure(item, state="normal")

    def draw_tracks(self):
        self.playheads = []
        self._draw_lane(self.original_canvas, self.original, "ORIGINAL / SOURCE", "#58c6a7")
        reverb_lane = None if self.reverb is None else self.reverb + self.baked_transition
        self._draw_lane(self.reverb_canvas, reverb_lane, "REVERB / TRANSITION (includes Logic tail)", "#bd9be1",
                        fill_height=True)
        if self.playing: self._update_playheads()

    def _draw_lane(self, canvas, audio, label, color, fill_height=False):
        canvas.delete("all")
        w, h = max(canvas.winfo_width(), 100), max(canvas.winfo_height(), 100)
        top, bottom = 30, h - 12; mid = (top + bottom) / 2
        canvas.create_text(12, 8, anchor="nw", fill="#dbe7f2", text=label)
        if audio is None:
            canvas.create_text(w / 2, h / 2, fill="#90a4b8", text="Build the loop to render this track")
            return
        mono = audio.mean(axis=1)
        loudest = float(np.max(np.abs(mono))) if len(mono) else 0.0
        if fill_height and loudest > 1e-6:
            # Zoom so the loudest point reaches the edges; the label says how far.
            mono = mono / loudest
            canvas.create_text(w - 12, 8, anchor="ne", fill="#90a4b8",
                               text=f"zoomed ×{1.0 / loudest:.1f}")
        stride = max(1, len(mono) // min(w - 30, 1400))
        upper, lower = [], []
        for i in range(0, len(mono), stride):
            part = mono[i:i + stride]; peak = float(np.max(np.abs(part))) if len(part) else 0.0
            x = 15 + i / max(1, len(mono) - 1) * (w - 30)
            upper.extend((x, mid - peak * (mid - top))); lower.extend((x, mid + peak * (bottom - mid)))
        try:
            bars = float(self.values["bars"].get())
            for b in range(math.ceil(bars) + 1):
                x = 15 + (w - 30) * min(b / bars, 1.0)
                canvas.create_line(x, top, x, bottom, fill="#35485a", dash=(2, 4))
                if b < bars:
                    canvas.create_text(x + 3, top + 1, anchor="nw", fill="#afbece", text=str(b + 1), font=("TkDefaultFont", 8))
        except Exception: pass
        canvas.create_line(*upper, fill=color); canvas.create_line(*lower, fill=color)
        canvas.create_line(15, mid, w - 15, mid, fill="#304151")
        self.playheads.append(canvas.create_line(15, top, 15, bottom, fill="#ffe66d", width=2, state="hidden"))

    def save(self):
        if self.mix is None: self.build()
        if self.mix is None: return
        default = self.input_path.stem + "_loop.wav" if self.input_path else "seamless_loop.wav"
        path = filedialog.asksaveasfilename(defaultextension=".wav", initialfile=default,
                                            filetypes=[("24-bit WAV", "*.wav")])
        if path:
            try:
                sf.write(path, self.mix, self.sample_rate, subtype="PCM_24")
                self.status.set(f"Saved mixed loop to {path}")
            except Exception as exc: messagebox.showerror("Could not save", str(exc))


def run_cli(args: argparse.Namespace) -> int:
    audio, sample_rate = sf.read(args.input, dtype="float32", always_2d=True)
    loop, info = make_loop(
        audio, sample_rate, args.bpm, args.bars, args.beats_per_bar, args.start,
        args.crossfade_bars, not args.no_level_match, args.extra_reverb_wet,
        args.extra_reverb_decay, args.extra_reverb_ramp_bars, args.extra_reverb_bridge_bars,
        args.original_layer_gain, args.reverb_layer_gain,
        args.reverb_low_cut_hz, args.reverb_high_cut_hz,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(args.output, loop, sample_rate, subtype="PCM_24")
    print(f"Wrote: {args.output}")
    print(f"Loop: {info['section_seconds']:.6f}s, {args.bars:g} bars at {args.bpm:g} BPM")
    print(f"Baked Logic tail blend: {info['fade_seconds']:.3f}s")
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
