#!/usr/bin/env python3
"""Run .venv/bin/python music_arranger.py. Requires numpy, soundfile, sounddevice, scipy and Tk."""
from __future__ import annotations

import json
import math
import os
import threading
from dataclasses import dataclass, field, replace
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog, colorchooser

import numpy as np
import soundfile as sf
import sounddevice as sd
from scipy.signal import butter, sosfilt

COLORS = ['#55c6ba', '#e7ad62', '#a795ef', '#ee8799', '#76bafa',
          '#c4d86b', '#e596d8', '#62b8df', '#f0ce79', '#e16c6c',
          '#91e2b0', '#b79cd1', '#f3a18a', '#80a0ed', '#c2b8a5']
GOLD = '#ffdb79'
BG = '#101923'


def number(x, low, high):
    x = float(x)
    if not low <= x <= high:
        raise ValueError(f'Enter a value between {low} and {high}.')
    return x


def integer(x, low, high):
    x = number(x, low, high)
    if not x.is_integer():
        raise ValueError('Use a whole number.')
    return int(x)


@dataclass
class Clip:
    path: Path
    audio: np.ndarray
    rate: int
    peaks: np.ndarray = field(init=False)

    def __post_init__(self):
        step = max(1, math.ceil(len(self.audio) / 4096))
        self.peaks = np.maximum.reduceat(np.abs(self.audio).max(axis=1),
                                         np.arange(0, len(self.audio), step))

    @classmethod
    def read(cls, path, rate=None):
        path = Path(path).resolve()
        with sf.SoundFile(path) as f:
            if f.format not in ('WAV', 'WAVEX', 'RF64') or f.channels > 2 or not len(f):
                raise ValueError(f'{path.name} needs a nonempty mono or stereo WAV.')
            if rate and f.samplerate != rate:
                raise ValueError(f'{path.name} is {f.samplerate} Hz. Project requires {rate} Hz.')
            audio = f.read(dtype='float32', always_2d=True)
            if not np.isfinite(audio).all():
                raise ValueError(f'Invalid samples in {path.name}')
            return cls(path, np.repeat(audio, 2, axis=1) if f.channels == 1 else audio, f.samplerate)


@dataclass
class Section:
    clip: Clip
    bars: int
    color: str
    gain: float = 1.


@dataclass
class Rule:
    fx: Clip | None = None
    hit: int = 0  # sample offset within FX
    phrase: int = 4
    gain: float = 1.
    smooth: float = 5.
    reverb: float = 0.
    decay: float = 2.5
    before: float = 1.
    after: float = 1.
    low_cut: float = 20.
    high_cut: float = 20000.
    gradual: bool = False
    start_decay: float = .5
    curve: float | None = 3.
    auto_tail: bool = True

    def tail_gain(self, progress):
        progress = np.clip(progress, 0, 1)
        if self.curve is None:
            return np.cos(progress * np.pi / 2) ** 2
        return 1 - progress ** self.curve

    def filters(self, rate):
        high = min(self.high_cut, rate * .49)
        if not 20 <= self.low_cut < high <= 20000:
            raise ValueError('Low cut must be below the usable high cut for this sample rate.')
        return np.vstack([butter(2, self.low_cut, 'highpass', fs=rate, output='sos'),
                          butter(2, high, 'lowpass', fs=rate, output='sos')])


@dataclass(frozen=True)
class Placement:
    name: str
    before: float | None = None
    after: float | None = None
    auto_tail: bool | None = None


@dataclass
class Project:
    bpm: float = 80.
    beats: int = 4
    sections: dict = field(default_factory=dict)
    order: list = field(default_factory=list)  # (unique section name, repetitions)
    rules: dict = field(default_factory=dict)
    levels: tuple = (1., 1., 1.)
    loop: bool = True
    transitions: dict = field(default_factory=lambda: {'Reverb': Rule(reverb=.65)})
    placements: dict = field(default_factory=dict)  # (outgoing row, FX track) -> Placement
    fx2_gain: float = 1.

    @property
    def rate(self):
        return next(iter(self.sections.values())).clip.rate if self.sections else 0

    def frames(self, bars):
        return round(self.rate * 60 * self.beats * bars / self.bpm)

    def layout(self):
        start = 0
        for i, (name, repeats) in enumerate(self.order):
            end = start + self.sections[name].bars * repeats
            yield i, name, start, end
            start = end

    def following(self, i):
        if i + 1 < len(self.order):
            return i + 1
        return 0 if self.loop and self.order else None

    @property
    def mixer_levels(self):
        music, fx1, master = self.levels
        return music, fx1, self.fx2_gain, master

    def transition_at(self, i, track=0):
        j = self.following(i)
        if j is None:
            return None
        placement = self.placements.get((i, track))
        if placement:
            rule = self.transitions[placement.name]
            rule = replace(rule, before=rule.before if placement.before is None else placement.before,
                           after=rule.after if placement.after is None else placement.after,
                           auto_tail=(rule.auto_tail and placement.after is None) if placement.auto_tail is None else placement.auto_tail)
            if rule.curve is None and placement.auto_tail is not None:
                rule = replace(rule, curve=3.)
        elif track == 0:
            rule = self.rules.get((self.order[i][0], self.order[j][0]))
        else:
            rule = None
        if rule and rule.reverb:
            source, count = self.order[i]
            dest, repeats = self.order[j]
            after = rule.decay * self.bpm / (60 * self.beats) if rule.auto_tail else rule.after
            if rule.curve is None and not rule.auto_tail:
                after = min(after, self.sections[dest].bars * repeats)
            rule = replace(rule, before=min(rule.before, self.sections[source].bars * count), after=after)
        return rule

    def transitions_at(self, i):
        return tuple((track, rule) for track in range(2) if (rule := self.transition_at(i, track)) is not None)

    def validate(self):
        number(self.bpm, 20, 300)
        integer(self.beats, 1, 16)
        for name, s in self.sections.items():
            integer(s.bars, 1, 4096)
            number(s.gain, 0, 2)
            if not name.strip() or s.clip.rate != self.rate:
                raise ValueError('Check section name and sample rate.')
            if abs(len(s.clip.audio) - self.frames(s.bars)) > 1:
                actual = len(s.clip.audio) * self.bpm / (60 * self.beats * self.rate)
                raise ValueError(f'{name} measures {actual:.4f} bars at {self.bpm:g} BPM. '
                                 f'Expected {s.bars}. Choose a finished loop without extra tail.')
        for name, count in self.order:
            integer(count, 1, 999)
            if name not in self.sections:
                raise ValueError(f'Missing section {name}')
        def validate_rule(r):
            if r.phrase not in (1, 2, 4, 8):
                raise ValueError('Invalid transition phrase length.')
            number(r.gain, 0, 4)
            number(r.smooth, 0, 100)
            number(r.reverb, 0, 2)
            number(r.decay, .2, 32)
            if r.curve is not None:
                number(r.curve, 1, 10)
            number(r.start_decay, .2, 32)
            if r.gradual and r.start_decay > r.decay:
                raise ValueError('Starting decay must be at or below final decay.')
            if not 20 <= r.low_cut < r.high_cut <= 20000:
                raise ValueError('Choose increasing cutoffs between 20 and 20,000 Hz.')
            if self.rate and r.reverb and r.low_cut >= self.rate * .49:
                raise ValueError('Low cut exceeds the usable frequency range.')
            number(r.before, 0, 4096)
            number(r.after, .25, 4096)
            if r.fx and ((self.rate and r.fx.rate != self.rate) or not 0 <= r.hit < len(r.fx.audio)):
                raise ValueError('Check FX sample rate and impact position.')
            if not r.fx and r.hit:
                raise ValueError('An impact sample requires an FX clip.')
        def validate_cut(source, r):
            validate_rule(r)
            if r.hit > self.frames(self.sections[source].bars):
                raise ValueError(f'Riser exceeds one pass of {source}. Move the hit earlier.')
        for (a, b), r in self.rules.items():
            if a not in self.sections or b not in self.sections:
                raise ValueError('Invalid transition pair.')
            validate_cut(a, r)
        for name, r in self.transitions.items():
            if not name.strip():
                raise ValueError('Give the transition a name.')
            validate_rule(r)
        for (i, track), placement in self.placements.items():
            if not 0 <= i < len(self.order) or track not in (0, 1) or placement.name not in self.transitions:
                raise ValueError('Invalid transition placement.')
            if placement.before is not None:
                number(placement.before, 0, 4096)
            if placement.after is not None:
                number(placement.after, .25, 4096)
            validate_cut(self.order[i][0], self.transitions[placement.name])
        if len(self.levels) != 3:
            raise ValueError('Expected three mixer levels.')
        for level in self.levels:
            number(level, 0, 1)
        number(self.fx2_gain, 0, 1)

    def save(self, path):
        self.validate()
        rel = lambda c: os.path.relpath(c.path, path.parent.resolve())
        def rule_data(r):
            return dict(file=rel(r.fx) if r.fx else None, hit_frame=r.hit,
                        phrase=r.phrase, gain=r.gain, smooth_ms=r.smooth,
                        reverb=r.reverb, decay=r.decay, before=r.before, after=r.after,
                        low_cut=r.low_cut, high_cut=r.high_cut, gradual=r.gradual, start_decay=r.start_decay,
                        curve=r.curve, auto_tail=r.auto_tail)
        data = dict(version=1, bpm=self.bpm, beats=self.beats, loop=self.loop,
                    levels=self.levels, fx2_gain=self.fx2_gain, order=self.order,
                    sections=[dict(name=n, file=rel(s.clip), bars=s.bars, color=s.color,
                                   gain=s.gain) for n, s in self.sections.items()],
                    rules=[dict(source=a, destination=b, **rule_data(r)) for (a, b), r in self.rules.items()],
                    transitions=[dict(name=name, **rule_data(r)) for name, r in self.transitions.items()],
                    placements=[dict(row=i, track=track, name=placement.name, before=placement.before, after=placement.after,
                                     auto_tail=placement.auto_tail)
                                for (i, track), placement in self.placements.items()])
        path.write_text(json.dumps(data, indent=2) + '\n', encoding='utf8')

    @classmethod
    def load(cls, path):
        d = json.loads(path.read_text(encoding='utf8'))
        if d['version'] != 1:
            raise ValueError('Unknown arranger project version.')
        p = cls(float(d['bpm']), integer(d['beats'], 1, 16))
        cache = {}
        def read(file):
            if file not in cache:
                cache[file] = Clip.read(path.parent / file, p.rate)
            return cache[file]
        for s in d['sections']:
            if s['name'] in p.sections:
                raise ValueError('Duplicate section name.')
            p.sections[s['name']] = Section(read(s['file']), integer(s['bars'], 1, 4096),
                                            s['color'], float(s['gain']))
        p.order = [(n, integer(c, 1, 999)) for n, c in d['order']]
        p.loop, p.levels = bool(d['loop']), tuple(map(float, d['levels']))
        p.fx2_gain = float(d.get('fx2_gain', 1))
        def read_rule(r):
            fx = read(r['file']) if r['file'] else None
            return Rule(fx, int(r['hit_frame']) if fx else 0, int(r['phrase']),
                        float(r['gain']), float(r['smooth_ms']),
                        float(r.get('reverb', 0)), float(r.get('decay', 2.5)),
                        float(r.get('before', 1)), float(r.get('after', 1)),
                        float(r.get('low_cut', 20)), float(r.get('high_cut', 20000)),
                        bool(r.get('gradual', False)), float(r.get('start_decay', .5)),
                        float(r['curve']) if r.get('curve') is not None else None, bool(r.get('auto_tail', False)))
        def previous_tail_bars(rule):
            return max(.25, rule.decay * p.bpm / (60 * p.beats))
        for r in d['rules']:
            rule = read_rule(r)
            if 'before' not in r and rule.reverb:
                rule = replace(rule, before=0, after=previous_tail_bars(rule))
            p.rules[r['source'], r['destination']] = rule
        if 'transitions' in d:
            p.transitions = {r['name']: read_rule(r) for r in d['transitions']}
        else:
            for (source, dest), rule in p.rules.items():
                if rule.fx or rule.reverb:
                    p.transitions[f'{source} → {dest}'] = rule
        for item in d.get('placements', []):
            name = item['name']
            before = float(item['before']) if item.get('before') is not None else None
            after = float(item['after']) if item.get('after') is not None else None
            if 'track' not in item and p.transitions[name].reverb:
                before, after = 0, previous_tail_bars(p.transitions[name])
            mode = item.get('auto_tail')
            p.placements[int(item['row']), int(item.get('track', 0))] = Placement(name, before, after, mode)
        p.validate()
        return p


@dataclass
class Change:
    name: str
    index: int | None
    bar: int
    end: int
    effects: tuple
    live: bool
    started: set = field(default_factory=set)


@dataclass
class ReverbVoice:
    section: Section
    start: int
    boundary: int
    onset: int
    end: int
    track: int
    send: int
    delays: np.ndarray
    gains: np.ndarray
    rule: Rule
    filters: np.ndarray
    state: np.ndarray

    def decay_at(self, frames):
        progress = np.clip((frames - self.onset) / max(1, self.boundary - self.onset), 0, 1)
        return self.rule.start_decay + (self.rule.decay - self.rule.start_decay) * progress


class Engine:
    """Absolute frame deadlines are rounded from cumulative bars, including repeats."""
    def __init__(self, project):
        self.p = project
        self.rows = list(project.layout())
        self.filters = {(r.low_cut, r.high_cut): r.filters(project.rate)
                        for r in (*project.rules.values(), *project.transitions.values()) if r.reverb}
        self.lock = threading.RLock()
        self.hold = False
        self.levels = project.mixer_levels
        self.gains = np.array(self.levels, dtype='float32')
        self.fade = max(2, round(.005 * project.rate))
        self.seek(0)

    def seek(self, bar):
        with self.lock:
            i, name, start, _ = next(row for row in self.rows if row[2] <= bar < row[3])
            self.pos = self.p.frames(bar)
            self.voices = []
            self.reverbs = []
            self.waiting = self.entry_fade = None
            self.finished = self.draining = False
            self.attack = self.fade
            self.enter(name, i, start, seeking=True)
            # Restore ring-outs from earlier transitions when auditioning mid-song.
            for j, src, source_start, end in self.rows[:i]:
                for track, r in self.p.transitions_at(j):
                    if r.fx:
                        onset = self.p.frames(end) - r.hit
                        if onset + len(r.fx.audio) > self.pos:
                            self.voices.append((onset, r, track))
                    if r.reverb and self.tail_end(end, r) > self.pos:
                        self.reverbs.append(self.reverb_voice(self.p.sections[src], source_start, end, r, track))
            self.start_fx()

    def enter(self, name, i, bar, seeking=False):
        self.name, self.index, self.start = name, i, bar
        self.section = self.p.sections[name]
        self.count = self.p.order[i][1] if i is not None else 1
        self.change = None
        self.auto(seeking)

    def auto(self, seeking=False):
        self.change = None
        self.end = None
        if self.hold or self.index is None:
            return
        j = self.p.following(self.index)
        bar = self.start + self.section.bars * self.count
        while True:
            end = self.p.frames(bar)
            if j is None:
                if end > self.pos:
                    self.end = end
                    return
            else:
                dest = self.p.order[j][0]
                effects = self.p.transitions_at(self.index)
                deadlines = [end - self.fade]
                for _, rule in effects:
                    deadlines.append(end - max(rule.hit, self.smoothing(rule)))
                    if rule.reverb:
                        deadlines.append(self.p.frames(max(self.start, bar - rule.before)))
                if end > self.pos and (seeking or min(deadlines) >= self.pos):
                    self.change = Change(dest, j, bar, end, effects, False)
                    return
            bar += self.section.bars

    def cue(self, name):
        with self.lock:
            if self.finished or self.draining:
                return
            if self.change and self.change.started:
                self.waiting = name
                return
            r = self.p.rules.get((self.name, name), Rule())
            matches = [i for i, n, _, _ in self.rows if n == name]
            idx = next((i for i in matches if self.index is None or i > self.index),
                       matches[0] if matches else None)
            bar = self.start + r.phrase
            while self.p.frames(bar) < self.pos + max(r.hit, self.smoothing(r), self.p.frames(r.before) if r.reverb else 0):
                bar += r.phrase
            self.end = None
            self.change = Change(name, idx, bar, self.p.frames(bar), ((0, r),), True)

    def set_hold(self, state):
        with self.lock:
            self.hold = state
            if not self.draining and not (self.change and (self.change.started or self.change.live)):
                self.auto()

    def effect_events(self, change):
        for track, rule in change.effects:
            if rule.fx:
                yield (track, 'wav'), change.end - rule.hit, rule
            if rule.reverb:
                yield (track, 'reverb'), self.p.frames(max(self.start, change.bar - rule.before)), rule

    def start_fx(self):
        change = self.change
        if not change:
            return
        for key, onset, rule in self.effect_events(change):
            if key in change.started or self.pos < onset:
                continue
            track, effect = key
            if effect == 'wav':
                self.voices.append((onset, rule, track))
            else:
                self.reverbs.append(self.reverb_voice(self.section, self.start, change.bar, rule, track))
            change.started.add(key)

    def boundary(self):
        self.start_fx()
        c = self.change
        if c and self.pos == c.end:
            self.entry_fade = (self.pos, self.change_smoothing(c))
            self.enter(c.name, c.index, c.bar)
            if self.waiting:
                self.cue(self.waiting)
                self.waiting = None
            self.start_fx()
        elif self.end == self.pos:
            self.draining = True
            self.end = None
        self.voices = [(t, r, track) for t, r, track in self.voices if self.pos < t + len(r.fx.audio)]
        self.reverbs = [voice for voice in self.reverbs if self.pos < voice.end]
        self.finished = self.draining and not self.voices and not self.reverbs

    def smoothing(self, rule):
        return max(self.fade, round(rule.smooth * self.p.rate / 1000))

    def change_smoothing(self, change):
        return max([self.fade] + [self.smoothing(rule) for _, rule in change.effects])

    def music(self, s, start, frames, entry=None, exit=None):
        # Round each repeated downbeat from the project clock.
        span = self.p.rate * 60 * self.p.beats * s.bars / self.p.bpm
        elapsed = frames - start * self.p.rate * 60 * self.p.beats / self.p.bpm
        passes = np.floor((elapsed + .5) / span).astype(np.int64)
        frames_per_minute = self.p.rate * 60 * self.p.beats
        def anchors_for(passes):
            return np.rint((start + passes * s.bars) * frames_per_minute / self.p.bpm).astype(np.int64)
        passes -= frames < anchors_for(passes)
        anchors = anchors_for(passes)
        next_anchors = anchors_for(passes + 1)
        indices = frames - anchors
        edge = np.maximum(1, np.minimum(self.fade - 1, (next_anchors - anchors - 1) // 2))
        envelope = np.clip(np.minimum(indices, next_anchors - frames - 1) / edge, 0, 1)
        if entry:
            envelope = np.minimum(envelope, np.clip((frames - entry[0]) / max(1, entry[1] - 1), 0, 1))
        if exit:
            envelope = np.minimum(envelope, np.clip((exit[0] - frames - 1) / max(1, exit[1] - 1), 0, 1))
        return s.clip.audio[np.clip(indices, 0, len(s.clip.audio)-1)] * (envelope * s.gain)[:, None]

    def tail_end(self, bar, rule):
        if rule.auto_tail:
            return self.p.frames(bar) + round(rule.decay * self.p.rate)
        return self.p.frames(bar + rule.after)

    def reverb_voice(self, section, start, bar, rule, track):
        # Deterministic, irregular stereo reflections of the actual outgoing audio.
        # A sparse tap network keeps the live callback bounded and requires no FFT.
        boundary = self.p.frames(bar)
        onset = self.p.frames(max(start, bar - rule.before))
        end = self.tail_end(bar, rule)
        send = boundary - onset if onset < boundary else min(self.p.frames(1), self.p.rate, boundary - self.p.frames(start))
        rng = np.random.default_rng(741)
        if rule.curve is None:
            duration = max(rule.decay, (end - boundary) / self.p.rate)
            delays = np.maximum(1, np.rint(np.geomspace(.024, duration, 64) * self.p.rate).astype(int))
            levels = 10 ** (-3 * delays / (rule.decay * self.p.rate))
            levels /= np.linalg.norm(levels)
        else:
            # Stagger reflections densely enough that a short send sustains a long tail.
            # Only taps within the active send window are mixed in each block.
            step = max(1, send // 16)
            delays = np.arange(0, end - boundary + send, step)
            delays += rng.integers(0, step, len(delays))
            delays = np.maximum(1, delays)
            levels = np.full(len(delays), math.sqrt(8 * step / (3 * send)))
        signs = rng.choice((-1., 1.), size=(len(delays), 2))
        gains = signs * levels[:, None] * (.65 * rule.reverb)
        return ReverbVoice(section, start, boundary, onset, end, track, max(1, send), delays, gains,
                           rule, self.filters[rule.low_cut, rule.high_cut], np.zeros((2, 2, 2)))

    def reverb_audio(self, voice, frames):
        first = voice.delays.searchsorted(frames[0] - voice.boundary, side='right')
        last = voice.delays.searchsorted(frames[-1] - voice.boundary + voice.send, side='right')
        source = frames[:, None] - voice.delays[first:last]
        relative = source - (voice.boundary - voice.send)
        valid = (relative >= 0) & (relative < voice.send)
        rows, taps = np.nonzero(valid)
        taps += first
        sample_frames = source[valid]
        envelope = np.sin(np.pi / 2 * relative[valid] / max(1, voice.send)) ** 2
        envelope *= np.clip((voice.boundary - sample_frames - 1) / self.fade, 0, 1)
        if voice.rule.gradual and voice.boundary > voice.onset:
            decay = voice.decay_at(frames)[rows]
            # Scale the fixed taps to the instantaneous RT60, reaching unity at the cut.
            envelope *= 10 ** (-3 * voice.delays[taps] / self.p.rate * (1 / decay - 1 / voice.rule.decay))
        samples = self.music(voice.section, voice.start, sample_frames)
        samples = (samples + .25 * samples[:, ::-1]) * voice.gains[taps] * envelope[:, None]
        result = np.column_stack([np.bincount(rows, weights=channel, minlength=len(frames)) for channel in samples.T])
        edge = np.clip(np.minimum(frames - voice.onset, voice.end - frames - 1) / self.fade, 0, 1)
        # The right edge sets the length of the audible transition tail.
        edge *= voice.rule.tail_gain((frames - voice.boundary) / max(1, voice.end - voice.boundary))
        filtered, voice.state = sosfilt(voice.filters, result, axis=0, zi=voice.state)
        return filtered * edge[:, None]

    def render(self, out):
        with self.lock:
            out.fill(0)
            offset = 0
            while offset < len(out):
                self.boundary()
                if self.finished:
                    break
                limit = self.pos + len(out) - offset
                c = self.change
                if c:
                    limit = min([limit, c.end] + [onset for key, onset, _ in self.effect_events(c) if key not in c.started])
                if self.end is not None:
                    limit = min(limit, self.end)
                n = limit - self.pos
                frames = np.arange(self.pos, limit)
                exit = (c.end, self.change_smoothing(c)) if c else (self.end, self.fade) if self.end is not None else None
                music = np.zeros((n, 2), 'f') if self.draining else self.music(self.section, self.start, frames, self.entry_fade, exit)
                fx = np.zeros((2, n, 2), dtype=music.dtype)
                for at, r, track in self.voices:
                    start = self.pos - at
                    part = r.fx.audio[start:limit-at]
                    indices = np.arange(start, start + len(part))
                    edge = np.clip(np.minimum(indices, len(r.fx.audio) - indices - 1) / max(1, self.fade - 1), 0, 1)
                    fx[track, :len(part)] += part * (edge * r.gain)[:, None]
                for voice in self.reverbs:
                    fx[voice.track] += self.reverb_audio(voice, frames)
                target = np.asarray(self.levels, dtype='f')
                ramp = np.minimum(1., (np.arange(n) + 1) / self.fade)[:, None]
                gains = self.gains + ramp * (target - self.gains)
                self.gains = gains[-1]
                block = (music * gains[:, :1] + fx[0] * gains[:, 1:2] + fx[1] * gains[:, 2:3]) * gains[:, 3:4]
                if self.attack:
                    k = min(n, self.attack)
                    block[:k] *= ((self.fade - self.attack + np.arange(k)) / self.fade)[:, None]
                    self.attack -= k
                # Soft knee above -0.9 dBFS, leaving quieter samples untouched.
                hot = np.abs(block) > .9
                block[hot] = np.sign(block[hot]) * (.9 + .099 * np.tanh((np.abs(block[hot]) - .9) / .099))
                out[offset:offset+n] = block
                self.pos = limit
                offset += n
            self.boundary()


def wave(canvas, clip, x, y, width, height, color):
    count = min(len(clip.peaks), max(2, int(width / 2)))
    peaks = np.maximum.reduceat(clip.peaks, np.arange(count) * len(clip.peaks) // count)
    mid = y + height / 2
    upper = [(x + i * width / count, mid - min(1., v) * height / 2) for i, v in enumerate(peaks)]
    canvas.create_polygon(upper + [(u, 2 * mid - v) for u, v in reversed(upper)], fill=color)


def button(parent, label, command, side='left'):
    b = ttk.Button(parent, text=label, command=command)
    b.pack(side=side, padx=2)
    return b


def row(parent):
    frame = ttk.Frame(parent)
    frame.pack(fill='x', pady=3)
    return frame


def tooltip(widget, text):
    timer = popup = None

    def hide(event=None):
        nonlocal timer, popup
        if timer:
            widget.after_cancel(timer)
            timer = None
        if popup:
            popup.destroy()
            popup = None

    def show():
        nonlocal popup, timer
        timer = None
        popup = tk.Toplevel(widget)
        popup.overrideredirect(True)
        tk.Label(popup, text=text, wraplength=340, justify='left', bg='#243548',
                 fg='white', padx=10, pady=6).pack()
        popup.update_idletasks()
        x = min(widget.winfo_pointerx()+12, widget.winfo_screenwidth()-popup.winfo_reqwidth()-8)
        y = min(widget.winfo_pointery()+20, widget.winfo_screenheight()-popup.winfo_reqheight()-8)
        popup.geometry(f'+{max(0,x)}+{max(0,y)}')

    def schedule(event):
        nonlocal timer
        hide()
        timer = widget.after(450, show)

    widget.bind('<Enter>', schedule, add='+')
    for event in ('<Leave>', '<ButtonPress>', '<Destroy>'):
        widget.bind(event, hide, add='+')
    return widget


def entry(parent, label, value, width=8, tip=None):
    title = ttk.Label(parent, text=label)
    title.pack(side='left', padx=(8, 4))
    v = tk.StringVar(value=str(value))
    field = ttk.Entry(parent, textvariable=v, width=width)
    field.pack(side='left')
    if tip:
        tooltip(title, tip)
        tooltip(field, tip)
    return v


class Audition:
    """Dialog-local WAV transport. The audio callback only reads sample data."""
    def __init__(self, win, box, canvas, hit, gain):
        self.win, self.canvas, self.hit, self.gain = win, canvas, hit, gain
        self.clip = self.stream = None
        self.position = 0
        self.dragging = False
        controls = row(box)
        for label, action, tip in (
            ('Play', self.play, 'Play from the cursor. Space toggles playback.'),
            ('Stop', self.stop, 'Stop audition and return to the beginning.'),
            ('From start', lambda: self.play(0), 'Listen from the first sample.'),
            ('Preview hit', self.preview_hit, 'Listen from half a second before the gold impact marker.'),
        ):
            tooltip(button(controls, label, action), tip)
        self.readout = ttk.Label(controls)
        self.readout.pack(side='left', padx=8)
        tooltip(canvas, 'Click to seek. Drag the gold hit marker or drag across the waveform to position the hit. Cyan marks playback.')
        canvas.bind('<ButtonPress-1>', self.press)
        canvas.bind('<B1-Motion>', self.drag)
        canvas.bind('<ButtonRelease-1>', self.release)
        win.bind('<Destroy>', self.destroy, add='+')
        self.timer = win.after(30, self.tick)

    def bind_space(self, widget):
        if widget.winfo_class() not in ('TEntry', 'Entry', 'TCombobox') or (
                isinstance(widget, ttk.Entry) and str(widget.cget('textvariable')) in (str(self.hit), str(self.gain))):
            widget.bind('<space>', self.toggle)
        for child in widget.winfo_children():
            self.bind_space(child)

    def destroy(self, event):
        if event.widget == self.win:
            self.win.after_cancel(self.timer)
            self.stop()

    def set_clip(self, clip):
        self.stop()
        self.clip = clip

    def stop(self, reset=True):
        if self.stream:
            self.stream.stop()
            self.stream.close()
            self.stream = None
        if reset:
            self.position = 0

    def toggle(self, event):
        if self.stream and self.stream.active:
            self.stop(False)
        else:
            self.play()
        return 'break'

    def callback(self, out, frames, time, status):
        start = self.position
        end = min(start + frames, len(self.clip.audio))
        out.fill(0)
        out[:end-start] = self.clip.audio[start:end] * self.level
        np.clip(out, -1, 1, out=out)
        self.position = end
        if end == len(self.clip.audio):
            raise sd.CallbackStop

    def play(self, position=None):
        if not self.clip:
            return
        self.stop(False)
        if position is not None:
            self.position = position
        if self.position >= len(self.clip.audio):
            self.position = 0
        try:
            self.level = number(self.gain.get(), 0, 400) / 100
            self.stream = sd.OutputStream(samplerate=self.clip.rate, channels=2,
                                          dtype='float32', callback=self.callback)
            self.stream.start()
        except Exception as exc:
            self.stop()
            messagebox.showerror('Sample audition', str(exc), parent=self.win)

    def preview_hit(self):
        if self.clip:
            try:
                sample = integer(self.hit.get(), 0, len(self.clip.audio)-1)
                self.play(max(0, sample - self.clip.rate // 2))
            except ValueError as exc:
                messagebox.showerror('Impact sample', str(exc), parent=self.win)

    def sample(self, event):
        return round(max(0,min(699,event.x)) / 699 * (len(self.clip.audio)-1))

    def press(self, event):
        self.canvas.focus_set()
        self.dragging = False

    def drag(self, event):
        if self.clip:
            self.dragging = True
            self.hit.set(str(self.sample(event)))

    def release(self, event):
        if self.clip and not self.dragging:
            position = self.sample(event)
            if self.stream and self.stream.active:
                self.play(position)
            else:
                self.position = position

    def tick(self):
        self.canvas.delete('cursor')
        if self.clip:
            x = 699 * self.position / max(1,len(self.clip.audio)-1)
            self.canvas.create_line(x,18,x,150,fill='#69e6ee',width=2,tags='cursor')
            self.readout.config(text=f'{self.position / self.clip.rate:.3f} s  ·  sample {self.position}')
        else:
            self.readout.config(text='')
        self.timer = self.win.after(30, self.tick)


def dialog(parent, title):
    win = tk.Toplevel(parent)
    win.title(title)
    win.transient(parent)
    win.grab_set()
    frame = ttk.Frame(win, padding=14)
    frame.pack(fill='both', expand=True)
    return win, frame


def guard(func):
    def run(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except Exception as exc:
            messagebox.showerror('Music arranger', str(exc), parent=args[0].root)
    return run


class App:
    def __init__(self, root):
        self.root = root
        root.title('Adaptive Music Arranger')
        root.geometry('1160x790')
        root.minsize(1060, 680)
        self.p = Project()
        self.stream = self.engine = self.path = None
        self.running = False
        self.selected = None
        self.live_lane = None
        self.scale = 45
        self.dirty = False
        self.pending_seek = None
        self.transport_lock = threading.Lock()
        self.stopping = False
        self.drag_preset = None
        self.resize_region = None
        self.resize_preview = None
        self.regions = []
        self.space_down = False
        self.updating_mixer = False
        self.main = ttk.Frame(root, padding=12)
        self.main.pack(fill='both', expand=True)
        top = row(self.main)
        button(top, 'New', lambda: self.open(True))
        button(top, 'Open…', self.open)
        button(top, 'Save', self.save)
        button(top, 'Save as…', lambda: self.save(True))
        self.bpm = entry(top, 'BPM', 80)
        self.beats = entry(top, 'Beats / bar', 4, 4)
        button(top, 'Apply tempo', self.tempo)
        self.loop = tk.BooleanVar(value=True)
        self.hold = tk.BooleanVar()
        ttk.Checkbutton(top, text='Loop arrangement', variable=self.loop, command=self.loop_changed).pack(side='right')
        controls = row(self.main)
        for label, action in [('Play', self.play), ('Pause', self.pause), ('Stop', self.stop),
                              ('Restart', lambda: self.jump(0))]:
            button(controls, label, action)
        ttk.Checkbutton(controls, text='Hold section', variable=self.hold, command=self.hold_changed).pack(side='left')
        button(controls, 'Transitions…', self.transition, 'right')
        self.readout = tk.StringVar()
        tk.Label(self.main, textvariable=self.readout, bg=BG, fg=GOLD, anchor='w',
                 padx=12, pady=10, font=('TkDefaultFont', 13, 'bold')).pack(fill='x', pady=4)
        panels = row(self.main)
        self.library = ttk.LabelFrame(panels, text='Sections  ·  click to cue during playback', padding=6)
        self.library.pack(side='left', fill='both', expand=True, padx=(0, 5))
        self.sequence = ttk.LabelFrame(panels, text='Arrangement', padding=6)
        self.sequence.pack(side='left', fill='both', expand=True)
        self.lib = tk.Listbox(self.library, height=6, exportselection=False, bg=BG,
                              selectbackground='#354969', selectforeground='white', borderwidth=0)
        self.lib.pack(fill='both', expand=True)
        self.lib.bind('<ButtonRelease-1>', self.select)
        tools = row(self.library)
        button(tools, 'Import WAV…', self.add)
        button(tools, 'Edit', lambda: self.add(True))
        button(tools, 'Delete', self.delete)
        button(tools, 'Append →', lambda: self.change('add'), 'right')
        self.seq = tk.Listbox(self.sequence, height=6, exportselection=False, bg=BG,
                              selectbackground='#354969', selectforeground='white', borderwidth=0)
        self.seq.pack(fill='both', expand=True)
        self.seq.bind('<Double-Button-1>', lambda e: self.change('repeat'))
        tools = row(self.sequence)
        for label, op in [('↑','up'),('↓','down'),('Repeat…','repeat'),('Duplicate','copy'),('Remove','remove')]:
            button(tools, label, lambda op=op: self.change(op))
        presets = ttk.LabelFrame(panels, text='Transitions · drag to FX lane', padding=6)
        presets.pack(side='left', fill='both', expand=True, padx=(5, 0))
        self.transitions = tk.Listbox(presets, height=6, exportselection=False, bg=BG,
                                      selectbackground='#354969', selectforeground='white', borderwidth=0, width=24)
        self.transitions.pack(fill='both', expand=True)
        self.transitions.bind('<ButtonPress-1>', self.drag_transition)
        self.transitions.bind('<B1-Motion>', self.move_transition)
        self.transitions.bind('<ButtonRelease-1>', self.drop_transition)
        self.transitions.bind('<Double-Button-1>', lambda e: self.edit_preset())
        tools = row(presets)
        button(tools, 'Import FX…', self.import_transition)
        button(tools, '+ Reverb', self.add_reverb)
        tools = row(presets)
        button(tools, 'Edit', self.edit_preset)
        button(tools, 'Remove', self.delete_preset)
        tools = row(presets)
        button(tools, 'Place at cut', self.place_selected)
        button(tools, 'Clear cut', self.clear_placement)
        tooltip(button(row(presets), 'Reset tail to auto', self.reset_tail),
                'Use the preset decay in seconds for the selected arrangement row and FX track.')
        tools = row(self.main)
        ttk.Label(tools, text='Space: play/pause  ·  Drop on FX 1 or 2  ·  Drag reverb edges to resize').pack(side='left')
        button(tools, '+', lambda: self.zoom(1.5), 'right')
        button(tools, '−', lambda: self.zoom(1/1.5), 'right')
        self.canvas = tk.Canvas(self.main, bg=BG, height=245, highlightthickness=0)
        self.canvas.pack(fill='both', expand=True)
        scroll = ttk.Scrollbar(self.main, orient='horizontal', command=self.canvas.xview)
        scroll.pack(fill='x')
        self.canvas.configure(xscrollcommand=scroll.set)
        self.canvas.bind('<Button-1>', self.clicked)
        self.canvas.bind('<Button-3>', self.remove_fx)
        if root.tk.call('tk', 'windowingsystem') == 'aqua':
            self.canvas.bind('<Button-2>', self.remove_fx)
            self.canvas.bind('<Control-Button-1>', self.remove_fx)
        self.canvas.bind('<B1-Motion>', self.resize_motion)
        self.canvas.bind('<ButtonRelease-1>', self.resize_release)
        self.canvas.bind('<Configure>', lambda e: self.draw())
        mixer = row(self.main)
        self.faders = []
        self.fx_track = tk.StringVar(value='FX 1')
        for label in ('Music', 'Transition FX', 'Master'):
            ttk.Label(mixer, text=label).pack(side='left', padx=(8, 3))
            if label == 'Transition FX':
                selector = ttk.Combobox(mixer, values=('FX 1', 'FX 2'), textvariable=self.fx_track,
                                        width=5, state='readonly')
                selector.pack(side='left', padx=3)
                selector.bind('<<ComboboxSelected>>', self.select_fx_track)
                tooltip(selector, 'Choose which FX lane the gain slider and placement buttons control.')
            v = tk.DoubleVar(value=1.)
            self.faders.append(v)
            slider = ttk.Scale(mixer, from_=0, to=1, variable=v, command=self.volume)
            slider.pack(side='left', fill='x', expand=True)
            tooltip(slider, f'{label} volume from silence to 100%. FX gain applies to the selected lane.')
        self.note = tk.StringVar(value='Import a finished WAV, then append it to the arrangement.')
        ttk.Label(self.main, textvariable=self.note).pack(anchor='w')
        root.protocol('WM_DELETE_WINDOW', self.close)
        root.bind_class('ArrangerTransport', '<KeyPress-space>', self.space_pressed)
        root.bind_class('ArrangerTransport', '<KeyRelease-space>', self.space_released)
        def transport_bindings(widget):
            widget.bindtags(('ArrangerTransport', *widget.bindtags()))
            for child in widget.winfo_children():
                transport_bindings(child)
        transport_bindings(root)
        self.refresh()
        self.tick()

    def space_pressed(self, event):
        if event.widget.winfo_class() in ('Entry', 'TEntry', 'Text', 'TCombobox', 'Spinbox', 'TSpinbox'):
            return None
        if not self.space_down:
            self.space_down = True
            if self.running:
                self.pause()
            elif self.p.order:
                self.play()
        return 'break'

    def space_released(self, _event):
        self.space_down = False

    def selected_track(self):
        return 1 if self.fx_track.get() == 'FX 2' else 0

    def select_fx_track(self, _event=None):
        self.updating_mixer = True
        try:
            self.faders[1].set(self.p.fx2_gain if self.selected_track() else self.p.levels[1])
        finally:
            self.updating_mixer = False

    def refresh(self, index=0):
        self.stop()
        self.lib.delete(0, 'end')
        for name, s in self.p.sections.items():
            self.lib.insert('end', f'  ●   {name}     ·     {s.bars} bars     ·     {s.gain:.0%}')
            self.lib.itemconfig('end', fg=s.color)
        if self.selected in self.p.sections:
            k = list(self.p.sections).index(self.selected)
            self.lib.selection_set(k)
            self.lib.see(k)
        self.seq.delete(0, 'end')
        for i, name, first, end in self.p.layout():
            self.seq.insert('end', f'  {first+1}–{end}     {name}    × {self.p.order[i][1]}')
            self.seq.itemconfig('end', fg=self.p.sections[name].color)
        if self.p.order:
            index = min(max(0, index), len(self.p.order)-1)
            self.seq.selection_set(index)
            self.seq.see(index)
        selected = self.selected_preset()
        self.transitions.delete(0, 'end')
        for name, rule in self.p.transitions.items():
            kind = 'FX + Reverb' if rule.fx and rule.reverb else 'Reverb' if rule.reverb else 'FX' if rule.fx else 'Direct'
            self.transitions.insert('end', f'  {name}   ·   {kind}')
            self.transitions.itemconfig('end', fg='#c6a9ff' if rule.reverb else '#c8d9ed')
        if selected in self.p.transitions:
            self.transitions.selection_set(list(self.p.transitions).index(selected))
        self.draw()

    def edit(self, project, index=0):
        project.validate()
        self.stop()
        self.p = project
        self.dirty = True
        self.refresh(index)
        self.note.set('Changes ready. Save to keep this arrangement.')

    def select(self, event):
        if not self.lib.curselection():
            return
        self.selected = list(self.p.sections)[self.lib.curselection()[0]]
        if self.running:
            self.engine.cue(self.selected)

    @guard
    def tempo(self):
        p = self.p
        self.edit(replace(p, bpm=number(self.bpm.get(), 20, 300), beats=integer(self.beats.get(), 1, 16)))

    def loop_changed(self):
        self.p.loop = self.loop.get()
        self.dirty = True
        if self.engine:
            self.engine.set_hold(self.hold.get())
        self.draw()

    def hold_changed(self):
        if self.engine:
            self.engine.set_hold(self.hold.get())

    def volume(self, _):
        if self.updating_mixer:
            return
        music, fx, master = (v.get() for v in self.faders)
        if self.selected_track() == 1:
            self.p.fx2_gain = fx
            fx = self.p.levels[1]
        self.p.levels = music, fx, master
        self.dirty = True
        if self.engine:
            self.engine.levels = self.p.mixer_levels

    @guard
    def add(self, editing=False):
        old = self.selected if editing else None
        if editing and not old:
            raise ValueError('Select a section first.')
        if old:
            s = self.p.sections[old]
        else:
            file = filedialog.askopenfilename(filetypes=[('WAV', '*.wav *.WAV')])
            if not file:
                return
            if (float(self.bpm.get()), int(self.beats.get())) != (self.p.bpm, self.p.beats):
                self.tempo()
                if (float(self.bpm.get()), int(self.beats.get())) != (self.p.bpm, self.p.beats):
                    return
            clip = Clip.read(file, self.p.rate)
            used = {section.color for section in self.p.sections.values()}
            color = next((color for color in COLORS if color not in used), COLORS[len(used) % len(COLORS)])
            s = Section(clip, 8, color)
        win, box = dialog(self.root, 'Section')
        actual = len(s.clip.audio) * self.p.bpm / (60 * s.clip.rate * self.p.beats)
        ttk.Label(box, text=f'{s.clip.path.name}   ·   {actual:.4f} bars at {self.p.bpm:g} BPM').pack(anchor='w')
        name = entry(row(box), 'Name', old or s.clip.path.stem, 30)
        line = row(box)
        bars = entry(line, 'Bars', s.bars)
        level = entry(line, 'Volume %', round(s.gain*100))
        color = tk.Label(line, bg=s.color, width=4)
        color.pack(side='left', padx=5)
        def choose():
            value = colorchooser.askcolor(color['bg'], parent=win)[1]
            if value:
                color.configure(bg=value)
        button(line, 'Colour…', choose)
        def apply():
            try:
                n = name.get().strip()
                if not n or (n != old and n in self.p.sections):
                    raise ValueError('Give this section a unique name.')
                p = self.p
                rename = lambda k: n if k == old else k
                sections = {rename(k): v for k,v in p.sections.items()}
                sections[n] = Section(s.clip, integer(bars.get(),1,4096), color['bg'], number(level.get(),0,200)/100)
                project = replace(p, sections=sections, order=[(rename(k), c) for k,c in p.order],
                                  rules={(rename(a), rename(b)): r for (a,b),r in p.rules.items()})
                project.validate()
                self.selected = n
                self.edit(project)
                win.destroy()
            except Exception as exc:
                messagebox.showerror('Section', str(exc), parent=win)
        button(row(box), 'Apply section', apply, 'right')

    def delete(self):
        name = self.selected
        if name and messagebox.askyesno('Remove section', f'Remove {name} and its arrangement entries and rules?'):
            p = self.p
            kept = [(i, item) for i, item in enumerate(p.order) if item[0] != name]
            project = replace(p, sections={k:v for k,v in p.sections.items() if k != name},
                              order=[item for _, item in kept],
                              rules={pair:r for pair,r in p.rules.items() if name not in pair},
                              placements={(i, track):p.placements[old, track] for i,(old,_) in enumerate(kept)
                                          for track in range(2) if (old, track) in p.placements})
            self.selected = None
            self.edit(project)

    def change(self, op):
        seq = list(enumerate(self.p.order))
        if op == 'add':
            if not self.selected:
                return
            i = len(seq)
            seq.append((None, (self.selected, 1)))
        else:
            if not self.seq.curselection():
                return
            i = self.seq.curselection()[0]
            if op == 'repeat':
                n = simpledialog.askinteger('Repeats', 'Total passes', initialvalue=seq[i][1][1], minvalue=1, maxvalue=999)
                if not n:
                    return
                seq[i] = seq[i][0], (seq[i][1][0], n)
            elif op == 'remove':
                seq.pop(i)
            elif op == 'copy':
                seq.insert(i+1, seq[i])
                i += 1
            else:
                j = i + (1 if op == 'down' else -1)
                if not 0 <= j < len(seq):
                    return
                seq[i], seq[j] = seq[j], seq[i]
                i = j
        placements = {(j, track):self.p.placements[old, track] for j,(old,_) in enumerate(seq)
                      for track in range(2) if (old, track) in self.p.placements}
        self.edit(replace(self.p, order=[item for _,item in seq], placements=placements), i)

    def selected_preset(self):
        selection = self.transitions.curselection()
        names = list(self.p.transitions)
        return names[selection[0]] if selection and selection[0] < len(names) else None

    @guard
    def import_transition(self):
        if not self.p.sections:
            raise ValueError('Import a section first to establish the sample rate.')
        file = filedialog.askopenfilename(filetypes=[('WAV', '*.wav *.WAV')])
        if not file:
            return
        fx = Clip.read(file, self.p.rate)
        name = fx.path.stem
        suffix = 2
        while name in self.p.transitions:
            name = f'{fx.path.stem} ({suffix})'
            suffix += 1
        # Default to the start of the FX. The impact can be moved in the editor.
        rule = Rule(fx=fx)
        self.edit(replace(self.p, transitions={**self.p.transitions, name:rule}))
        self.transitions.selection_clear(0, 'end')
        self.transitions.selection_set(list(self.p.transitions).index(name))
        self.transitions.see('end')
        self.transition(preset=name)

    def edit_preset(self):
        name = self.selected_preset()
        if name:
            self.transition(preset=name)

    @guard
    def add_reverb(self):
        name = 'Reverb'
        suffix = 2
        while name in self.p.transitions:
            name = f'Reverb {suffix}'
            suffix += 1
        self.edit(replace(self.p, transitions={**self.p.transitions, name:Rule(reverb=.65)}))
        self.transitions.selection_clear(0, 'end')
        self.transitions.selection_set('end')
        self.transition(preset=name)

    @guard
    def delete_preset(self):
        name = self.selected_preset()
        if not name:
            return
        if any(placement.name == name for placement in self.p.placements.values()) and not messagebox.askyesno(
                'Remove transition', f'Remove {name} and all of its placed transitions?'):
            return
        self.edit(replace(self.p, transitions={n:r for n,r in self.p.transitions.items() if n != name},
                          placements={key:placement for key,placement in self.p.placements.items() if placement.name != name}))

    @guard
    def place_preset(self, name, i, track=0):
        if self.p.following(i) is None:
            raise ValueError('Select a section followed by another section, or enable arrangement looping.')
        self.edit(replace(self.p, placements={**self.p.placements, (i, track):Placement(name)}), i)
        self.fx_track.set(f'FX {track+1}')
        self.select_fx_track()
        self.note.set(f'Placed {name} across the cut after {self.p.order[i][0]} on FX {track+1}.')

    def place_selected(self):
        name = self.selected_preset()
        if name and self.seq.curselection():
            self.place_preset(name, self.seq.curselection()[0], self.selected_track())

    def reset_tail(self):
        if not self.seq.curselection():
            return
        key = self.seq.curselection()[0], self.selected_track()
        placement = self.p.placements.get(key)
        if not placement or not self.p.transitions[placement.name].reverb:
            self.note.set('Select a placed reverb region first.')
            return
        placement = replace(placement, after=None, auto_tail=True)
        self.edit(replace(self.p, placements={**self.p.placements, key:placement}), key[0])

    def clear_placement(self):
        if self.seq.curselection():
            key = (self.seq.curselection()[0], self.selected_track())
            if key in self.p.placements:
                self.edit(replace(self.p, placements={j:n for j,n in self.p.placements.items() if j != key}), key[0])

    def drag_transition(self, event):
        names = list(self.p.transitions)
        i = self.transitions.nearest(event.y)
        bounds = self.transitions.bbox(i) if names else None
        self.drag_preset = names[i] if bounds and bounds[1] <= event.y <= bounds[1] + bounds[3] else None

    def lane_bounds(self, track):
        height = max(140, self.canvas.winfo_height())
        center = height * .49
        size = (height - center) / 2
        return center + track * size, center + (track + 1) * size

    def drop_target(self, event):
        c = self.canvas
        x, y = event.x_root - c.winfo_rootx(), event.y_root - c.winfo_rooty()
        if not (0 <= x < c.winfo_width() and self.lane_bounds(0)[0] <= y < c.winfo_height()):
            return None
        track = 0 if y < self.lane_bounds(0)[1] else 1
        bar = (c.canvasx(x) - 12) / self.scale
        cuts = [(i, end) for i, _, _, end in self.p.layout()]
        if not cuts or not 0 <= bar <= self.total + 1:
            return None
        target = min(cuts, key=lambda item: abs(item[1] - bar))
        return (*target, track) if self.p.following(target[0]) is not None else None

    def move_transition(self, event):
        self.canvas.delete('drop')
        target = self.drop_target(event) if self.drag_preset else None
        if target is not None:
            i, end, track = target
            x = 12 + end * self.scale
            top, bottom = self.lane_bounds(track)
            self.canvas.create_line(x,top,x,bottom,fill='#f5cf88',width=4,tags='drop')
            self.canvas.create_text(x-5,top+5,text=f'Drop {self.drag_preset} on FX {track+1}',
                                    anchor='ne',fill=GOLD,tags='drop')

    def drop_transition(self, event):
        self.canvas.delete('drop')
        name, self.drag_preset = self.drag_preset, None
        target = self.drop_target(event) if name else None
        if target is not None:
            self.place_preset(name, target[0], target[2])

    @guard
    def transition(self, preset=None):
        if preset and self.p.transitions[preset].fx is None:
            self.edit_reverb_preset(preset)
            return
        names = list(self.p.sections)
        if not names and preset is None:
            raise ValueError('Import a section first.')
        if self.running:
            self.pause()
        win, box = dialog(self.root, 'Edit transition' if preset else 'Transition settings')
        line = row(box)
        i = self.seq.curselection()[0] if self.seq.curselection() else 0
        menus = []
        if preset:
            preset_name = entry(line, 'Transition name', preset, 30, 'Name of the sample in the transition library.')
        else:
            pair = [self.p.order[j % len(self.p.order)][0] for j in (i,i+1)] if self.p.order else [names[0], names[-1]]
            for title, initial in zip(('From', 'To'), pair):
                ttk.Label(line, text=title).pack(side='left', padx=5)
                menu = ttk.Combobox(line, values=names, state='readonly', width=24)
                menu.set(initial)
                menu.pack(side='left')
                tooltip(menu, f'{title} section of the transition pair.')
                menus.append(menu)
        line = row(box)
        gain = entry(line, 'FX %', 100, tip='Sample gain from 0 to 400%. 100% plays at the recorded level.')
        title = ttk.Label(box)
        title.pack(anchor='w', pady=5)
        canvas = tk.Canvas(box, width=700, height=150, bg=BG, highlightthickness=0)
        canvas.pack()
        line = row(box)
        hit = entry(line, 'Impact sample', 0, 12, 'Zero-based sample aligned with the section boundary. Earlier audio plays as a lead-in.')
        audition = Audition(win, box, canvas, hit, gain)
        timing = ttk.Label(line)
        timing.pack(side='left', padx=8)
        fx = None
        def draw(*_):
            canvas.delete('all')
            title.config(text=fx.path.name if fx else 'Load a WAV to preview the impact')
            if not fx:
                timing.config(text='')
                return
            wave(canvas, fx, 0, 18, 700, 128, '#b39bea')
            try:
                at = integer(hit.get(), 0, len(fx.audio)-1)
            except ValueError:
                timing.config(text='Enter a sample inside the file.')
                return
            x = 699 * at / max(1, len(fx.audio)-1)
            canvas.create_line(x,0,x,150,fill=GOLD,width=2)
            canvas.create_text(x, 3, anchor='ne' if x>350 else 'nw', fill=GOLD, text=' HIT ')
            timing.config(text=f'{at / fx.rate:.5f} seconds   ·   {at * self.p.bpm / (60 * fx.rate * self.p.beats):.4f} bars before hit')
        def key():
            return tuple(m.get() for m in menus)
        def load(*_):
            nonlocal fx
            r = self.p.transitions[preset] if preset else self.p.rules.get(key(), Rule())
            fx = r.fx
            audition.set_clip(fx)
            gain.set(f'{r.gain*100:g}')
            hit.set(str(r.hit))
        def browse(clear=False):
            nonlocal fx
            if clear:
                fx = None
                audition.set_clip(None)
                hit.set('0')
                return
            file = filedialog.askopenfilename(parent=win, filetypes=[('WAV','*.wav *.WAV')])
            if file:
                try:
                    fx = Clip.read(file, self.p.rate)
                    audition.set_clip(fx)
                    hit.set(str(min(self.p.frames(2),len(fx.audio)-1)))
                except Exception as exc:
                    messagebox.showerror('Transition FX', str(exc), parent=win)
        def read_settings():
            original = self.p.transitions[preset] if preset else self.p.rules.get(key(), Rule())
            return replace(original, fx=fx, hit=integer(hit.get(),0,len(fx.audio)-1) if fx else 0,
                           gain=number(gain.get(),0,400)/100)
        def save_preset():
            try:
                r = read_settings()
                default = fx.path.stem if fx else f'{key()[0]} → {key()[1]}'
                name = simpledialog.askstring('Save transition', 'Transition name', initialvalue=default, parent=win)
                if not name:
                    return
                name = name.strip()
                if not name or name in self.p.transitions:
                    raise ValueError('Give this transition a unique name.')
                self.edit(replace(self.p, transitions={**self.p.transitions, name:r}), i)
                self.note.set(f'Saved {name} in the transition library.')
            except Exception as exc:
                messagebox.showerror('Transition', str(exc), parent=win)
        def apply():
            try:
                r = read_settings()
                p = self.p
                if preset:
                    self.update_preset(preset, preset_name.get(), r, i)
                else:
                    self.edit(replace(p, rules={**p.rules,key():r}), i)
                win.destroy()
            except Exception as exc:
                messagebox.showerror('Transition', str(exc), parent=win)
        for menu in menus:
            menu.bind('<<ComboboxSelected>>', load)
        hit.trace_add('write', draw)
        ttk.Label(box, text='Space plays or pauses · Click to seek · Drag to set the gold hit marker.').pack(anchor='w')
        line = row(box)
        tooltip(button(line, 'Load FX…', browse), 'Choose a WAV matching the project sample rate.')
        tooltip(button(line, 'No FX', lambda: browse(True)), 'Clear the sample from this transition when applied.')
        if not preset:
            tooltip(button(line, 'Save to library…', save_preset), 'Save these settings as a reusable transition.')
        tooltip(button(line, 'Apply transition' if preset else 'Apply pair', apply, 'right'),
                'Save the sample, gain and impact position in this project.')
        load()
        audition.bind_space(win)
        canvas.focus_set()

    def update_preset(self, preset, name, rule, index):
        p = self.p
        name = name.strip()
        if not name or (name != preset and name in p.transitions):
            raise ValueError('Give this transition a unique name.')
        transitions = {name if n == preset else n: rule if n == preset else old for n,old in p.transitions.items()}
        placements = {key:replace(placement, name=name) if placement.name == preset else placement
                      for key,placement in p.placements.items()}
        self.edit(replace(p, transitions=transitions, placements=placements), index)

    def edit_reverb_preset(self, preset):
        rule = self.p.transitions[preset]
        win, box = dialog(self.root, 'Reverb transition')
        name = entry(row(box), 'Name', preset, 24, 'Library name shared by all placements of this reverb.')
        line = row(box)
        wet = entry(line, 'Reverb %', f'{rule.reverb*100:g}', tip='Wet level from 0 to 200%. Zero disables reverb.')
        decay = entry(line, 'Decay (sec)', rule.decay, tip='Final decay from 0.2 to 32 seconds. Automatic tails last this long after the cut.')
        line = row(box)
        gradual = tk.BooleanVar(value=rule.gradual)
        toggle = ttk.Checkbutton(line, text='Gradual decay', variable=gradual)
        toggle.pack(side='left')
        tooltip(toggle, 'Increase decay linearly over the build, reaching the final value at the cut and holding it through the tail.')
        initial = entry(line, 'Starting decay (sec)', rule.start_decay,
                        tip='Initial decay from 0.2 seconds up to the final decay. Requires a positive build duration.')
        start_field = line.winfo_children()[-1]
        def toggle_start():
            start_field.configure(state='normal' if gradual.get() else 'disabled')
        toggle.configure(command=toggle_start)
        toggle_start()
        line = row(box)
        before = entry(line, 'Build bars before cut', rule.before, tip='Bars of outgoing audio used for the build. Zero starts the effect at the cut.')
        after = entry(line, 'Tail bars after cut', rule.after, tip='Manual duration in bars, minimum 0.25. Tails can span several sections.')
        tail_field = line.winfo_children()[-1]
        auto = tk.BooleanVar(value=rule.auto_tail)
        auto_box = ttk.Checkbutton(line, text='Auto', variable=auto)
        auto_box.pack(side='left')
        tooltip(auto_box, 'Follow decay in seconds as tempo changes. Drag a right edge for a manual override. Reset tail to auto restores that placement.')
        line = row(box)
        curve = tk.DoubleVar(value=rule.curve or 3)
        title = ttk.Label(line, text='Tail curve')
        title.pack(side='left')
        slider = ttk.Scale(line, from_=1, to=10, variable=curve)
        slider.pack(side='left', fill='x', expand=True)
        value = ttk.Label(line, width=5)
        value.pack(side='left')
        for widget in (title, slider, value):
            tooltip(widget, '1 fades linearly. Higher values sustain the reverb longer before a steeper fade. 3 is the default.')
        preview = tk.Canvas(box, height=98, width=440, bg=BG, highlightthickness=0)
        preview.pack(fill='x')
        tooltip(preview, 'Gain after the cut. The right edge shows the end of the tail.')
        def redraw(*_):
            preview.delete('all')
            tail_field.configure(state='disabled' if auto.get() else 'normal')
            shape = round(curve.get(), 1)
            value.configure(text=f'{shape:.1f}')
            try:
                seconds = number(decay.get(), .2, 32) if auto.get() else number(after.get(), .25, 4096) * 60 * self.p.beats / self.p.bpm
            except ValueError:
                preview.create_text(12,16,anchor='w',text='Enter a valid duration',fill=GOLD)
                return
            bars = seconds * self.p.bpm / (60 * self.p.beats)
            preview.create_text(12,12,anchor='w',text=f'Cut   →   {seconds:.2f} s   ·   {bars:.2f} bars',fill=GOLD)
            points = np.linspace(0,1,121)
            gain = replace(rule, curve=shape).tail_gain(points)
            width = max(440,preview.winfo_width())
            preview.create_line(*np.column_stack((12+points*(width-24),88-60*gain)).ravel(),fill='#bc9eea',width=3)
        for variable in (curve,auto,after,decay):
            variable.trace_add('write',redraw)
        preview.bind('<Configure>',redraw)
        redraw()
        upper = min(20000, int(self.p.rate * .49)) if self.p.rate else 20000
        cuts = [min(rule.low_cut, upper-1), min(rule.high_cut, upper)]
        positions = [tk.DoubleVar(value=math.log10(value)) for value in cuts]
        def update_cut(index, value):
            hz = round(10 ** float(value))
            hz = min(hz, cuts[1]-1) if index == 0 else max(hz, cuts[0]+1)
            cuts[index] = hz
            positions[index].set(math.log10(hz))
            labels[index].configure(text=f'{hz:g} Hz')
        labels = []
        for index, (title, direction) in enumerate((('Low cut', 'below'), ('High cut', 'above'))):
            line = row(box)
            label = ttk.Label(line, text=title, width=10)
            label.pack(side='left')
            scale = ttk.Scale(line, from_=math.log10(20), to=math.log10(upper),
                              variable=positions[index], command=lambda v,i=index: update_cut(i,v))
            scale.pack(side='left', fill='x', expand=True)
            readout = ttk.Label(line, text=f'{cuts[index]:g} Hz', width=11)
            readout.pack(side='left')
            labels.append(readout)
            for widget in (label, scale, readout):
                tooltip(widget, f'Filters reverb {direction} the cutoff at 12 dB/octave. Each filter is about −3 dB at its cutoff. Range 20–{upper} Hz.')
        ttk.Label(box, text='Drag the preset onto a section cut, then stretch its left and right edges.').pack(anchor='w', pady=6)
        def apply():
            try:
                updated = replace(rule, reverb=number(wet.get(),0,200)/100,
                                  decay=number(decay.get(),.2,32), curve=round(curve.get(),1), auto_tail=auto.get(), gradual=gradual.get(),
                                  start_decay=number(initial.get(),.2,32) if gradual.get() else rule.start_decay,
                                  low_cut=cuts[0], high_cut=cuts[1], before=number(before.get(),0,4096),
                                  after=rule.after if auto.get() else number(after.get(),.25,4096))
                index = self.seq.curselection()[0] if self.seq.curselection() else 0
                self.update_preset(preset, name.get(), updated, index)
                win.destroy()
            except Exception as exc:
                messagebox.showerror('Reverb transition', str(exc), parent=win)
        tooltip(button(row(box), 'Apply reverb', apply, 'right'),
                'Update all placements of this preset. Individually stretched regions retain their lengths.')

    def zoom(self, factor):
        self.scale = max(8, min(160, self.scale * factor))
        self.draw()

    def draw(self):
        c, p, z = self.canvas, self.p, self.scale
        c.delete('all')
        self.regions = []
        self.fx_targets = []
        rows = list(p.layout())
        self.total = rows[-1][3] if rows else 0
        if not rows:
            c.configure(scrollregion=(0,0,1,1))
            c.create_text(25,55,anchor='w',fill='#a2bad1',text='Append sections to build the timeline.')
            return
        height = max(140,c.winfo_height())
        center = self.lane_bounds(0)[0]
        extent = self.total
        for i, name, start, end in rows:
            s = p.sections[name]
            x = 12 + start*z
            c.create_rectangle(x,26,12+end*z,center-4,fill='#203143',outline=s.color)
            c.create_text(x+5,31,anchor='nw',text=name,fill=s.color)
            for bar in range(start,end,s.bars):
                wave(c,s.clip,12+bar*z,53,s.bars*z,max(10,center-60),s.color)
            for track, rule in p.transitions_at(i):
                top,bottom = self.lane_bounds(track)
                color = '#bc9eea' if track == 0 else '#69d4e4'
                placement = p.placements.get((i,track))
                label = placement.name if placement else None
                first = end
                body_top = top + 18
                body_bottom = bottom - 4
                cut_x = 12 + end*z
                right = cut_x
                if rule.reverb:
                    first = end - rule.before
                    extent = max(extent, end + rule.after)
                    x0, x1 = 12 + first*z, 12 + (end+rule.after)*z
                    right = x1
                    c.create_rectangle(x0,body_top,x1,body_bottom,fill='#29354e',outline=color,dash=(3,2))
                    progress = np.linspace(0, 1, 81)
                    envelope = np.column_stack((cut_x + progress * (x1-cut_x),
                                                body_bottom - rule.tail_gain(progress) * (body_bottom-body_top)))
                    c.create_polygon(x0,body_bottom,*envelope.ravel(),fill='#39455b',outline=color,width=2)
                    if placement:
                        self.regions.append((i,track,x0,x1,body_top,body_bottom))
                    if not rule.fx:
                        label = f'{label or "Reverb"}  {rule.after:.2f} bars · {rule.after*60*p.beats/p.bpm:.2f}s'
                if rule.fx:
                    fx_first = end - rule.hit / p.frames(1)
                    first = min(first, fx_first)
                    span = len(rule.fx.audio) / p.frames(1)
                    extent = max(extent, fx_first+span)
                    right = max(right, 12+(fx_first+span)*z)
                    wave(c,rule.fx,12+fx_first*z,body_top,span*z,max(8,body_bottom-body_top),color)
                if rule.fx or rule.reverb or label:
                    c.create_line(cut_x,top,cut_x,bottom,fill=GOLD,width=2)
                    if not label:
                        label = rule.fx.path.stem if rule.fx else 'Reverb'
                        if rule.fx and rule.reverb:
                            label += ' + Reverb'
                    title = c.create_text(max(52,12+first*z+3),top+3,text=label,anchor='nw',fill=color)
                    if placement:
                        self.fx_targets.append(((i,track), c.bbox(title), (12+first*z-3,body_top,right+3,body_bottom)))
        for b in range(self.total+1):
            x = 12+b*z
            c.create_line(x,21,x,height,fill='#496077',dash=(2,5))
            if b<self.total and b % math.ceil(30/z)==0:
                c.create_text(x+2,4,text=str(b+1),anchor='nw',fill='#e1ebf6')
        # Keep handles accessible where another region crosses the same lane.
        for _,track,left,right,top,bottom in self.regions:
            for x in (left, right):
                c.create_rectangle(x-3,top,x+3,bottom,fill=('#bc9eea','#69d4e4')[track],outline='')
        for track, color in enumerate(('#bc9eea','#69d4e4')):
            top,_ = self.lane_bounds(track)
            c.create_line(0,top,24+extent*z,top,fill='#61768c')
            c.create_text(12,top+3,text=f'FX {track+1}',anchor='nw',fill=color)
        if self.live_lane:
            self.live_x = 12 + (self.total+1)*z
            s = p.sections[self.live_lane]
            c.create_text(self.live_x,4,anchor='nw',text='LIVE  ·  '+self.live_lane,fill=GOLD)
            wave(c,s.clip,self.live_x,35,s.bars*z,max(10,center-40),s.color)
            extent = max(extent,self.total+1+s.bars)
        c.configure(scrollregion=(0,0,24+extent*z,height))
        c.create_line(12,0,12,height,fill=GOLD,width=2,tags='head')

    def remove_fx(self, event):
        x, y = self.canvas.canvasx(event.x), self.canvas.canvasy(event.y)
        for key, title, body in reversed(self.fx_targets):
            if any(left <= x <= right and top <= y <= bottom for left,top,right,bottom in (title,body)):
                placements = self.p.placements.copy()
                removed = placements.pop(key)
                self.resize_region = None
                self.edit(replace(self.p, placements=placements), key[0])
                self.note.set(f'Removed {removed.name} from FX {key[1]+1}.')
                break
        return 'break'

    def clicked(self,e):
        self.canvas.focus_set()
        x = self.canvas.canvasx(e.x)
        # Prefer visible handles when multiple tail regions overlap.
        for i,track,left,right,top,bottom in sorted(reversed(self.regions),
                key=lambda region: min(abs(x-region[2]), abs(x-region[3]))):
            if top-3 <= e.y <= bottom+3 and left-8 <= x <= right+8:
                self.seq.selection_clear(0,'end')
                self.seq.selection_set(i)
                self.fx_track.set(f'FX {track+1}')
                self.select_fx_track()
                edge = min((('before',abs(x-left)),('after',abs(x-right))),key=lambda item:item[1])
                if edge[1] <= 8:
                    rule = self.p.transition_at(i,track)
                    self.resize_region = (i,track,edge[0],rule.before,rule.after)
                    self.resize_preview = None
                return
        if self.total and x <= 12+self.total*self.scale:
            self.jump(max(0,min(self.total-1,int((x-12)/self.scale))))

    def resized_bars(self, event):
        i,track,edge,before,after = self.resize_region
        rows = list(self.p.layout())
        _,_,start,cut = rows[i]
        bar = round((self.canvas.canvasx(event.x)-12)/self.scale*4)/4
        if edge == 'before':
            before = min(4096, cut-start, max(0,cut-bar))
        else:
            after = min(4096, max(.25,bar-cut))
        return i,track,cut,before,after

    def resize_motion(self, event):
        if self.resize_region is None:
            return
        i,track,cut,before,after = self.resized_bars(event)
        self.resize_preview = before, after
        top,bottom = self.lane_bounds(track)
        left,right = 12+(cut-before)*self.scale,12+(cut+after)*self.scale
        self.canvas.delete('resize')
        self.canvas.create_rectangle(left,top+18,right,bottom-4,outline=GOLD,width=2,tags='resize')
        self.canvas.create_text(left+3,top+3,text=f'{before:g} + {after:g} bars',anchor='nw',fill=GOLD,tags='resize')

    def resize_release(self, event):
        if self.resize_region is None:
            return
        i,track,cut,before,after = self.resized_bars(event)
        old_before,old_after = self.resize_region[3:]
        moved = self.resize_preview is not None
        self.resize_region = None
        self.resize_preview = None
        self.canvas.delete('resize')
        if moved and (before,after) != (old_before,old_after):
            placement = self.p.placements[i,track]
            if before != old_before:
                placement = replace(placement, before=before)
            else:
                placement = replace(placement, after=after, auto_tail=False)
            self.edit(replace(self.p, placements={**self.p.placements,(i,track):placement}), i)
            self.note.set(f'Reverb on FX {track+1}: {before:g} bars before, {after:g} after.')

    def callback(self,out,frames,t,status):
        with self.transport_lock:
            if status:
                self.warning = str(status)
            if self.stopping or self.pending_seek is not None:
                k = min(frames, self.engine.fade)
                self.engine.render(out[:k])
                out[:k] *= np.linspace(1,0,k)[:,None]
                out[k:] = 0
                if self.stopping:
                    raise sd.CallbackStop
                self.engine.seek(self.pending_seek)
                self.pending_seek = None
                if frames > k:
                    self.engine.render(out[k:])
            else:
                self.engine.render(out)
            if self.engine.finished:
                raise sd.CallbackStop

    @guard
    def jump(self,bar):
        if self.running and self.stream.active:
            with self.transport_lock:
                self.pending_seek = bar
        else:
            self.stop()
            self.play(bar)

    @guard
    def play(self,bar=0):
        if self.running:
            return
        if not self.p.order:
            raise ValueError('Append a section to the arrangement first.')
        self.p.validate()
        if not self.engine or self.engine.finished:
            self.engine = Engine(self.p)
            self.engine.hold = self.hold.get()
            self.engine.seek(bar)
        self.engine.attack = self.engine.fade
        self.stopping = False
        self.warning = ''
        self.stream = sd.OutputStream(samplerate=self.p.rate,channels=2,dtype='float32',
                                     blocksize=512,callback=self.callback)
        try:
            self.stream.start()
            self.running = True
        except Exception:
            self.stream.close()
            self.stream = None
            raise
        self.note.set('Click a section to cue it. Changes to the arrangement stop playback.')

    def pause(self):
        if self.stream:
            self.stopping = True
            self.stream.stop()
            self.stream.close()
            self.stream = None
        self.pending_seek = None
        if self.running:
            self.readout.set('Paused · press Space to resume')
        self.running = False

    def stop(self):
        self.pause()
        self.engine = None
        if self.live_lane:
            self.live_lane = None
            self.draw()
        self.canvas.coords('head',12,0,12,self.canvas.winfo_height())
        self.readout.set('Stopped   ·   Bar 1')

    def tick(self):
        if self.running:
            e = self.engine
            if not self.stream.active:
                self.pause()
                self.readout.set('Finished' if e.finished else 'Playback interrupted')
            else:
                with e.lock:
                    pos, start, idx, name = e.pos,e.start,e.index,e.name
                    change, waiting, draining = e.change,e.waiting,e.draining
                elapsed = (pos - self.p.frames(start))*self.p.bpm / (60*self.p.rate*self.p.beats)
                rep, local = divmod(elapsed,self.p.sections[name].bars)
                base = e.rows[idx][2] if idx is not None else 0
                bar = base + min(int(rep),e.count-1)*self.p.sections[name].bars + local
                beat = int((local%1)*self.p.beats)+1
                queue = 'Hold' if e.hold or idx is None else 'End'
                if change:
                    queue = f'→ {change.name} in {(change.end-pos)/self.p.rate:.2f}s'
                    if change.started:
                        queue += '  ·  FX playing'
                    if waiting:
                        queue += f'  → {waiting}'
                count = '∞' if e.hold or idx is None or rep >= e.count else str(e.count)
                label = f'{name}    Bar {int(bar)+1}  Beat {beat}    Pass {int(rep)+1}/{count}    {queue}'
                self.readout.set('FX ring-out' if draining else label)
                c = self.canvas
                live = name if idx is None else None
                if self.live_lane != live:
                    self.live_lane = live
                    self.draw()
                x = self.live_x + local*self.scale if live else 12 + bar*self.scale
                if draining:
                    x = 12 + (self.total + (pos-self.p.frames(start+e.count*e.section.bars))/self.p.frames(1))*self.scale
                c.coords('head',x,0,x,c.winfo_height())
                if x>=0 and not c.canvasx(0)<=x<c.canvasx(c.winfo_width()):
                    c.xview_moveto(max(0,x-30)/float(c.cget('scrollregion').split()[2]))
                if self.warning:
                    self.note.set(self.warning)
        self.root.after(30,self.tick)

    def discard(self):
        if not self.dirty:
            return True
        answer = messagebox.askyesnocancel('Arrangement', 'Save changes before continuing?')
        return answer is False or (answer is True and self.save())

    @guard
    def save(self,choose=False):
        path = self.path
        if choose or not path:
            file = filedialog.asksaveasfilename(initialfile='arrangment.json', defaultextension='.json',filetypes=[('Arrangement','*.json')])
            if not file:
                return False
            path = Path(file)
        self.p.save(path)
        self.path = path
        self.dirty = False
        self.note.set(f'Saved {path}')
        return True

    @guard
    def open(self,new=False):
        if not self.discard():
            return
        path = None
        if not new:
            file = filedialog.askopenfilename(filetypes=[('Arrangement','*.json')])
            if not file:
                return
            path = Path(file)
        project = Project.load(path) if path else Project()
        for s in project.sections.values():
            self.root.winfo_rgb(s.color)
        self.stop()
        self.p, self.path = project,path
        self.bpm.set(f'{project.bpm:g}')
        self.beats.set(str(project.beats))
        self.loop.set(project.loop)
        self.hold.set(False)
        self.updating_mixer = True
        try:
            self.fx_track.set('FX 1')
            for v, level in zip(self.faders, project.levels):
                v.set(level)
        finally:
            self.updating_mixer = False
        self.selected = next(iter(project.sections),None)
        self.refresh()
        self.dirty = False
        self.note.set(str(path) if path else 'New arrangement')

    def close(self):
        if self.discard():
            self.stop()
            self.root.destroy()


if __name__ == '__main__':
    root = tk.Tk()
    app = App(root)
    root.mainloop()
