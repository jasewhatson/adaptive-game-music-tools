#!/usr/bin/env python3
"""Run .venv/bin/python music_arranger.py. Requires numpy, soundfile, sounddevice and Tk."""
from __future__ import annotations

import json
import math
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog, colorchooser

import numpy as np
import soundfile as sf
import sounddevice as sd

COLORS = ['#55c6ba', '#e7ad62', '#a795ef', '#ee8799', '#76bafa']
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


@dataclass
class Project:
    bpm: float = 80.
    beats: int = 4
    sections: dict = field(default_factory=dict)
    order: list = field(default_factory=list)  # (unique section name, repetitions)
    rules: dict = field(default_factory=dict)
    levels: tuple = (1., 1., 1.)
    loop: bool = True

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
        for (a, b), r in self.rules.items():
            if a not in self.sections or b not in self.sections or r.phrase not in (1, 2, 4, 8):
                raise ValueError('Invalid transition pair or phrase length.')
            number(r.gain, 0, 4)
            number(r.smooth, 0, 100)
            if r.fx and (r.fx.rate != self.rate or not 0 <= r.hit < len(r.fx.audio)):
                raise ValueError('Check FX sample rate and impact position.')
            if r.hit > self.frames(self.sections[a].bars):
                raise ValueError(f'Riser exceeds one pass of {a}. Move the hit earlier.')
        if len(self.levels) != 3:
            raise ValueError('Expected three mixer levels.')
        for level in self.levels:
            number(level, 0, 1)

    def save(self, path):
        self.validate()
        rel = lambda c: os.path.relpath(c.path, path.parent.resolve())
        data = dict(version=1, bpm=self.bpm, beats=self.beats, loop=self.loop,
                    levels=self.levels, order=self.order,
                    sections=[dict(name=n, file=rel(s.clip), bars=s.bars, color=s.color,
                                   gain=s.gain) for n, s in self.sections.items()],
                    rules=[dict(source=a, destination=b, file=rel(r.fx) if r.fx else None,
                                hit_frame=r.hit, phrase=r.phrase, gain=r.gain, smooth_ms=r.smooth)
                           for (a, b), r in self.rules.items()])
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
        for r in d['rules']:
            fx = read(r['file']) if r['file'] else None
            p.rules[r['source'], r['destination']] = Rule(
                fx, int(r['hit_frame']) if fx else 0, int(r['phrase']), float(r['gain']), float(r['smooth_ms']))
        p.validate()
        return p


@dataclass
class Change:
    name: str
    index: int | None
    bar: int
    end: int
    rule: Rule
    live: bool
    started: bool = False


class Engine:
    """Absolute frame deadlines are rounded from cumulative bars, including repeats."""
    def __init__(self, project):
        self.p = project
        self.rows = list(project.layout())
        self.lock = threading.RLock()
        self.hold = False
        self.levels = project.levels
        self.gains = np.array(self.levels, dtype='float32')
        self.fade = max(2, round(.005 * project.rate))
        self.seek(0)

    def seek(self, bar):
        with self.lock:
            i, name, start, _ = next(row for row in self.rows if row[2] <= bar < row[3])
            self.pos = self.p.frames(bar)
            self.voices = []
            self.waiting = self.overlap = None
            self.finished = self.draining = False
            self.attack = self.fade
            self.enter(name, i, start, seeking=True)
            # Restore ring-outs from earlier transitions when auditioning mid-song.
            for j, src, _, end in self.rows[:i]:
                r = self.p.rules.get((src, self.rows[j + 1][1]))
                if r and r.fx:
                    onset = self.p.frames(end) - r.hit
                    if onset + len(r.fx.audio) > self.pos:
                        self.voices.append((onset, r))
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
                rule = self.p.rules.get((self.name, dest), Rule())
                if end > self.pos and (seeking or end - rule.hit >= self.pos):
                    self.change = Change(dest, j, bar, end, rule, False)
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
            while self.p.frames(bar) < max(self.pos + 1, self.pos + r.hit):
                bar += r.phrase
            self.end = None
            self.change = Change(name, idx, bar, self.p.frames(bar), r, True)

    def set_hold(self, state):
        with self.lock:
            self.hold = state
            if not self.draining and not (self.change and (self.change.started or self.change.live)):
                self.auto()

    def start_fx(self):
        c = self.change
        if c and c.rule.fx and not c.started and self.pos >= c.end - c.rule.hit:
            self.voices.append((c.end - c.rule.hit, c.rule))
            c.started = True

    def boundary(self):
        self.start_fx()
        c = self.change
        if c and self.pos == c.end:
            size = round(c.rule.smooth * self.p.rate / 1000)
            self.overlap = (self.section, self.start, self.pos, size) if size else None
            self.enter(c.name, c.index, c.bar)
            if self.waiting:
                self.cue(self.waiting)
                self.waiting = None
            self.start_fx()
        elif self.end == self.pos:
            self.draining = True
            self.end = None
        self.voices = [(t, r) for t, r in self.voices if self.pos < t + len(r.fx.audio)]
        self.finished = self.draining and not self.voices

    def music(self, s, start, frames):
        # Round each repeated downbeat from the project clock.
        span = self.p.rate * 60 * self.p.beats * s.bars / self.p.bpm
        elapsed = frames - start * self.p.rate * 60 * self.p.beats / self.p.bpm
        passes = np.floor((elapsed + .5) / span).astype(np.int64)
        anchors = np.rint((start + passes * s.bars) * (self.p.rate * 60 * self.p.beats) / self.p.bpm)
        indices = frames - anchors.astype(np.int64)
        return s.clip.audio[np.clip(indices, 0, len(s.clip.audio)-1)] * s.gain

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
                    limit = min(limit, c.end - (0 if c.started else c.rule.hit))
                if self.end is not None:
                    limit = min(limit, self.end)
                n = limit - self.pos
                frames = np.arange(self.pos, limit)
                music = np.zeros((n, 2), 'f') if self.draining else self.music(self.section, self.start, frames)
                if self.overlap:
                    s, start, at, size = self.overlap
                    k = min(n, at + size - self.pos)
                    x = np.sin((frames[:k] - at) * (np.pi / (2 * size)))[:, None] ** 2
                    music[:k] += (self.music(s, start, frames[:k]) - music[:k]) * (1 - x)
                    if limit >= at + size:
                        self.overlap = None
                if self.end is not None:
                    music *= np.minimum(1., (self.end - frames - 1) / self.fade)[:, None]
                fx = np.zeros_like(music)
                for at, r in self.voices:
                    part = r.fx.audio[self.pos-at:limit-at]
                    fx[:len(part)] += part * r.gain
                target = np.asarray(self.levels, dtype='f')
                ramp = np.minimum(1., (np.arange(n) + 1) / self.fade)[:, None]
                gains = self.gains + ramp * (target - self.gains)
                self.gains = gains[-1]
                block = (music * gains[:, :1] + fx * gains[:, 1:2]) * gains[:, 2:]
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


def entry(parent, label, value, width=8):
    ttk.Label(parent, text=label).pack(side='left', padx=(8, 4))
    v = tk.StringVar(value=str(value))
    ttk.Entry(parent, textvariable=v, width=width).pack(side='left')
    return v


def dialog(parent, title):
    win = tk.Toplevel(parent)
    win.title(title)
    win.transient(parent)
    win.grab_set()
    frame = ttk.Frame(win, padding=14)
    frame.pack(fill='both', expand=True)
    return win, frame


def guard(func):
    def run(*args):
        try:
            return func(*args)
        except Exception as exc:
            messagebox.showerror('Music arranger', str(exc), parent=args[0].root)
    return run


class App:
    def __init__(self, root):
        self.root = root
        root.title('Adaptive Music Arranger')
        root.geometry('1160x790')
        root.minsize(940, 680)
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
        tools = row(self.main)
        ttk.Label(tools, text='Click a bar to play from there   ·   Gold lines mark FX hits').pack(side='left')
        button(tools, '+', lambda: self.zoom(1.5), 'right')
        button(tools, '−', lambda: self.zoom(1/1.5), 'right')
        self.canvas = tk.Canvas(self.main, bg=BG, height=245, highlightthickness=0)
        self.canvas.pack(fill='both', expand=True)
        scroll = ttk.Scrollbar(self.main, orient='horizontal', command=self.canvas.xview)
        scroll.pack(fill='x')
        self.canvas.configure(xscrollcommand=scroll.set)
        self.canvas.bind('<Button-1>', self.clicked)
        self.canvas.bind('<Configure>', lambda e: self.draw())
        mixer = row(self.main)
        self.faders = []
        for label in ('Music', 'Transition FX', 'Master'):
            ttk.Label(mixer, text=label).pack(side='left', padx=(8, 3))
            v = tk.DoubleVar(value=1.)
            self.faders.append(v)
            ttk.Scale(mixer, from_=0, to=1, variable=v, command=self.volume).pack(side='left', fill='x', expand=True)
        self.note = tk.StringVar(value='Import a finished WAV, then append it to the arrangement.')
        ttk.Label(self.main, textvariable=self.note).pack(anchor='w')
        root.protocol('WM_DELETE_WINDOW', self.close)
        self.refresh()
        self.tick()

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
        self.edit(Project(number(self.bpm.get(), 20, 300), integer(self.beats.get(), 1, 16),
                          p.sections, p.order, p.rules, p.levels, p.loop))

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
        self.p.levels = tuple(v.get() for v in self.faders)
        self.dirty = True
        if self.engine:
            self.engine.levels = self.p.levels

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
            s = Section(clip, 8, COLORS[len(self.p.sections) % len(COLORS)])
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
                project = Project(p.bpm, p.beats, sections, [(rename(k), c) for k,c in p.order],
                                  {(rename(a), rename(b)): r for (a,b),r in p.rules.items()}, p.levels, p.loop)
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
            self.stop()
            del self.p.sections[name]
            self.p.order = [x for x in self.p.order if x[0] != name]
            self.p.rules = {pair:r for pair,r in self.p.rules.items() if name not in pair}
            self.selected = None
            self.edit(self.p)

    def change(self, op):
        seq = self.p.order.copy()
        if op == 'add':
            if not self.selected:
                return
            i = len(seq)
            seq.append((self.selected, 1))
        else:
            if not self.seq.curselection():
                return
            i = self.seq.curselection()[0]
            if op == 'repeat':
                n = simpledialog.askinteger('Repeats', 'Total passes', initialvalue=seq[i][1], minvalue=1, maxvalue=999)
                if not n:
                    return
                seq[i] = seq[i][0], n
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
        self.stop()
        self.p.order = seq
        self.edit(self.p, i)

    @guard
    def transition(self):
        names = list(self.p.sections)
        if not names:
            raise ValueError('Import a section first.')
        win, box = dialog(self.root, 'Transition settings')
        line = row(box)
        i = self.seq.curselection()[0] if self.seq.curselection() else 0
        pair = [self.p.order[j % len(self.p.order)][0] for j in (i,i+1)] if self.p.order else [names[0], names[-1]]
        menus = []
        for title, initial in zip(('From', 'To'), pair):
            ttk.Label(line, text=title).pack(side='left', padx=5)
            menu = ttk.Combobox(line, values=names, state='readonly', width=24)
            menu.set(initial)
            menu.pack(side='left')
            menus.append(menu)
        line = row(box)
        ttk.Label(line, text='Live phrase (bars)').pack(side='left')
        phrase = ttk.Combobox(line, values=(1,2,4,8), width=4, state='readonly')
        phrase.pack(side='left')
        gain = entry(line, 'FX %', 100)
        smooth = entry(line, 'Cut smoothing (ms)', 5)
        title = ttk.Label(box)
        title.pack(anchor='w', pady=5)
        canvas = tk.Canvas(box, width=700, height=150, bg=BG, highlightthickness=0)
        canvas.pack()
        line = row(box)
        hit = entry(line, 'Impact sample', 0, 12)
        timing = ttk.Label(line)
        timing.pack(side='left', padx=8)
        fx = None
        def draw(*_):
            canvas.delete('all')
            title.config(text=fx.path.name if fx else 'Direct transition without FX')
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
            timing.config(text=f'{at / fx.rate:.5f} seconds   ·   {at / self.p.frames(1):.4f} bars before hit')
        def drag(e):
            if fx:
                hit.set(str(round(max(0,min(699,e.x)) / 699 * (len(fx.audio)-1))))
        def key():
            return tuple(m.get() for m in menus)
        def load(*_):
            nonlocal fx
            r = self.p.rules.get(key(), Rule())
            fx = r.fx
            phrase.set(str(r.phrase))
            gain.set(f'{r.gain*100:g}')
            smooth.set(f'{r.smooth:g}')
            hit.set(str(r.hit))
        def browse(clear=False):
            nonlocal fx
            if clear:
                fx = None
                hit.set('0')
                return
            file = filedialog.askopenfilename(parent=win, filetypes=[('WAV','*.wav *.WAV')])
            if file:
                try:
                    fx = Clip.read(file, self.p.rate)
                    hit.set(str(min(self.p.frames(2),len(fx.audio)-1)))
                except Exception as exc:
                    messagebox.showerror('Transition FX', str(exc), parent=win)
        def apply():
            try:
                r = Rule(fx, integer(hit.get(),0,len(fx.audio)-1) if fx else 0,
                         int(phrase.get()), number(gain.get(),0,400)/100, number(smooth.get(),0,100))
                p = self.p
                self.edit(Project(p.bpm,p.beats,p.sections,p.order,{**p.rules,key():r},p.levels,p.loop),i)
                win.destroy()
            except Exception as exc:
                messagebox.showerror('Transition', str(exc), parent=win)
        for menu in menus:
            menu.bind('<<ComboboxSelected>>', load)
        hit.trace_add('write', draw)
        canvas.bind('<Button-1>', drag)
        canvas.bind('<B1-Motion>', drag)
        ttk.Label(box, text='Drag the hit onto the impact. Audio to its right rings out over the next section.').pack(anchor='w')
        line = row(box)
        button(line, 'Load FX…', browse)
        button(line, 'No FX', lambda: browse(True))
        button(line, 'Apply pair', apply, 'right')
        load()

    def zoom(self, factor):
        self.scale = max(8, min(160, self.scale * factor))
        self.draw()

    def draw(self):
        c, p, z = self.canvas, self.p, self.scale
        c.delete('all')
        rows = list(p.layout())
        self.total = rows[-1][3] if rows else 0
        if not rows:
            c.configure(scrollregion=(0,0,1,1))
            c.create_text(25,55,anchor='w',fill='#a2bad1',text='Append sections to build the timeline.')
            return
        height = max(140,c.winfo_height())
        center = height * .59
        extent = self.total
        for i, name, start, end in rows:
            s = p.sections[name]
            x = 12 + start*z
            c.create_rectangle(x,26,12+end*z,center-4,fill='#203143',outline=s.color)
            c.create_text(x+5,31,anchor='nw',text=name,fill=s.color)
            for bar in range(start,end,s.bars):
                wave(c,s.clip,12+bar*z,53,s.bars*z,max(10,center-60),s.color)
            j = p.following(i)
            if j is None:
                continue
            rule = p.rules.get((name,p.order[j][0]))
            if rule and rule.fx:
                first = end - rule.hit / p.frames(1)
                span = len(rule.fx.audio) / p.frames(1)
                extent = max(extent, first+span)
                wave(c,rule.fx,12+first*z,center+22,span*z,max(10,height-center-26),'#bc9eea')
                c.create_line(12+end*z,center,12+end*z,height,fill=GOLD,width=2)
                c.create_text(12+first*z,center+4,text=rule.fx.path.stem,anchor='nw',fill='#dacafa')
        for b in range(self.total+1):
            x = 12+b*z
            c.create_line(x,21,x,height,fill='#496077',dash=(2,5))
            if b<self.total and b % math.ceil(30/z)==0:
                c.create_text(x+2,4,text=str(b+1),anchor='nw',fill='#e1ebf6')
        c.create_text(12,center+3,text='FX',anchor='nw',fill='#d6baff')
        if self.live_lane:
            self.live_x = 12 + (self.total+1)*z
            s = p.sections[self.live_lane]
            c.create_text(self.live_x,4,anchor='nw',text='LIVE  ·  '+self.live_lane,fill=GOLD)
            wave(c,s.clip,self.live_x,35,s.bars*z,max(10,center-40),s.color)
            extent = max(extent,self.total+1+s.bars)
        c.configure(scrollregion=(0,0,24+extent*z,height))
        c.create_line(12,0,12,height,fill=GOLD,width=2,tags='head')

    def clicked(self,e):
        if self.total and self.canvas.canvasx(e.x) <= 12+self.total*self.scale:
            self.jump(max(0,min(self.total-1,int((self.canvas.canvasx(e.x)-12)/self.scale))))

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
            file = filedialog.asksaveasfilename(defaultextension='.json',filetypes=[('Arrangement','*.json')])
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
        for v, level in zip(self.faders, project.levels):
            v.set(level)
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
