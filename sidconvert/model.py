"""Mellanformatet. Allt är i bildrutor och MIDI-tonhöjder, oberoende av exportformat."""
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np


@dataclass
class Segment:
    """En stabil ton inom ett anslag. Fler än ett segment = bundna (legato) toner."""
    start: int
    end: int
    pitch: int                 # MIDI-ton, 60 = C-4
    slide: float = 0.0         # halvtoner som tonen glider under segmentet
    arp: tuple = ()            # extra halvtoner över pitch
    chords: list | None = None   # arpeggio som rör sig: (grundton, tillägg) för varje bildruta
    tones: object = field(default=None, repr=False)   # samma toner med exakt tonhöjd, lägst först, per bildruta
    bend: bool = False         # tonen rör sig långsamt utan att vara ett rent glid: följ kurvan


@dataclass
class Note:
    voice: int
    start: int
    gate_off: int
    end: int                   # när stämman tas över av nästa anslag
    segments: list
    vib_depth: float = 0.0     # +/- halvtoner
    vib_period: float = 0.0    # bildrutor
    inst: int = -1
    vib_shift: float = 0.0     # vibratots mittpunkt, halvtoner från tonen
    vib_from: int = 0          # bildrutor där vibratot pågår
    vib_to: int = 0
    curve: object = field(default=None, repr=False)   # tonhöjd per bildruta från start
    level: float = 1.0         # volym fram till level_to
    level_to: int = 0
    gain: float = 1.0          # hela tonens volym mot instrumentets
    ghost: bool = False        # andra tonen när stämman växlar mellan två kurvor varannan ruta
    env: tuple = ()            # tonens egen (AD, SR) när den skiljer sig från instrumentets
    raw: object = field(default=None, repr=False)     # för en sådan ton: verklig tonhöjd per bildruta, med växlingen kvar


@dataclass
class Instrument:
    name: str
    ad: int
    sr: int
    drum: bool
    program: list = field(repr=False)  # per bildruta: (ctrl, pulsbredd, cutoff, reso, läge/volym, frekvens)
    notes: list = field(repr=False, default_factory=list)
    vib_depth: float = 0.0
    vib_period: float = 0.0
    digi: bool = False         # samplat ljud från volymregistret; kit = [(MIDI-tangent, ljud), ...]
    attack: int = 0            # så många rutor brus eller knäpp inleder varje ton, sedan kommer själva tonen
    held: int = -1             # index för varianten utan anslag, som tar över när ett arpeggio byter läge
    source: object = field(default=None, repr=False)   # för en sådan variant: instrumentet den kommer från
    family: tuple = ()         # samma vågform och ADSR; delar kanal
    kit: list = field(repr=False, default_factory=list)  # trumset: [(MIDI-tangent, förlopp), ...]


@dataclass
class Song:
    title: str
    author: str
    fps: float
    grid: float                # bildrutor per rytmiskt steg i snitt, ofta ett bråktal
    beat_frames: list = field(repr=False)   # taktkarta: bildruta ...
    beat_steps: list = field(repr=False)    # ... och motsvarande steg
    steps: float = 0           # låtens längd i steg
    length: int = 0            # låtens längd i bildrutor
    ending: str = ""           # varför låten slutar där den gör
    loop_step: int | None = None  # steg att gå tillbaka till
    layout: str = "voice"      # "voice" = ett spår per SID-stämma, "instrument" = ett per instrument, "sound" = ett per ljudfamilj
    sweeps: bool = True        # svep i pulsbredd och filter som automation, i format som kan det
    instruments: list = field(default_factory=list)

    @property
    def offset(self):
        return self.beat_frames[0]

    @staticmethod
    def _map(x, xs, ys, slope):
        if x <= xs[0]:
            return ys[0] + (x - xs[0]) * slope
        if x >= xs[-1]:
            return ys[-1] + (x - xs[-1]) * slope
        return float(np.interp(x, xs, ys))

    def to_step(self, frame):
        return self._map(frame, self.beat_frames, self.beat_steps, 1 / self.grid)

    def to_frame(self, step):
        return self._map(step, self._first_steps[0], self._first_steps[1], self.grid)

    @cached_property
    def _first_steps(self):
        first = {}
        for f, s in zip(self.beat_frames, self.beat_steps):
            first.setdefault(s, f)
        return list(first), list(first.values())
