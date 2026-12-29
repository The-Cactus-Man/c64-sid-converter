"""Svep i pulsbredd och filter, som ett värde m mellan 0 och 1 per bildruta i stället för inlåst i samplingen.

Några lägen blir var sin stillastående klang (lager) och svepet tonar mellan dem. Med två lager är vikterna 1-m och m.
Med tre är de (1-m)², m(1-m) och m², som bara kräver att m multipliceras, och det mittersta lagret är valt så
att blandningen blir exakt mittlägets klang när m är 0,5."""
from dataclasses import dataclass, field
from itertools import product

import numpy as np

from .render import TOP, Sample, fade_in, instrument_samples, plain, tone_sample

AUDIBLE = 0.12                 # så mycket måste klangen skilja från en stillastående för att svepet ska tas med
BETTER = 0.8                   # så stor del av skillnaden får högst vara kvar med svepet, och för ett tredje lager
MIX = np.linspace(0, 1, 26)


@dataclass
class Sweep:
    name: str
    axis: int                  # 0 = pulsbredd, 1 = cutoff
    values: tuple              # registervärdet för varje lager, två eller tre
    shifts: tuple              # så många perioder ska lagret flyttas för att ligga i fas med det första
    curve: np.ndarray = field(repr=False)   # m för varje bildruta i låten

    @property
    def weights(self):
        """För varje lager: 1 betyder m och 0 betyder 1-m, multiplicerade med varandra."""
        return ((0,), (1,)) if len(self.values) == 2 else ((0, 0), (0, 1), (1, 1))


def _period(ins, midi, log, m8580, at):
    x, rate, (s, _) = tone_sample(ins, midi, log, m8580, at)
    return x[s:s + round(rate / (440 * 2 ** ((midi - 69) / 12)))]


def _likest(a, b):
    """Så många samplingar ska b flyttas fram för att likna a mest."""
    return int(np.argmax(np.fft.irfft(np.conj(np.fft.rfft(a)) * np.fft.rfft(b), len(a))))


def _middle(a, c, b):
    return 4 * c - a - b


def _blend(parts):
    """Blandningen för varje m i MIX."""
    m = MIX[:, None]
    if len(parts) == 2:
        return (1 - m) * parts[0] + m * parts[1]
    a, c, b = parts
    return (1 - m) ** 2 * a + m * (1 - m) * _middle(a, c, b) + m ** 2 * b


def _best(tones, goal, shifts):
    """(återstående skillnad, m för varje klang i goal, förskjutningar) för den bästa av förskjutningarna."""
    n = len(tones[0])
    size = np.linalg.norm(goal, axis=1)
    parts = [np.fft.rfft(x)[1:33] for x in tones]
    turn = 2j * np.pi * np.arange(1, len(parts[0]) + 1)
    best = None
    for s in shifts:
        tries = np.abs(_blend([p * np.exp(turn * round(k * n) / n) for p, k in zip(parts, s)]))
        miss = np.sqrt(np.maximum(0, (tries ** 2).sum(1) - 2 * goal @ tries.T + (size ** 2)[:, None])) / size[:, None]
        x = miss.min(1).mean()
        if best is None or x < best[0]:
            best = x, np.maximum.accumulate(MIX[miss.argmin(1)]), s
    return best


def _spectrum(x):
    return np.abs(np.fft.rfft(x))[1:33]


def _values(ins, log, wave):
    """(pulsbredd, cutoff) för varje bildruta där instrumentet klingar, annars NaN. Och vilka rutor som är före släppet."""
    out = np.full((len(log.regs), 2), np.nan)
    held = np.zeros(len(log.regs), bool)
    for n in sorted(ins.notes, key=lambda n: n.start):
        x = log.regs[n.start:n.end].astype(int)
        o = 7 * n.voice
        pw = x[:, o + 2] | (x[:, o + 3] & 15) << 8
        if wave & 0xF0 == 0x40:
            pw = np.minimum(pw, 4096 - pw)
        ok = np.flatnonzero(x[:, o + 4] & 0xF6 == wave)
        out[n.start + ok, 0] = pw[ok]
        out[n.start + ok, 1] = (x[:, 21] & 7 | x[:, 22] << 3)[ok]
        held[n.start:max(n.gate_off, n.start + 1)] = True
    return out, held


def find_sweeps(ins, log, m8580):
    if ins.drum or ins.digi or not ins.notes:
        return []
    still = plain(ins.program, ins.attack, ins, log)[-1]
    wave, usual = still[0] & 0xF6, still[1:3]
    values, held = _values(ins, log, wave)
    midi = min(TOP, max(24, int(np.median([s.pitch for n in ins.notes for s in n.segments]))))
    grid = [k / 32 for k in range(32)]
    out = []
    for axis, name, on, least in ((0, "Pulse width", wave & 0x40, 64),
                                  (1, "Filter cutoff", still[3] & 8 and still[4] & 0x70, 32)):
        v = values[:, axis]
        now = v[held & ~np.isnan(v)]
        if not on or not len(now):
            continue
        if axis == 0:
            v, now = np.clip(v, 256, 3840), np.clip(now, 256, 3840)     # som i plain
        marks = np.unique(np.percentile(now, range(5, 100, 10)).astype(int))
        if marks[-1] - marks[0] < least:
            continue
        tones = [_period(ins, midi, log, m8580, (int(m), usual[1]) if axis == 0 else (usual[0], int(m))) for m in marks]
        goal = np.array([_spectrum(t) for t in tones])
        middle = _spectrum(_period(ins, midi, log, m8580, usual))
        still_miss = np.mean(np.linalg.norm(goal - middle, axis=1) / np.linalg.norm(goal, axis=1))
        if still_miss < AUDIBLE:
            continue
        mid = int(np.argmin(np.abs(marks - (marks[0] + marks[-1]) / 2)))
        pick = None
        for use in ((0, -1), (0, mid, -1)):
            if len(use) == 3 and (not 0 < mid < len(marks) - 1 or out):      # tre lager bara åt ett håll
                continue
            parts = [tones[i] for i in use]
            # filtrets fas beror på tonhöjden, så där räknas läget om för varje sampling (se layers)
            shifts = ([(0, *s) for s in product(grid, repeat=len(use) - 1)] if axis == 0
                      else [tuple(_likest(tones[0], x) / len(x) for x in parts)])
            miss, mix, s = _best(parts, goal, shifts)
            if miss <= BETTER * (pick[0] if pick else still_miss):
                pick = miss, mix, s, tuple(int(marks[i]) for i in use)
        if not pick:
            continue
        _, mix, shifts, use = pick
        known = np.flatnonzero(~np.isnan(v))             # mellan tonerna ligger värdet kvar
        filled = v[known[np.clip(np.searchsorted(known, np.arange(len(v)), "right") - 1, 0, None)]]
        out.append(Sweep(name, axis, use, shifts, np.interp(filled, marks, mix)))
    return out


def layers(ins, sweeps, log, m8580):
    """[(vikter för varje svep, samplingar), ...]. Alla lager är lika långa och i fas med varandra."""
    if not sweeps:
        return [((), instrument_samples(ins, log, m8580))]
    usual = plain(ins.program, ins.attack, ins, log)[-1][1:3]
    raw = {}
    for c in product(*(range(len(w.values)) for w in sweeps)):
        at = list(usual)
        for k, w in zip(c, sweeps):
            at[w.axis] = w.values[k]
        raw[c] = instrument_samples(ins, log, m8580, at=tuple(at))
    for z, ref in enumerate(list(raw[(0,) * len(sweeps)])):
        n = round(ref.rate / (440 * 2 ** ((ref.root - 69) / 12)))
        start, length = ref.loop
        a = ref.data[start:start + n]
        last = max(raw[c][z].loop[0] for c in raw)       # slingorna kan börja olika sent
        for c in raw:
            s = raw[c][z]
            start = s.loop[0]
            k = sum(round(w.shifts[i] * n) for i, w in zip(c, sweeps) if w.axis == 0)
            if any(i and w.axis == 1 for i, w in zip(c, sweeps)):
                k += _likest(a, np.roll(s.data[start:start + n], -k))
            k %= n
            # rulla ut slingan, så att alla lager får samma längd
            x = np.concatenate([s.data, np.resize(s.data[start:start + length], last - start + k)])[k:]
            if last > s.rate * 0.001:
                x = fade_in(x.copy(), s.rate)
            raw[c][z] = Sample(x, s.rate, s.root, s.lo, s.hi, (last, length))
    for i, w in enumerate(sweeps):
        if len(w.values) == 3:
            for c in [c for c in raw if c[i] == 1]:
                a, b = (raw[c[:i] + (k,) + c[i + 1:]] for k in (0, 2))
                for s, x, y in zip(raw[c], a, b):
                    s.data = _middle(x.data, s.data, y.data)
    return [(tuple(w.weights[k] for k, w in zip(c, sweeps)), samples) for c, samples in raw.items()]


def simplify(points, tol=0.02):
    """Ta bort punkter som ligger på en rät linje mellan sina grannar."""
    t, v = np.array(points, float).T
    keep, todo = {0, len(t) - 1}, [(0, len(t) - 1)]
    while todo:
        a, b = todo.pop()
        if b - a < 2:
            continue
        d = np.abs(v[a:b + 1] - np.interp(t[a:b + 1], (t[a], t[b]), (v[a], v[b])))
        i = int(d.argmax())
        if d[i] > tol:
            keep.add(a + i)
            todo += [(a, a + i), (a + i, b)]
    out = [points[i] for i in sorted(keep)]
    return out[:1] if len(out) == 2 and abs(out[0][1] - out[1][1]) <= tol / 2 else out
