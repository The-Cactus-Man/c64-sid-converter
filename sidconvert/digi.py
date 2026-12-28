"""Digi-ljud: samplingar som spelas genom att volymregistret $d418 skrivs tusentals gånger per sekund.

Strömmen klipps upp i slag, lika slag slås ihop, och varje sort får en tangent i ett trumset."""
import numpy as np

from .model import Instrument, Note, Segment
from .render import digi_sample

RATE = 8000
FIRST_KEY = 48      # C-3
KEYS = 16           # samplingar per instrument i XM


def stream(log):
    """Alla skrivningar till $d418: (cykel sedan start, värde)."""
    w = [(f * log.frame_cycles + c, v) for f, ws in enumerate(log.writes) for c, r, v in ws if r == 24]
    return np.array(w, np.int64).reshape(-1, 2)


def find_hits(w, log):
    """[(första cykel, sista cykel), ...] för varje slag."""
    nf = len(log.writes)
    t, v = w[:, 0], (w[:, 1] & 15).astype(float)
    fr = t // log.frame_cycles
    n = np.bincount(fr, minlength=nf)
    mean = np.bincount(fr, v, nf) / np.maximum(n, 1)
    act = np.sqrt(np.bincount(fr, (v - mean[fr]) ** 2, nf) / np.maximum(n, 1))
    act[n < 7] = 0                                    # vanliga volymändringar
    on = act > 0.3
    on[1:-1] |= on[:-2] & on[2:]                      # två stötar med en rutas lucka är samma slag
    starts = []
    for f in range(nf):
        if not on[f]:
            continue
        if f == 0 or not on[f - 1]:
            starts.append(f)
        elif f - starts[-1] >= 3 and act[f - 1] > 0.3 and act[f] > 1.4 * act[f - 1] and act[f] - act[f - 1] > 0.6:
            # nytt anslag innan det förra klingat ut; ligger toppen redan här började det i rutan före
            starts.append(f - 1 if f + 1 < nf and act[f + 1] <= act[f] and f - 1 - starts[-1] >= 3 else f)
    out = []
    change = np.flatnonzero(np.diff(v, prepend=v[0]) != 0)
    for k, f in enumerate(starts):
        e = f
        while e + 1 < nf and on[e + 1] and (k + 1 == len(starts) or e + 1 < starts[k + 1]):
            e += 1
        idx = change[np.searchsorted(t[change], f * log.frame_cycles):np.searchsorted(t[change], (e + 1) * log.frame_cycles)]
        if len(idx) > 6:
            a = t[idx[0]] if f == 0 or not on[f - 1] else f * log.frame_cycles
            out.append((int(a), int(t[idx[-1]]) + 1))
    return out


def shape(w, a, b, clock):
    """Slaget som vågform i 8 kHz, högst 0,15 s."""
    t = a + np.arange(int(min(b - a, 0.15 * clock) * RATE / clock)) * clock / RATE
    x = (w[np.maximum(np.searchsorted(w[:, 0], t, "right") - 1, 0), 1] & 15).astype(float)
    return x - x.mean()


def spectrum(x):
    f = np.abs(np.fft.rfft(x * np.hanning(len(x)), 2048))
    s = np.sqrt(np.add.reduceat(f, np.unique(np.geomspace(8, 1000, 70).astype(int))))
    return s / (np.linalg.norm(s) + 1e-9)


def alike(x, y):
    """1 = samma ljud. Samma vågform får klippas av olika tidigt; annars måste klang, styrka och längd stämma."""
    n = min(len(x), len(y))
    if n < 40:
        return 0.0
    a, b = x[:n], y[:n]
    c = np.fft.irfft(np.fft.rfft(a, 2 * n) * np.conj(np.fft.rfft(b, 2 * n)))
    lag = min(n, 200)
    wave = max(c[:lag].max(), c[-lag:].max()) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)
    loud = min(a.std(), b.std()) / (max(a.std(), b.std()) + 1e-9)
    same_length = max(len(x), len(y)) < 1.25 * n + 40
    return max(wave + 0.07, float(spectrum(a) @ spectrum(b)) if loud > 0.75 and same_length else 0.0)


def hit_frames(hits, log, starts):
    """Bildrutan för varje slag, lagd på närmaste anslag i stämmorna om det skiljer högst två rutor."""
    out = []
    for a, _ in hits:
        f = round(a / log.frame_cycles)
        near = min(starts, key=lambda s: abs(s - f), default=f)
        out.append(near if abs(near - f) <= 2 else f)
    return out


def add_digi(song, log, m8580, stop, hits, frames):
    w = stream(log)
    limit, kinds = 0.97, []
    shapes = [shape(w, a, b, log.clock) for a, b in hits]
    while True:                                       # [förebild, [slag]]
        kinds = []
        for i, x in enumerate(shapes):
            best = max(((alike(x, k[0]), j) for j, k in enumerate(kinds)), default=(0, 0))
            if best[0] >= limit:
                kinds[best[1]][1].append(i)
            else:
                kinds.append([x, [i]])
        if len(kinds) <= 2 * KEYS or limit < 0.7:
            break
        limit -= 0.05
    kinds.sort(key=lambda k: -len(k[1]))
    for base in range(0, len(kinds), KEYS):
        ins = Instrument(f"digi {base // KEYS + 1}", 0, 0, True, [], family=("digi",), digi=True)
        number = len(song.instruments)
        for j, (_, members) in enumerate(kinds[base:base + KEYS]):
            key = FIRST_KEY + j
            a, b = max((hits[i] for i in members), key=lambda h: h[1] - h[0])
            ins.kit.append((key, digi_sample(w, a, b, log, m8580)))
            for i in members:
                f = frames[i]
                if f < stop:
                    end = min([x for x in frames[i + 1:i + 6] if x > f] + [stop])
                    ins.notes.append(Note(3, f, end, end, [Segment(f, end, key)], inst=number))
        song.instruments.append(ins)
    return len(hits), len(kinds)
