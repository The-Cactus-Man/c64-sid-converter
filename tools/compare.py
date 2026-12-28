"""Jämför modulen med originalet, stämma för stämma.   python tools/compare.py låt.sid [sekunder]

Likhet 1,0 = samma tonhöjder och övertoner över tid. Tysta partier räknas inte."""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sidconvert import render, xm
from sidconvert.analyze import analyze
from sidconvert.sidfile import SidFile, capture

RATE, HOP, N = 22050, 441, 4096


def features(x):
    f = np.fft.rfftfreq(N, 1 / RATE)
    m = (f > 60) & (f < 5000)
    b = np.round(12 * np.log2(f[m] / 440)).astype(int)
    b -= b.min()
    w = np.hanning(N)
    x = np.concatenate([np.zeros(N // 2), x, np.zeros(N)])
    o = np.array([np.bincount(b, np.abs(np.fft.rfft(x[i:i + N] * w))[m]) for i in range(0, len(x) - N, HOP)])
    e = np.linalg.norm(o, axis=1)
    o = np.sqrt(o)
    return o / (np.linalg.norm(o, axis=1, keepdims=True) + 1e-9), e


def play(path, seconds):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-f", "libopenmpt", "-i", path, "-t", str(seconds), "-ac", "1",
                          "-ar", str(RATE), "-f", "s16le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.int16).astype(float)


def compare(o, x, floor):
    (A, la), (B, _) = features(o), features(x)
    la = la > floor
    best = None
    for k in range(-12, 13):
        a, b = max(k, 0), max(-k, 0)
        n = min(len(A) - a, len(B) - b)
        s = (A[a:a + n] * B[b:b + n]).sum(1)
        loud = la[a:a + n]
        r = float(s[loud].mean()) if loud.any() else 0.0
        if best is None or r > best[0]:
            best = r, k, s, loud
    r, k, s, loud = best
    if not loud.any():
        return None
    w = 5 * RATE // HOP
    return r, k * HOP / RATE * 1000, [round(float(s[i:i + w][loud[i:i + w]].mean()), 2) if loud[i:i + w].any() else None
                                      for i in range(0, len(s) - w // 2, w)]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    sid = SidFile.read(sys.argv[1])
    seconds = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    log = capture(sid, seconds=seconds + 5)
    song = analyze(sid, log)
    skip = int(song.offset / log.fps * RATE)
    alloc, sampler, cache = xm.allocate_channels, xm.instrument_samples, {}
    xm.instrument_samples = lambda i, *a: cache.setdefault(id(i), None) or cache.update({id(i): sampler(i, *a)}) or cache[id(i)]
    print(f"{sid.title}: start {song.offset / log.fps:.2f} s, steg {song.grid:.2f} rutor")
    with tempfile.TemporaryDirectory() as tmp:
        for v in (None, 0, 1, 2):
            def solo(song):
                chans = alloc(song)
                for c in chans:
                    c["notes"] = [n for n in c["notes"] if v is None or n.voice == v]
                return chans
            xm.allocate_channels = solo
            p = f"{tmp}/s.xm"
            xm.export(song, log, p, sid.model8580)
            o = render.render_log(log, len(log.regs), 44100, sid.model8580, v).astype(float)
            o = o[:len(o) // 2 * 2].reshape(-1, 2).mean(1)[skip:skip + seconds * RATE]
            if v is None:
                floor = np.percentile(features(o)[1], 90) * 0.06      # tystare än så hörs inte i mixen
            res = compare(o, play(p, seconds), floor)
            if res is None:
                print(f"  stämma {v + 1} tyst i originalet")
                continue
            r, lag, parts = res
            print(f"  {'allt    ' if v is None else f'stämma {v + 1}'} {r:.3f}  (förskjutning {lag:+.0f} ms)  per 5 s {parts}", flush=True)


main()
