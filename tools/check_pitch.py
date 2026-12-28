"""Jämför tonhöjden i en renderad kanal med SID-registren, ton för ton.
python tools/check_pitch.py låt.sid kanal förstaRad sistaRad"""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sidconvert import xm
from sidconvert.analyze import analyze
from sidconvert.sidfile import SidFile, capture

sys.stdout.reconfigure(encoding="utf-8")
ch, first, last = (int(x) for x in sys.argv[2:5])
sid = SidFile.read(sys.argv[1])
log = capture(sid, seconds=150)
song = analyze(sid, log)
fpr, speed, bpm = xm.tempo(song)
chan = xm.allocate_channels(song)[ch - 1]
alloc = xm.allocate_channels
xm.allocate_channels = lambda s: [c if i == ch - 1 else {**c, "notes": []} for i, c in enumerate(alloc(s))]
row = speed * 2.5 / bpm
with tempfile.TemporaryDirectory() as tmp:
    xm.export(song, log, f"{tmp}/s.xm")
    raw = subprocess.run(["ffmpeg", "-v", "error", "-f", "libopenmpt", "-i", f"{tmp}/s.xm", "-t", str((last + 2) * row),
                          "-ac", "1", "-ar", "44100", "-f", "s16le", "-"], capture_output=True, check=True).stdout
x = np.frombuffer(raw, np.int16).astype(float)
for n in chan["notes"]:
    r = song.to_step(n.start) * song.grid / fpr
    if not first <= r <= last:
        continue
    want, got = [], []
    for k in range(2, n.end - n.start - 2, 2):
        t = song.to_step(n.start + k) * song.grid / fpr * row
        c = n.curve[k]
        f0 = 440 * 2 ** ((c - 69) / 12)
        w = int(44100 * max(0.03, 5 / f0))
        s = x[int(t * 44100) - w // 2:int(t * 44100) + w // 2]
        if len(s) < w - 1 or s.std() < 3:
            continue
        F = np.abs(np.fft.rfft((s - s.mean()) * np.hanning(len(s)), 1 << 16))
        q = np.arange(len(F)) * 44100 / (1 << 16)
        m = (q > f0 / 1.25) & (q < f0 * 1.25)
        got.append(69 + 12 * np.log2(q[m][F[m].argmax()] / 440))
        want.append(c)
    if got:
        e = np.array(got) - want
        print(f"rad {r:.0f} (mönster {int(r) // 64}, rad {r % 64:.0f}){' andra tonen' if n.ghost else ''}: medelfel {e.mean() * 100:+.0f} cent, "
              f"typiskt {np.abs(e).mean() * 100:.0f}, omfång original {np.ptp(want):.1f} modul {np.ptp(got):.1f} halvtoner")
