"""SID:ens ADSR som styckvis linjär kurva."""
import numpy as np

RATE = [9, 32, 63, 95, 149, 220, 267, 313, 392, 977, 1954, 3126, 3907, 11720, 19532, 31251]
STEPS = [(93, 1), (54, 2), (26, 4), (14, 8), (6, 16), (0, 30)]


def fall(level, target, rate, clock):
    """[(sekunder, nivå)] från level ner till target."""
    t, pts = 0.0, [(0.0, level)]
    for brk, mul in STEPS:
        if level <= max(brk, target) and level > brk and target >= level:
            break
        if level > brk:
            to = max(brk, target)
            t += (level - to) * RATE[rate] * mul / clock
            level = to
            pts.append((t, level))
        if level <= target:
            break
    return pts


def gate_on(ad, sr, clock):
    """Kurvan medan gaten är öppen, sista punkten = sustain."""
    ta = 255 * RATE[ad >> 4] / clock
    return [(0.0, 0)] + [(ta + t, l) for t, l in fall(255, (sr >> 4) * 17, ad & 15, clock)]


def level_at(pts, t):
    return float(np.interp(t, [p[0] for p in pts], [p[1] for p in pts]))


def release(sr, level, clock):
    return fall(level, 0, sr & 15, clock) if level > 0 else [(0.0, 0)]
