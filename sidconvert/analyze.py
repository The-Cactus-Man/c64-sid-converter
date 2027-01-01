"""Registerlogg -> noter, instrument, rutnät och slinga."""
from collections import Counter, defaultdict
from math import ceil

import numpy as np

from . import digi, envelope
from .model import Instrument, Note, Segment, Song
from .xm import PATTERN, tempo

JUMP = 0.8          # halvtoner på en ruta som räknas som ny ton
MAX_PROGRAM = 150   # så många rutor av ett instruments förlopp sparas
KIT_BASE = 48       # C-3, första tangenten i ett trumset
MAX_EFFECT = 600    # för effektljud som spelas in rakt av


def wave_name(ctrls):
    names = []
    for c in ctrls:
        w = "+".join(n for b, n in ((16, "tri"), (32, "saw"), (64, "pulse"), (128, "noise")) if c & b)
        w += (" ring" if c & 4 else "") + (" sync" if c & 2 else "")
        if w and w not in names:
            names.append(w)
    return "/".join(names[:3])


def moving_arpeggio(q):
    """Arpeggio vars toner glider eller byter läge under tiden. Ger (grundton, tillägg) per ruta
    och tonernas exakta höjd per ruta, annars (None, None)."""
    for m in range(2, 7):
        if len(q) < 4 * m or (np.abs(q[m:] - q[:-m]) < 0.9).mean() < 0.9:
            continue
        t = np.arange(len(q))
        # varje ton i ackordet hålls tills den kommer tillbaka; anslagets första varv räknas inte som rörelse
        curves = np.array([q[k + m * np.maximum((t - k) // m, 0)] for k in range(m)])
        if max(np.ptp(c[2 * m:]) for c in curves) < 0.75:
            return None, None                      # stilla: vanligt arpeggio
        out = []
        for lv in np.round(curves.T).astype(int):
            tones = sorted(set(lv.tolist()))
            if len(tones) > 3 or tones[-1] - tones[0] > 15:
                return None, None
            out.append((tones[0], tuple(x - tones[0] for x in tones[1:])))
        # mellan två varv glider tonen jämnt om steget är litet eller rörelsen fortsätter åt samma håll,
        # annars är det ett hopp och tonen hålls som ovan
        exact = curves.copy()
        for k in range(m):
            at = np.arange(k, len(q), m)
            step = np.pad(np.diff(q[at]), 1)
            for i in range(len(at) - 1):
                before, here, after = step[i:i + 3]
                near = max(before * np.sign(here), after * np.sign(here))
                if abs(here) < 0.9 or abs(here) < 2.5 and near > 0.25 * abs(here):
                    exact[k, at[i]:at[i + 1]] = np.linspace(q[at[i]], q[at[i + 1]], m, endpoint=False)
        return out, np.sort(exact, axis=0).T
    return None, None


def fast_glide(q):
    """Snabbt fall eller snabb stigning som stannar: (första rörliga rutan, rutan där den är framme), annars None."""
    d = np.diff(q)
    moving = np.flatnonzero(np.abs(d) > 0.3)
    if len(moving) < 3 or np.ptp(np.sign(d[moving])):
        return None
    s, e = int(moving[0]), int(moving[-1]) + 1
    return (s, e) if len(moving) >= 0.8 * (e - s) else None


def four_tones(q, lv):
    """Arpeggio med fyra toner som går runt."""
    top = Counter(lv.tolist()).most_common(4)
    if len(top) < 4 or max(top)[0] - min(top)[0] > 15:
        return False
    return (top[3][1] >= max(1, 0.12 * len(q)) and sum(c for _, c in top) >= 0.85 * len(q)
            and max((np.abs(np.diff(x)) > 0.9).mean() for x in (q, q[::2], q[1::2])) > 0.6)


def tuning(pitches, found):
    """Hur långt från A = 440 Hz låten är stämd, i halvtoner. Noll om stämmorna inte är överens.
    En stämma med trummor eller mycket glid säger inget och räknas inte."""
    votes = []
    for v, p in enumerate(pitches):
        heard = np.concatenate([p[a:b] for w, a, b, _ in found if w == v] or [np.zeros(0)])
        if len(heard):
            mean = np.exp(2j * np.pi * heard).mean()
            if abs(mean) > 0.8:
                votes.append(mean * len(heard))
    if not votes or abs(sum(votes)) < 0.8 * sum(map(abs, votes)):
        return 0.0
    off = float(np.angle(sum(votes)) / 2 / np.pi)
    return off if abs(off) > 0.1 else 0.0


def bound_run(q):
    """En löpning av bundna toner: de hålls några rutor var och går inte runt som ett arpeggio."""
    ends = np.flatnonzero(np.abs(np.diff(q)) > JUMP) + 1
    held = np.diff(np.r_[0, ends, len(q)])
    around = max((float((np.abs(q[m:] - q[:-m]) < 0.9).mean()) for m in range(2, min(24, len(q) // 2) + 1)), default=0)
    return held[held >= 4].sum() > 0.5 * len(q) and around < 0.75


def opening_glide(q):
    """Antal rutor för ett snabbt glid i tonens början, som sedan stannar. 0 om det inte finns något."""
    d = np.diff(q[:12])
    way, k = np.sign(d[0]) if len(d) else 0, 0
    while way and k < len(d) and d[k] * way > 0.15:
        k += 1
    even = k >= 3 and np.abs(d[:k]).max() < 2.5 and abs(q[k] - q[0]) > 1.5
    return k if even and len(q) - k >= 3 and np.ptp(q[k:k + 3]) < 0.5 else 0


def new_levels(p, s):
    """Dela ett segment där tonen glider till ett nytt läge och stannar, fast ett svaj gjorde att det såg ut som vibrato."""
    q = p[s.start:s.end]
    if s.slide or s.arp or s.chords or len(q) < 14 or slow_or_short(q) == "bend":
        return [s]
    near = np.lib.stride_tricks.sliding_window_view(np.pad(q, 4, mode="edge"), 9)
    mid = (near.max(axis=1) + near.min(axis=1)) / 2           # mitten av svajet, inte toppen
    out, at, now = [], 0, s.pitch
    while True:
        i = next((k for k in range(at, len(q) - 5) if np.abs(mid[k:k + 6] - now).min() > 1.4 and np.ptp(mid[k:k + 6]) < 0.35), None)
        if i is None:
            break
        still = [k for k in range(at, i) if abs(q[k] - now) < 0.5]
        a = still[-1] if still else at
        rest = float(np.median(mid[i:i + 6]))
        b = next((k for k in range(a + 1, len(q)) if abs(q[k] - rest) < 0.5), len(q) - 1)
        if a > at:
            out.append(Segment(s.start + at, s.start + a, now))
        out.append(Segment(s.start + a, s.start + b, now, float(q[b] - q[a])))
        at, now = b, int(round(rest))
    return out + [Segment(s.start + at, s.end, now)]


def land(p, segs):
    """Noten är läget där tonen stannar, inte där den råkar vara i första rutan. Ett glid som går över i
    vibrato landar på svajets mitt."""
    for s in segs:
        held = p[s.start:s.end]
        if len(held) >= 5 and not (s.slide or s.arp or s.chords):
            rest = float(np.median(held))
            if (np.abs(held[2:] - rest) < 0.15).all():
                s.pitch = int(round(rest))
    for before, s in zip(segs, segs[1:]):
        held = p[s.start:s.end]
        if before.slide and not (s.slide or s.arp or s.chords) and np.ptp(held) < 1.6:
            s.pitch = int(round(float(held.max() + held.min()) / 2))
    return segs


def split_segments(p, a, b):
    """Dela tonen i stabila segment, glid och arpeggion. p är tonhöjd per ruta."""
    q = p[a:b]
    d = np.diff(q)
    big = np.abs(d) > JUMP
    # ett arpeggio som stannar på en lång ton
    jumps = np.flatnonzero(big)
    if len(jumps) >= 6:
        stop = int(jumps[-1]) + 1
        ups = int((d[jumps] > 0).sum())
        if (len(jumps) >= stop / 3 and len(q) - stop >= max(12, stop / 2)
                and min(ups, len(jumps) - ups) >= len(jumps) / 4):
            head = split_segments(p, a, a + stop)
            if np.median(q[stop:]) < 0:               # frekvensen nollad: tyst, ingen ny ton
                return head
            return head + split_segments(p, a + stop, b)
    # arpeggio: många hopp tätt
    if big.sum() >= 3 and big.sum() >= len(q) / 6 and len(q) >= 4:
        glide = fast_glide(q)
        if glide:
            s, e = glide
            segs = [Segment(a, a + s, int(round(q[0])))] if s else []
            segs.append(Segment(a + s, a + e, int(round(q[s])), float(q[e] - q[s])))
            if e < len(q):
                segs.append(Segment(a + e, b, int(round(float(np.median(q[e:]))))))
            return segs
        if not bound_run(q):
            chords, tones = moving_arpeggio(q)
            if chords:
                return [Segment(a, b, *(chords[0][0], 0.0, chords[0][1]), chords, tones)]
            lv = np.round(q).astype(int)
            common = [x for x, c in Counter(lv.tolist()).most_common(4 if four_tones(q, lv) else 3)
                      if c >= max(1, len(q) * 0.12)]
            common = common or [int(np.median(lv))]
            base = min(common)
            # en kort ton mitt emellan två halvtoner kan avrundas åt båda hållen: det är ingen egen ton
            height = {x: float(np.median(q[lv == x])) for x in common if (lv == x).any()}
            off = tuple(sorted(x - base for x in common if 0 < x - base <= 15
                               and (len(q) > 12 or height.get(x, x) - height.get(base, base) > 0.8)))
            if len(off) == 2:                             # samma turordning som i SID:en
                after = Counter(zip(lv[:-1].tolist(), lv[1:].tolist()))
                if after[base, base + off[1]] > after[base, base + off[0]]:
                    off = off[::-1]
            return [Segment(a, b, base, 0.0, off)]
    k = opening_glide(q)
    if k:
        return land(p, [Segment(a, a + k, int(round(q[0])), float(q[k] - q[0]))] + split_segments(p, a + k, b))
    segs, s = [], 0
    n = len(q)
    while s < n:
        base = int(round(q[s]))
        e = s + 1
        run = s                       # början på nuvarande monotona följd
        slide_from = None
        turns = 0
        while e < n:
            if big[e - 1]:
                break
            if e - 1 > run and np.sign(d[e - 1]) != np.sign(d[e - 2]):
                if slide_from is not None:
                    w = e - 1 - slide_from
                    back = q[e:e + 2 * w + 2]
                    if turns < 1 and (len(back) < 2 or np.abs(back - q[slide_from]).min() > 0.35):
                        break
                    slide_from = None             # vänder tillbaka: vibrato, inte glid
                turns += 1
                run = e - 1
            if (slide_from is None and abs(q[e] - base) > 0.7
                    and abs(q[e] - q[run]) > 0.7 and e - run >= 3):
                slide_from = run
            e += 1
        if slide_from is not None and turns >= 3 and abs(q[slide_from] - base) < 0.95 and abs(q[e - 1] - base) < 1.2:
            slide_from = None                     # vibrato som klipps av mitt i en sväng
        if slide_from is None:
            segs.append(Segment(a + s, a + e, base))
        else:
            if slide_from > s:
                segs.append(Segment(a + s, a + slide_from, base))
            segs.append(Segment(a + slide_from, a + e, base, float(q[e - 1] - q[slide_from])))
        s = e
    # glid direkt efter en ton hör ihop med den: markera som fortsättning med samma pitch
    return [x for s in land(p, segs) for x in new_levels(p, s)]


def two_curves(p, a, b):
    """Spelare kan låta en stämma växla mellan två toner varannan ruta, t.ex. en som vibrerar och en
    som faller. Ger (kurva 1, kurva 2, slutruta) med den lugnaste kurvan först, annars None."""
    q = p[a:b]
    n = 1
    while n + 2 < len(q) and abs(q[n + 1] - q[n - 1]) < JUMP and abs(q[n + 2] - q[n]) < JUMP:
        n += 1
    n += 1
    gap = np.abs(q[1:n] - q[:n - 1])
    if n < 16 or gap.max() < 1.5:
        return None
    last = int(np.flatnonzero(gap > 0.4)[-1]) + 2     # växlingen slutar när kurvorna gått ihop
    if last < 16:
        return None
    t = np.arange(last)
    c = [np.interp(t, t[k::2], q[:last][k::2]) for k in (0, 1)]
    if np.std(c[0] - c[1]) < 0.7:
        return None                                    # fast intervall: arpeggio
    c.sort(key=np.ptp)
    return c[0], c[1], a + last


def siren(p, a, b):
    """Som two_curves, men för en ton som faller eller stiger flera oktaver varannan ruta medan den andra
    svänger så brett att den ser ut att hoppa. Ger (den andra kurvan, sirenen, slutruta) eller None."""
    q = p[a:b]
    if len(q) < 24:
        return None
    f = 2.0 ** (q / 12)
    for k in (0, 1):
        i = np.arange(k, len(q), 2)
        d = np.diff(f[i])
        way = np.sign(d[:8].sum())
        stop = np.flatnonzero(d * way <= 0)
        n = int(stop[0]) + 1 if len(stop) else len(i)
        if not way or n < 12 or abs(q[i[n - 1]] - q[k]) < 7 or np.abs(d[:n - 1]).max() > 4 * np.abs(d[:n - 1]).mean():
            continue
        last = int(i[n - 1]) + 1
        t = np.arange(last)
        other = t[1 - k::2]
        # en ruta där spelaren inte hann växla står kvar på sirenen
        other = other[[j == 0 or abs(q[j] - q[j - 1]) > 1e-6 for j in other]]
        level = q[other]
        if len(other) > 1 and other[0] == 0 and abs(q[0] - np.median(q[other[1:]])) > 5:
            level[0] = q[other[1:]].min()         # sirenen börjar någon annanstans än tonen
        while last < len(q) and abs(q[last] - q[last - 1]) < 1e-6:
            last += 1
        if len(other) < 8 or np.ptp(level) > 5 or np.abs(level - np.interp(other, i[:n], q[i[:n]])).max() < 7:
            continue
        t = np.arange(last)
        return np.interp(t, other, level), np.interp(t, i[:n], q[i[:n]]), a + last
    return None


def wide_vibrato(p, a, b):
    """Ett vibrato med så stora steg att de liknar hoppen i ett arpeggio. Stegen upp eller ner är då minst
    tre och lika stora i frekvens, minst två hela varv. Djupet får ändras under tonen."""
    d = np.diff(2.0 ** (p[a:b] / 12))
    if len(d) < 16 or np.abs(np.diff(p[a:b])).max() <= JUMP or np.ptp(p[a:b]) > 5:
        return False
    moves = d[np.abs(d) > 0.05 * np.abs(d).max()]
    if len(moves) < 0.6 * len(d):
        return False
    runs = np.split(moves, np.flatnonzero(np.diff(np.sign(moves))) + 1)
    even = [len(x) for x in runs if len(x) >= 3 and np.ptp(x) < 0.1 * np.abs(x).mean()]
    return len(even) >= 4 and sum(even) >= 0.9 * len(moves) and max(even) - min(even) <= 1


def tonal_line(p, ctrl, a, b):
    """Letar efter en vanlig ton bakom brus: en bas med slag i, eller en melodi där varannan ruta är brus.
    Ger (inledande slagrutor, brus även senare, tonhöjd per ruta med bruset borttaget) eller None."""
    heard = np.flatnonzero(ctrl & 0xF0)
    n = int(heard[-1]) + 1 if len(heard) else 0
    tone = ((ctrl & 0x70) > 0) & ((ctrl & 0x80) == 0)
    for k in range(min(6, n)):
        idx = np.flatnonzero(tone[k:n]) + k
        if len(idx) < max(4, 0.3 * (n - k)):
            return None
        q = p[a + idx]
        if np.abs(q - np.median(q)).max() < 1.3 and np.median(q) > 12:
            if k and tone[k - 1] and abs(p[a + k - 1] - q[0]) < 2.5:
                return None                           # tonen faller: en tom eller bastrumma
            line = np.interp(np.arange(b - a), idx, q)
            return k, bool((ctrl[k:n] & 0x80).any()), line
    return None


def unplayable(p, segs, a, b):
    """Sant om tonhöjden hoppar så vilt att noter och arpeggio inte kan återge den."""
    if b - a < 6 or len(segs) != 1 or np.abs(np.diff(p[a:b])).max() <= JUMP:
        return False
    s = segs[0]
    b = min(b, s.end)
    if s.chords:
        return False
    levels = np.array([0, *s.arp]) + s.pitch
    miss = np.abs(p[a:b, None] - levels).min(axis=1) > 0.7
    return miss.mean() > 0.4


def vibrato(p, seg):
    q = p[seg.start:seg.end]
    if len(q) < 10 or seg.slide or seg.arp:
        return 0.0, 0.0
    q = q - q.mean()
    depth = (q.max() - q.min()) / 2
    if depth < 0.03:
        return 0.0, 0.0
    # perioden = första toppen i autokorrelationen
    ac = [float(np.dot(q[:-k], q[k:]) / (np.linalg.norm(q[:-k]) * np.linalg.norm(q[k:]) + 1e-9))
          for k in range(1, len(q) // 2 + 1)]
    for i in range(1, len(ac) - 1):
        if ac[i] > 0.6 and ac[i] >= ac[i - 1] and ac[i] >= ac[i + 1]:
            return float(depth), i + 1
    return 0.0, 0.0


def same_wave(p, seg, n):
    """Sant om segmentet svänger som tonens vibrato."""
    q = p[seg.start:seg.end]
    if seg.slide or seg.arp or seg.chords or len(q) < 0.75 * n.vib_period:
        return False
    depth, period = vibrato(p, seg)
    if depth:
        return abs(depth / n.vib_depth - 1) < 0.35 and abs(period - n.vib_period) <= 1
    return len(q) < 2.5 * n.vib_period and abs(np.ptp(q) / 2 / n.vib_depth - 1) < 0.35 and bool(turning_points(q, n.vib_depth))


def turning_points(q, least=0.1):
    """Rutor där tonhöjden vänder. Rörelser under least halvtoner räknas inte."""
    out, top, low, up = [], 0, 0, None
    for i in range(1, len(q)):
        if q[i] > q[top]:
            top = i
        if q[i] < q[low]:
            low = i
        if up is not False and q[top] - q[i] > least:
            if up:
                out.append(top)
            up, low = False, i
            top = i
        elif up is not True and q[i] - q[low] > least:
            if up is False:
                out.append(low)
            up, top = True, i
            low = i
    return out


def slow_or_short(q):
    """En rörelse som varken är glid eller ett vibrato som hinner upprepas.
    "bend" för långsamma böjar, (djup, period) för en eller ett par jämna vibratosvängar, annars None."""
    if len(q) < 4 or np.ptp(q) < 0.4 or np.abs(np.diff(q)).max() > JUMP:
        return None
    t = turning_points(q)
    if len(t) < 2 or min(np.diff(t)) >= 10:
        # en vändning nära kanten är början på ett kort vibrato, inte en böj
        return "bend" if not t or min([t[0], len(q) - t[-1], *np.diff(t)]) >= 8 else None
    gaps, size = np.diff(t), np.abs(np.diff(q[t]))
    if gaps.max() > 1.7 * gaps.min() or size.max() > 1.7 * size.min():
        return None
    return float(size.max() / 2), int(round(2 * gaps.mean()))


def wave(q):
    """Jämn svängning genom hela tonen: (mittpunkt, djup, period), annars None. Minst en topp och en dal krävs."""
    span = float(np.ptp(q)) if len(q) >= 8 else 0
    if not 0.6 <= span <= 2.6 or np.abs(np.diff(q)).max() > JUMP:
        return None
    move = np.flatnonzero(np.abs(np.diff(q)) > 0.02)
    way = np.sign(np.diff(q)[move])
    turn = np.flatnonzero(way[1:] != way[:-1])
    if len(turn) < 2:
        return None
    at = (move[turn] + 1 + move[turn + 1]) / 2            # en platt topp räknas från mitten
    ends = q[move[turn] + 1]
    half = np.diff(at)
    if np.abs(np.diff(ends)).min() < 0.75 * span or np.ptp(half) > max(2, 0.35 * half.mean()):
        return None
    return float(q.max() + q.min()) / 2, span / 2, float(2 * half.mean())


def free_vibrato(found, r, pitches):
    """Vibraton som löper vidare oberoende av anslagen. Tonen är då mittpunkten, inte höjden i första rutan.
    Känns igen på att samma ljud börjar på olika ställen i svängningen. Ger {(stämma, start): wave}."""
    groups = defaultdict(dict)
    for v, a, off, b in found:
        w = None if (r[a:b, 7 * v + 4] & 0x80).any() else wave(pitches[v][a:b])
        if w:
            groups[(v, *r[min(a + 1, b - 1), 7 * v + 5:7 * v + 7].tolist())][v, a] = w
    out = {}
    for notes in groups.values():
        begin = [(pitches[v][a] - w[0]) / w[1] for (v, a), w in notes.items()]
        if len(notes) >= 4 and max(begin) - min(begin) > 0.7:
            out.update(notes)
    return out


def volume_steps(notes, keys, log):
    """Låtar som ändrar volymen ton för ton via sustain i ADSR:en: samma instrument med olika volym, inte flera
    instrument. Kräver minst tre nivåer av samma ljud i samma stämma. Ändrar keys och tonernas gain."""
    groups = defaultdict(list)
    for i, (n, k) in enumerate(zip(notes, keys)):
        groups[(n.voice, *k[:2], k[2] & 15, *k[3:])].append(i)
    for members in groups.values():
        levels = {keys[i][2] >> 4 for i in members}
        if len(levels) < 3:
            continue
        top = max(levels) << 4
        for i in members:
            n, k = notes[i], keys[i]
            t = np.linspace(0, max(n.gate_off - n.start, 1) / log.fps, 24)
            mine, full = (np.mean([envelope.level_at(envelope.gate_on(k[1], sr, log.clock), x) for x in t])
                          for sr in (k[2], top | k[2] & 15))
            n.gain = min(1.0, max(0.02, float(mine / max(full, 1))))
            keys[i] = (*k[:2], top | k[2] & 15, *k[3:])


def find_grid(onsets):
    """Följ takten från anslag till anslag. Ger (bildrutor per steg, bildrutor, steg).

    Många spelare växlar mellan t.ex. 5 och 6 rutor per steg, och stämmorna kan ligga en ruta isär.
    Därför räknas varje avstånd om till hela steg i stället för att jämföras med ett fast rutnät."""
    on = sorted(set(onsets))
    d = np.diff(on)
    ok = []
    for g in np.arange(3, 64, 0.05):
        near = d[d < 6.5 * g]
        if len(near) < 0.5 * len(d) or not len(near):
            continue
        err = np.abs(near - g * np.round(near / g))
        # på täta rutnät hamnar nästan allt inom en ruta av en slump: där måste felet vara litet på riktigt
        good = (err <= 1.0).mean() >= 0.85 if g >= 5 else (err <= 1.0).mean() >= 0.9 and err.mean() < 0.18 * g
        if good and (near > g / 2).mean() > 0.3:
            ok.append((float(g), float(err.mean())))
    if not ok:
        return 1.0, list(on), [f - on[0] for f in on]
    top = max(g for g, _ in ok)
    g = min((x for x in ok if x[0] >= 0.85 * top), key=lambda x: x[1])[0]
    even = steady(on, g)
    if even:
        return even
    for _ in range(3):
        frames, steps = [on[0]], [0]
        group = on[0]                             # första anslaget i det aktuella steget
        for f in on[1:]:
            x = (f - group) / g
            k = round(x)
            tol = min(2.4, 0.4 * g)               # enstaka toner kan komma ett par rutor sent
            if abs(x - k) * g > tol or (k == 0 and f - group > 1):              # mellan stegen: halvsteg om det stämmer, annars exakt
                half = round(x * 2) / 2
                k = half if abs(x - half) * g <= tol and x >= 0.25 else x
            frames.append(f)
            steps.append(steps[-1] + k)
            if k:
                group = f
        steps = realign(steps)
        # tempot räknas bara på hela steg, så att fritt spelade partier inte drar iväg det
        whole = [(b - a, y - x) for a, b, x, y in zip(frames, frames[1:], steps, steps[1:])
                 if abs(y - x - round(y - x)) < 1e-6 and abs((b - a) - (y - x) * g) <= min(1.5, 0.3 * g)]
        if sum(k for _, k in whole):
            g = sum(d for d, _ in whole) / sum(k for _, k in whole)
    return g, frames, steps


def steady(on, g):
    """Helt jämnt tempo: läget räknas från låtens början i stället för från förra anslaget, så att
    avrundningar inte samlas. Fasen följer med långsamt om musiken förskjuts någon ruta."""
    k = round(g)
    if abs(g - k) > 0.15:
        return None
    f = np.array(on)
    phase = float(np.bincount(f[:200] % k, minlength=k).argmax())
    first, steps, miss = phase, [], 0
    for x in f:
        pos = (x - phase) / k
        s = round(pos)
        res = x - phase - s * k
        miss += abs(res) > 1.3
        phase += 0.1 * max(-1.0, min(1.0, res))
        if abs(res) > 0.4 * k:
            s = np.floor(pos) + 0.5                   # spelas verkligen mitt emellan två steg
        steps.append(max(float(s), steps[-1] if steps else -1e9))
    if miss > 0.1 * len(f) or abs(phase - first) > 3:
        return None                                   # tempot är inte riktigt k rutor per steg
    return float(k), list(on), [s - steps[0] for s in steps]


def realign(steps, patience=8):
    """Halvsteg är till för korta, täta partier. Hittar takten inte tillbaka till hela steg inom
    patience steg flyttas resten av låten till ett helt steg, omväxlande bakåt och framåt så att
    felen tar ut varandra."""
    out, shift = [], 0.0
    for i, s in enumerate(steps):
        x = s + shift
        if abs(x - round(x)) > 1e-6:
            back = False
            for j in range(i + 1, len(steps)):
                if steps[j] - s > patience:
                    break
                y = steps[j] + shift
                if abs(y - round(y)) < 1e-6:
                    back = True
                    break
            if not back:
                down = float(np.floor(x + 1e-6))
                y = down if shift > 0 and out and down > out[-1] else float(np.ceil(x - 1e-6))
                shift += y - x
                x = y
        out.append(x)
    return out


def find_loop(notes, song, frames, limit=None):
    grid = song.grid
    ev = defaultdict(list)
    for n in notes:
        ev[round(song.to_step(n.start))].append((n.voice, n.segments[0].pitch))
    N = int(song.to_step(frames - 2 * song.fps))     # sista tonerna kan vara avhuggna
    E = [tuple(ev.get(i, ())) for i in range(max(N, 0))]
    need = int(15 * 50 / grid)                   # minst 15 s måste stämma
    for P in range(int(8 * 50 / grid), N - need):
        if E[N - 1] != E[N - 1 - P] or E[N - 2] != E[N - 2 - P]:
            continue
        i = N - P - 1
        while i >= 0 and E[i] == E[i + P]:
            i -= 1
        start = i + 1
        same = N - P - start
        if same < max(need, min(P, 2 * need)) or not any(E[start:start + P]):
            continue
        if limit and same < P and (start + P) * grid < 0.7 * limit * song.fps:
            continue                              # upprepat parti, inte hela låten
        return start, P
    return None


def record(r, notes, limit, partner=False):
    """Registerförloppet från den längsta tonen, som visar mest av ljudet. partner: ta med den styrande stämmans
    frekvens sist, för ringmodulering och sync."""
    n = max(notes, key=lambda n: n.end - n.start)
    o, m = 7 * n.voice, 7 * ((n.voice - 1) % 3)
    prog = [(int(x[o + 4]), int(x[o + 2] | (x[o + 3] & 15) << 8),
             int(x[21] & 7 | x[22] << 3), int((x[23] & 0xF0) | (8 if x[23] >> n.voice & 1 else 0)),
             int(x[24]), int(x[o] | x[o + 1] << 8)) + ((int(x[m] | x[m + 1] << 8),) if partner else ())
            for x in r[n.start:min(n.end, n.start + limit)]]
    return prog + [prog[-1]] * (12 - len(prog))       # korta toner: håll sista rutan


def build_kit(ins, r, pitches):
    """Varianter av samma trumma eller effekt får varsin tangent från KIT_BASE och uppåt."""
    shapes = []
    for n in ins.notes:                               # tonhöjden spelar bara roll medan något hörs
        q = pitches[n.voice][n.start:n.end][:8].copy()
        c = r[n.start:n.end, 7 * n.voice + 4][:8] & 0xF0
        q[c == 0] = 0
        c = r[n.start:n.end, 7 * n.voice + 4]          # i långa ljud hörs vad den styrande stämman gör
        modulated = len(c) > 60 and (((c & 2) > 0) | ((c & 0x14) == 0x14)).mean() > 0.4
        shapes.append((q, pitches[(n.voice - 1) % 3][n.start:n.end] if modulated else None))

    def dist(a, b):
        (a, x), (b, y) = a, b
        k = min(len(a), len(b))
        far = float(np.abs(a[:k] - b[:k]).max())
        if x is None or y is None:
            return far
        k = min(len(x), len(y))
        return max(far, float(np.median(np.abs(x[:k] - y[:k]))) / 2)

    kinds = []                                        # [förebild, toner]
    for i in sorted(range(len(shapes)), key=lambda i: -len(shapes[i][0])):
        near = min(kinds, key=lambda k: dist(k[0], shapes[i]), default=None)
        if near and (dist(near[0], shapes[i]) <= 1.5 or len(kinds) == 16):
            near[1].append(ins.notes[i])
        else:
            kinds.append([shapes[i], [ins.notes[i]]])
    kinds.sort(key=lambda k: -len(k[1]))              # vanligaste först
    for j, (_, notes) in enumerate(kinds):
        for n in notes:
            n.segments[0].pitch = KIT_BASE + j
        ins.kit.append((KIT_BASE + j, record(r, notes, MAX_EFFECT, partner=True)))


def find_end(notes, log, silence=6):
    """Rutan där sista tonen klingat ut, om det sedan är tyst i minst silence sekunder."""
    end = 0
    for n in notes:
        ad, sr = (int(x) for x in log.regs[min(n.start + 1, n.end - 1), 7 * n.voice + 5:7 * n.voice + 7])
        on = envelope.gate_on(ad, sr, log.clock)
        if n.gate_off >= len(log.regs):                   # gaten släpps aldrig
            if sr >> 4:
                return None
            done = n.start + on[-1][0] * log.fps
        else:
            level = envelope.level_at(on, (n.gate_off - n.start) / log.fps)
            done = n.gate_off + envelope.release(sr, level, log.clock)[-1][0] * log.fps
        end = max(end, min(done, n.end))
    return end if len(log.regs) - end > silence * log.fps else None


def _stretched(a, b):
    """Är b samma vågformer som a, fast med en ruta fördubblad? Båda är avhuggna till lika många rutor."""
    return a != b and any(a[:i + 1] + a[i:-1] == b for i in range(len(a)))


def join_jitter(notes, keys, log):
    """En spelrutin som inte går jämnt upp med bildrutorna håller ibland en vågform en ruta längre. Sådana toner
    är samma ljud: ge dem den vanligaste variantens nyckel."""
    groups = defaultdict(list)
    for n, k in zip(notes, keys):
        groups[k].append(n)

    def usual(ns):
        x = np.concatenate([log.regs[n.start:max(n.gate_off, n.start + 1), [7 * n.voice + 2, 7 * n.voice + 3]] for n in ns]).astype(int)
        return np.median(x[:, 0] | (x[:, 1] & 15) << 8), np.median([s.pitch for n in ns for s in n.segments])

    new = {}
    for k in sorted(groups, key=lambda k: -len(groups[k])):
        if len(set(k[3])) < 2:
            continue
        for j in groups:
            if j in new or j == k or len(groups[j]) < len(groups[k]) or j[:3] + j[4:] != k[:3] + k[4:]:
                continue
            (pw, tone), (pw2, tone2) = usual(groups[k]), usual(groups[j])
            if (_stretched(j[3], k[3]) or _stretched(k[3], j[3])) and abs(pw - pw2) < 100 and abs(tone - tone2) < 12:
                new[k] = j
                break
    for i, k in enumerate(keys):
        while k in new:
            k = new[k]
        keys[i] = k


def join_rare(notes, keys, log):
    """Ett ljud som bara används till några få toner är sällan ett eget instrument, utan ett annat med ändrad volymkurva
    eller avhuggen början. Ge dem det vanliga ljudets nyckel; skillnaden i volym skrivs i mönstret (Note.env)."""
    groups = defaultdict(list)
    for n, k in zip(notes, keys):
        groups[k].append(n)

    def softer(k, j, ns):
        """Volymen (0-1) om k är samma ljud som j men svagare: korta toner, eller en volymkurva med samma form. Annars 0."""
        if k[2] & 15 != j[2] & 15:
            return 0
        gate = float(np.median([n.gate_off - n.start for n in ns])) / log.fps
        n = ns[0]                                         # räkna från rutan där vågformen slås på
        wave = np.flatnonzero(log.regs[n.start:n.end, 7 * n.voice + 4] & 0xF0)
        first = wave[0] / log.fps if len(wave) else 0.0
        t = np.linspace(first, max(gate, first + 0.02), 24)
        mine, other = (np.array([envelope.level_at(envelope.gate_on(*q[1:3], log.clock), x) for x in t]) for q in (k, j))
        gain = float(mine @ other / max(other @ other, 1))
        alike = gate < 0.06 or np.abs(mine - gain * other).max() < 25
        return gain if alike and 0.15 < gain <= 1.02 else 0

    def color(ns):
        x = [log.regs[n.start:max(n.gate_off, n.start + 1), [7 * n.voice + 2, 7 * n.voice + 3, 21, 22]].astype(int) for n in ns]
        x = np.concatenate(x)
        pw = x[:, 0] | (x[:, 1] & 15) << 8
        return np.percentile(np.minimum(pw, 4096 - pw), (10, 50, 90)), np.percentile(x[:, 2] & 7 | x[:, 3] << 3, (10, 50, 90))

    def outside(few, many):
        """Avstånd från de fåtaliga tonernas vanliga läge till det område som det andra ljudet sveper över."""
        return max(many[0] - few[1], few[1] - many[2], 0)

    def louder(k, j, ns):
        """Hur mycket av tonernas volym som inte ryms under det andra ljudets kurva, i andelar."""
        miss = 0
        for n in ns:
            t = np.linspace(1, max(n.gate_off - n.start, 2), 24) / log.fps
            mine, other = (np.array([envelope.level_at(envelope.gate_on(*q[1:3], log.clock), x) for x in t]) for q in (k, j))
            miss = max(miss, float(np.maximum(mine - other, 0).sum() / max(mine.sum(), 1)))
        return miss

    before = {}                                           # ljudet som stämman spelade närmast före
    for v in range(4):
        mine = [(n.start, id(n), k) for n, k in zip(notes, keys) if n.voice == v and not n.ghost]
        mine.sort(key=lambda x: x[0])
        before.update({b[1]: a[2] for a, b in zip(mine, mine[1:])})
    pitch = {k: [s.pitch for n in ns for s in n.segments] for k, ns in groups.items()}
    new, soft = {}, {}
    for k, few in groups.items():
        if k[0] != "tone" or k in new.values():
            continue
        fits = []
        for j, many in groups.items():
            if j == k or j[0] != "tone" or k[4] != j[4]:
                continue
            weak = k[3:] == j[3:] and j not in new and softer(k, j, few)
            if not weak and (len(few) > 8 or len(few) > 0.15 * len(many)):
                continue
            same = k[1:3] == j[1:3]
            if not (k[3] == j[3] or same and len(k[3]) < len(j[3]) and j[3][:len(k[3])] == k[3]) or k[5] != j[5] and not same:
                continue
            (pa, ca), (pb, cb) = color(few), color(many)
            if not min(pitch[j]) - 5 <= np.median(pitch[k]) <= max(pitch[j]) + 5:
                continue                                  # en melodi hör inte ihop med en bas
            pulse = sum(c & 0x40 > 0 for c in k[3]) >= len(k[3]) / 2
            if pulse and outside(pa, pb) > 300 or k[4] and outside(ca, cb) > 150 or louder(k, j, few) > 0.1:
                continue
            shared = len({n.voice for n in few} & {n.voice for n in many})
            fits.append((weak, same, sum(before.get(id(n)) == j for n in few), shared, len(many), j))
        if fits:
            new[k], soft[k] = (best := max(fits, key=lambda f: f[:5]))[5], best[0]
    for i, (n, k) in enumerate(zip(notes, keys)):
        if k in new:
            keys[i] = new[k]
            if soft[k]:
                n.gain *= min(1.0, soft[k])
            elif k[1:3] != new[k][1:3]:
                n.env = k[1:3]


def sort_instruments(song):
    """Lika ljud bredvid varandra: först toner (puls, såg, triangel, rena före sådana med brus), sedan trummor
    och sist effekter. Inom samma ljud efter stämma och därefter i den ordning de först hörs."""
    def place(ins):
        kind, rest = 0, ins.name
        for k, word in ((1, "drum "), (2, "fx ")):
            if ins.drum and rest.startswith(word):
                kind, rest = k, rest[len(word):]
        sound, _, voices = rest.partition(" v")
        parts = sound.split("/")
        first = next((i for i, w in enumerate(("pulse", "saw", "tri")) if parts[0].startswith(w)), 3)
        return kind, first, len(parts), sound, voices.partition(" ")[2], voices.partition(" ")[0]
    song.instruments.sort(key=place)                 # stabil: annars i den ordning de hörs
    for i, ins in enumerate(song.instruments):
        for n in ins.notes:
            n.inst = i


def analyze(sid, log, limit=None):
    """limit = längsta längd i sekunder, används om låten varken slutar eller går runt innan dess."""
    r = log.regs.astype(int)
    nf = len(r)
    found = []
    pitches, heard_at = [], {}
    for v in range(3):
        o = 7 * v
        gate = r[:, o + 4] & 1
        freq = r[:, o] | r[:, o + 1] << 8
        p = 69 + 12 * np.log2(np.maximum(freq, 1) * log.clock / 2 ** 24 / 440)
        pitches.append(p)
        regate = [any(a == o + 4 and not x & 1 for _, a, x in w) for w in log.writes]
        # gaten kan vara öppen redan i första rutan, då init-rutinen startar tonen
        on = [f for f in range(nf) if gate[f] and (f == 0 or not gate[f - 1] or regate[f])]
        for a, b in zip(on, on[1:] + [nf]):
            off = next((f for f in range(a, b) if not gate[f]), b)
            if not (r[a:b, o + 4] & 0xF0).any() or (r[a:b, o + 4] & 8).all():
                continue
            sound = np.flatnonzero((r[a:b, o + 4] & 0xF0 > 0) & (r[a:b, o + 4] & 8 == 0)) + a
            if np.median(p[sound]) < 0:
                continue                                  # frekvensen nollad: tyst
            if b <= 2 and b < nf:
                continue                                  # rest av uppstarten, ersätts genast av den första tonen
            found.append((v, a, off, b))
            # rutor utan vågform hörs inte: håll tonhöjden, och börja med den som först hörs
            last = np.maximum(np.searchsorted(sound, np.arange(a, b), "right") - 1, 0)
            heard_at[v, a] = int(sound[0]) - a
            p[a:b] = p[sound[last]]
    if not found:
        raise ValueError("no notes found")
    off_key = tuning(pitches, found)
    pitches = [p - off_key for p in pitches]

    # Toner som ser ut som trummor men bär en melodi: samma ljud på flera olika tonhöjder.
    lines, tunes = {}, defaultdict(set)
    for v, a, off, b in found:
        ctrl, p = r[a:b, 7 * v + 4], pitches[v]
        if (ctrl & 0x80).any() or unplayable(p, split_segments(p, a, b), a, b):
            line = tonal_line(p, ctrl, a, b)
            if line:
                sound = (*r[min(a + 1, b - 1), 7 * v + 5:7 * v + 7].tolist(), *(ctrl[heard_at[v, a]:][:4] & 0xF6).tolist())
                lines[v, a] = sound, line
                tunes[sound].add(int(round(float(np.median(line[2])))))

    notes, keys = [], []
    waves = free_vibrato(found, r, pitches)
    for v, a, off, b in sorted(found, key=lambda t: (t[1], t[0])):
        o = 7 * v
        ctrl = r[a:b, o + 4]
        g = max(off - a, 1)
        noise = (ctrl[:g] & 0x80 > 0).mean()
        p = pitches[v]
        heard = (ctrl & 0xF0) > 0
        noise = max(noise, ((ctrl & 0x80) > 0).sum() / max(heard.sum(), 1))
        drum = noise > 0.4
        attack = 0
        sound, line = lines.get((v, a), (None, None))
        if line and len(tunes[sound]) >= (3 if line[1] else 2):
            drum, attack = False, max(line[0], 1)
            p = p.copy()
            p[a:b] = line[2]
        ad, sr = int(r[min(a + 1, b - 1), o + 5]), int(r[min(a + 1, b - 1), o + 6])
        look = tuple((ctrl[heard_at[v, a]:][:4] & 0xF6).tolist())
        pair = None if drum or attack or (v, a) in waves else two_curves(p, a, b)
        if pair:
            p = p.copy()
            p[a:pair[2]] = pair[0]
        rise = None if pair or drum or attack or (v, a) in waves else siren(p, a, b)
        if rise:
            pair, p = rise, p.copy()
            p[a:pair[2]] = pair[0]
        wide = not drum and wide_vibrato(p, pair[2] if rise else a, b)
        filt = bool(r[a:b, 23].max() & (1 << v)) and bool(r[a:b, 24].max() & 0x70)
        if drum:
            segs = [Segment(a, b, KIT_BASE)]
            key = ("drum", ad, sr, look, False)
        elif not wide and unplayable(p, split_segments(p, a, b), a, b):
            segs = [Segment(a, b, KIT_BASE)]
            drum = True
            key = ("drum", ad, sr, look, False)
        else:
            segs = [Segment(a, b, int(round(waves[v, a][0])))] if (v, a) in waves else split_segments(p, a, b)
            if wide:
                segs = [Segment(a, b, int(round(p[a])))]
            if attack:                                # noten är tonens vanligaste läge, inte bruset i början
                segs[0].pitch = int(round(float(np.median(p[a:b]))))
            if pair and abs(segs[0].pitch - pitches[v][a]) < 1.5:
                segs[0].pitch = int(round(pitches[v][a]))      # tonen som anslogs, inte vibratots topp
            key = ("tone", ad, sr, look, filt, attack)
        def add(curve, segs, off, end):
            n = Note(v, a, off, end, segs, curve=curve[a:end].copy())
            if (v, a) in waves:
                mid, n.vib_depth, n.vib_period = waves[v, a]
                n.vib_from, n.vib_to, n.vib_shift = a, end, mid - segs[0].pitch
            elif not drum:
                s = max(segs, key=lambda s: vibrato(curve, s)[0])
                n.vib_depth, n.vib_period = vibrato(curve, s)
                if n.vib_depth:
                    q = curve[s.start:s.end]
                    step = np.abs(np.diff(q))
                    moving = np.flatnonzero(step > min(0.02, step.max() / 2))      # ett långsamt vibrato rör sig mindre per ruta
                    n.vib_from, n.vib_to = s.start + int(moving[0]), s.start + int(moving[-1]) + 2
                    n.vib_shift = float((q.max() + q.min()) / 2 - s.pitch)
                    # bundna toner intill med samma svängning
                    i = segs.index(s)
                    for step in (-1, 1):
                        j = i + step
                        while 0 <= j < len(segs) and same_wave(curve, segs[j], n):
                            n.vib_from, n.vib_to = min(n.vib_from, segs[j].start), max(n.vib_to, segs[j].end)
                            j += step
            if not drum and not n.vib_depth:
                for s in segs:
                    if s.slide or s.arp or s.chords:
                        continue
                    q = curve[s.start:s.end]
                    found = slow_or_short(q)
                    if found == "bend":
                        s.bend = True
                    elif found and not n.vib_depth:
                        n.vib_depth, n.vib_period = found
                        n.vib_from, n.vib_to = s.start, s.end
                        n.vib_shift = float((q.max() + q.min()) / 2 - s.pitch)
            notes.append(n)
            keys.append(key)
            return n

        n = add(p, segs, off, b)
        if pair:
            n.level, n.level_to, n.raw = 0.5, pair[2], pitches[v][a:b].copy()
            c = p.copy()
            c[a:pair[2]] = pair[1]
            fall = [Segment(a, pair[2], int(round(c[a])), float(c[pair[2] - 1] - c[a]))]
            m = add(c, fall if rise else split_segments(c, a, pair[2]), pair[2], pair[2])
            m.level, m.level_to, m.ghost = 0.5, pair[2], True

    volume_steps(notes, keys, log)
    join_jitter(notes, keys, log)
    join_rare(notes, keys, log)
    starts = sorted({n.start for n in notes})
    hits = digi.find_hits(digi.stream(log), log) if log.digi else []
    drums = digi.hit_frames(hits, log, starts)
    grid, frames, steps = find_grid(starts + drums)
    song = Song(sid.title, sid.author, log.fps, grid, frames, steps)
    end = find_end(notes, log)
    if end and drums:
        end = max(end, drums[-1] + 10)
        end = end if nf - end > 6 * log.fps else None
    loop = None if end else find_loop(notes, song, nf, limit)
    if loop:
        start, period = loop
        # börja slingan vid en mönstergräns, annars skulle mönstret före bli kortare och resten förskjutna
        fpr = tempo(song)[0]
        even = round(ceil(start * song.grid / fpr / PATTERN) * PATTERN * fpr / song.grid)
        if song.to_frame(even + period) < nf:
            start = even
        song.loop_step, song.steps = start, start + period
        song.ending = "loop"
    elif end:
        song.steps = float(np.ceil(song.to_step(end)))
        song.ending = "the music stops"
    elif limit and limit * log.fps < nf:
        song.steps = float(round(song.to_step(limit * log.fps)))
        song.ending = "given length"
    else:
        song.steps = song.to_step(nf)
        song.ending = "end of analysis"
    stop = round(song.to_frame(song.steps))
    song.length = stop - song.offset

    ids = {}
    for n, k in zip(notes, keys):
        if n.start >= stop or loop and round(song.to_step(n.start)) >= song.steps:
            continue
        n.end = min(n.end, stop)
        n.gate_off = min(n.gate_off, n.end)
        n.segments = [s for s in n.segments if s.start < n.end]
        n.segments[-1].end = min(n.segments[-1].end, n.end)
        if k not in ids:
            ids[k] = len(ids)
            song.instruments.append(Instrument("", k[1], k[2], k[0] == "drum", [], family=k[1:4],
                                               attack=k[5] if len(k) > 5 else 0))
        n.inst = ids[k]
        song.instruments[n.inst].notes.append(n)

    for i, ins in enumerate(song.instruments):
        ins.program = record(r, ins.notes, MAX_EFFECT if ins.drum else MAX_PROGRAM)
        if ins.drum:
            build_kit(ins, r, pitches)
        voices = "+".join(str(v + 1) for v in sorted({m.voice for m in ins.notes}))
        ins.name = f"{'' if not ins.drum else 'fx ' if len(ins.program) > 60 else 'drum '}{wave_name([c[0] for c in ins.program])} v{voices}"
        if not ins.drum and ins.program[0][3] & 8:
            ins.name += " filt"
    sort_instruments(song)
    if log.digi:
        digi.add_digi(song, log, sid.model8580, stop, hits, drums)
    for ins in list(song.instruments):
        if any(len({c[0] for c in s.chords}) > 1 for n in ins.notes for s in n.segments if s.chords):
            ins.held = len(song.instruments)
            song.instruments.append(Instrument(f"{ins.name} held", 0, 0xF0 | ins.sr & 15, False,
                                               ins.program[8:] if len(ins.program) > 20 else ins.program,
                                               family=ins.family, source=ins))
    return song
