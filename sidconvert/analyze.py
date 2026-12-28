"""Registerlogg -> noter, instrument, rutnät och slinga."""
from collections import Counter, defaultdict

import numpy as np

from . import digi, envelope
from .model import Instrument, Note, Segment, Song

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
    """Arpeggio vars toner glider eller byter läge under tiden. Ger (grundton, tillägg) per ruta, annars None."""
    for m in range(2, 7):
        if len(q) < 4 * m or (np.abs(q[m:] - q[:-m]) < 0.9).mean() < 0.9:
            continue
        t = np.arange(len(q))
        # varje ton i ackordet hålls tills den kommer tillbaka; anslagets första varv räknas inte som rörelse
        curves = np.array([q[k + m * np.maximum((t - k) // m, 0)] for k in range(m)])
        if max(np.ptp(c[2 * m:]) for c in curves) < 0.75:
            return None                            # stilla: vanligt arpeggio
        out = []
        for lv in np.round(curves.T).astype(int):
            tones = sorted(set(lv.tolist()))
            if len(tones) > 3 or tones[-1] - tones[0] > 15:
                return None
            out.append((tones[0], tuple(x - tones[0] for x in tones[1:])))
        return out
    return None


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
            and (np.abs(np.diff(q)) > 0.9).mean() > 0.6)


def split_segments(p, a, b):
    """Dela tonen i stabila segment, glid och arpeggion. p är tonhöjd per ruta."""
    q = p[a:b]
    d = np.diff(q)
    big = np.abs(d) > JUMP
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
        chords = moving_arpeggio(q)
        if chords:
            return [Segment(a, b, *(chords[0][0], 0.0, chords[0][1]), chords)]
        lv = np.round(q).astype(int)
        common = [x for x, c in Counter(lv.tolist()).most_common(4 if four_tones(q, lv) else 3) if c >= max(1, len(q) * 0.12)]
        common = common or [int(np.median(lv))]
        base = min(common)
        off = tuple(sorted(x - base for x in common if 0 < x - base <= 15))
        return [Segment(a, b, base, 0.0, off)]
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
    return segs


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


def record(r, notes, limit):
    """Registerförloppet från den längsta tonen, som visar mest av ljudet."""
    n = max(notes, key=lambda n: n.end - n.start)
    o = 7 * n.voice
    prog = [(int(x[o + 4]), int(x[o + 2] | (x[o + 3] & 15) << 8),
             int(x[21] & 7 | x[22] << 3), int((x[23] & 0xF0) | (8 if x[23] >> n.voice & 1 else 0)),
             int(x[24]), int(x[o] | x[o + 1] << 8)) for x in r[n.start:min(n.end, n.start + limit)]]
    return prog + [prog[-1]] * (12 - len(prog))       # korta toner: håll sista rutan


def build_kit(ins, r, pitches):
    """Varianter av samma trumma eller effekt får varsin tangent från KIT_BASE och uppåt."""
    shapes = []
    for n in ins.notes:                               # tonhöjden spelar bara roll medan något hörs
        q = pitches[n.voice][n.start:n.end][:8].copy()
        c = r[n.start:n.end, 7 * n.voice + 4][:8] & 0xF0
        q[c == 0] = 0
        shapes.append(q)

    def dist(a, b):
        k = min(len(a), len(b))
        return float(np.abs(a[:k] - b[:k]).max())

    kinds = []                                        # [förebild, toner]
    for i in sorted(range(len(shapes)), key=lambda i: -len(shapes[i])):
        near = min(kinds, key=lambda k: dist(k[0], shapes[i]), default=None)
        if near and (dist(near[0], shapes[i]) <= 1.5 or len(kinds) == 16):
            near[1].append(ins.notes[i])
        else:
            kinds.append([shapes[i], [ins.notes[i]]])
    kinds.sort(key=lambda k: -len(k[1]))              # vanligaste först
    for j, (_, notes) in enumerate(kinds):
        for n in notes:
            n.segments[0].pitch = KIT_BASE + j
        ins.kit.append((KIT_BASE + j, record(r, notes, MAX_EFFECT)))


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


def analyze(sid, log, limit=None):
    """limit = längsta längd i sekunder, används om låten varken slutar eller går runt innan dess."""
    r = log.regs.astype(int)
    nf = len(r)
    found = []
    pitches = []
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
            found.append((v, a, off, b))
    if not found:
        raise ValueError("no notes found")

    # Toner som ser ut som trummor men bär en melodi: samma ljud på flera olika tonhöjder.
    lines, tunes = {}, defaultdict(set)
    for v, a, off, b in found:
        ctrl, p = r[a:b, 7 * v + 4], pitches[v]
        if (ctrl & 0x80).any() or unplayable(p, split_segments(p, a, b), a, b):
            line = tonal_line(p, ctrl, a, b)
            if line:
                sound = (*r[min(a + 1, b - 1), 7 * v + 5:7 * v + 7].tolist(), *(ctrl[:4] & 0xF6).tolist())
                lines[v, a] = sound, line
                tunes[sound].add(int(round(float(np.median(line[2])))))

    notes, keys = [], []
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
        pair = None if drum or attack else two_curves(p, a, b)
        if pair:
            p = p.copy()
            p[a:pair[2]] = pair[0]
        filt = bool(r[a:b, 23].max() & (1 << v)) and bool(r[a:b, 24].max() & 0x70)
        if drum:
            segs = [Segment(a, b, KIT_BASE)]
            key = ("drum", ad, sr, tuple((ctrl[:4] & 0xF6).tolist()), False)
        elif unplayable(p, split_segments(p, a, b), a, b):
            segs = [Segment(a, b, KIT_BASE)]
            drum = True
            key = ("drum", ad, sr, tuple((ctrl[:4] & 0xF6).tolist()), False)
        else:
            segs = split_segments(p, a, b)
            if attack:                                # noten är tonens vanligaste läge, inte bruset i början
                segs[0].pitch = int(round(float(np.median(p[a:b]))))
            if pair and abs(segs[0].pitch - pitches[v][a]) < 1.5:
                segs[0].pitch = int(round(pitches[v][a]))      # tonen som anslogs, inte vibratots topp
            key = ("tone", ad, sr, tuple((ctrl[:4] & 0xF6).tolist()), filt, attack)
        def add(curve, segs, off, end):
            n = Note(v, a, off, end, segs, curve=curve[a:end].copy())
            if not drum:
                s = max(segs, key=lambda s: vibrato(curve, s)[0])
                n.vib_depth, n.vib_period = vibrato(curve, s)
                if n.vib_depth:
                    q = curve[s.start:s.end]
                    moving = np.flatnonzero(np.abs(np.diff(q)) > 0.02)
                    n.vib_from, n.vib_to = s.start + int(moving[0]), s.start + int(moving[-1]) + 2
                    n.vib_shift = float((q.max() + q.min()) / 2 - s.pitch)
            notes.append(n)
            keys.append(key)
            return n

        n = add(p, segs, off, b)
        if pair:
            n.level, n.level_to = 0.5, pair[2]
            c = p.copy()
            c[a:pair[2]] = pair[1]
            m = add(c, split_segments(c, a, pair[2]), pair[2], pair[2])
            m.level, m.level_to, m.ghost = 0.5, pair[2], True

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
    if log.digi:
        digi.add_digi(song, log, sid.model8580, stop, hits, drums)
    for ins in list(song.instruments):
        if any(len({c[0] for c in s.chords}) > 1 for n in ins.notes for s in n.segments if s.chords):
            ins.held = len(song.instruments)
            song.instruments.append(Instrument(f"{ins.name} held", 0, 0xF0 | ins.sr & 15, False,
                                               ins.program[8:] if len(ins.program) > 20 else ins.program,
                                               family=ins.family, source=ins))
    return song
