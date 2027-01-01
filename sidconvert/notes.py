"""Renoise-låt för valfri synt: bara toner, notslut och volym, ingen automation och inga effekter.

Arpeggion blir ackord (chords) eller snabba toner (fast). Långsamma glid blir halvtonssteg, snabba glid bara tonen de
landar på, och vibrato tas bort. Surge XT ligger i instrumenten från början om den finns, annars samplingar, så att
låten hörs direkt. Byt synt eller patch hur du vill. Trummorna är samplingar."""
import zipfile
from dataclasses import replace

import numpy as np

from . import envelope, surge, vst, xrns
from .analyze import wide_arpeggio
from .render import instrument_samples
from .xm import KEYOFF, LOST, allocate_channels, build_patterns

SHORTEST = 3                   # bildrutor; kortare toner inne i en ton är glid eller knäppar
COLUMNS = 12                   # så många notkolumner kan ett spår ha


def wobbles(real):
    """Är arpeggiot egentligen ett brett vibrato, som vandrar steg för steg i stället för att hoppa?"""
    step = np.abs(np.diff(real))
    step = step[step > 0.1]
    return len(np.unique(np.round(real))) > 3 and (step > 2.4).mean() < 0.15


def chord_changes(tones, window):
    """Platserna där ett långt arpeggio byter ackord: tonerna före och efter skiljer sig som mest."""
    def common(part):
        played, times = np.unique(part, return_counts=True)
        return set(played[times > 1].tolist())

    score = np.zeros(len(tones) + 1, int)
    for f in range(window, len(tones) - window + 1):
        score[f] = len(common(tones[f - window:f]) ^ common(tones[f:f + window]))
    cuts = []
    while score.max() > 0:
        f = g = int(np.flatnonzero(score == score.max())[0])
        while g + 1 < len(score) and score[g + 1] == score[f]:
            g += 1
        f = (f + g) // 2                                 # bytet ligger mitt på platån
        cuts.append(f)
        score[max(0, f - window):f + window] = 0
    return sorted(cuts)


def pair_changes(tones):
    """Platserna där arpeggiot byter tonpar, om det är en snabb följd av tvåtonsackord: 81 88 81 88 | 88 95 88 | 93 100 ...
    Annars None."""
    starts = [0]
    for f in range(1, len(tones)):
        now = tones[starts[-1]:f]
        if tones[f] not in now and len(set(now)) == 2 or tones[f] == tones[f - 1] and len(now) >= SHORTEST:
            starts.append(f)
    parts = [tones[a:b] for a, b in zip(starts, [*starts[1:], len(tones)])]
    # paret ska växla fram och tillbaka, annars är det ett arpeggio som vandrar
    still = sum(len(x) for x in parts if np.count_nonzero(np.diff(x)) < 2)
    return starts[1:] if still <= 0.1 * len(tones) else None


def tones_per_frame(n, fast):
    """(toner per bildruta, om rutan hör till ett arpeggio). En ruta är en tuple med MIDI-toner."""
    size = n.end - n.start
    if not fast and n.raw is not None:
        n = replace(n, raw=None)                         # den andra tonen ligger i en egen ton (ghost)
    real = vst.real_pitch(n)
    out, arp = [None] * size, np.zeros(size, bool)
    if n.raw is not None:                                # stämman växlar mellan två toner varannan ruta
        return [(int(round(float(p))),) for p in real], np.ones(size, bool)
    for s in n.segments:
        a, b = max(0, s.start - n.start), min(size, s.end - n.start)
        last = s.pitch
        if s.arp and not s.chords and b > a:
            if wobbles(real[a:b]):
                out[a:b] = [(int(round(float(np.median(real[a:b])))),)] * (b - a)
                continue
            played = np.round(real[a:b]).astype(int)     # alla toner som spelas, även de som inte ryms i en 0xy-effekt
            wide = wide_arpeggio(real[a:b])
            lap = wide[0] if wide else 5                 # så ofta kommer en ton tillbaka
            cuts = pair_changes(played.tolist()) if wide else None
            cuts = [0, *(chord_changes(played, max(24, 2 * lap)) if cuts is None else cuts), b - a]
            chord = []
            for c, d in zip(cuts, cuts[1:]):
                x, times = np.unique(played[c:d], return_counts=True)
                chord += [tuple(int(q) for q in x[times >= max(1, 0.5 * (d - c) / lap)]) or (int(s.pitch),)] * (d - c)
        for f in range(a, b):
            if s.chords or s.arp:
                arp[f] = True
                if fast:
                    out[f] = (int(round(float(real[f]))),)
                elif s.chords:
                    root, more = s.chords[min(f - a, len(s.chords) - 1)]
                    out[f] = tuple(sorted({int(root), *(int(root + x) for x in more)}))
                else:
                    out[f] = chord[f - a]
                if out[f][-1] - out[f][0] == 1:          # två grannar är en drill eller ett vibrato, inget ackord
                    out[f] = (int(s.pitch),)
            elif s.slide or s.bend:
                if abs(real[f] - last) > 0.6:            # lite tröghet, så att tonen inte fladdrar mitt emellan två
                    last = int(round(float(real[f])))
                out[f] = (int(last),)
            else:
                out[f] = (int(s.pitch),)
    known = [f for f, x in enumerate(out) if x]
    for f in range(size):
        if out[f] is None:                               # glapp mellan segmenten: närmast föregående ton
            out[f] = out[max((k for k in known if k < f), default=known[0])]
    return out, arp


def runs(tones, arp, fast):
    """[(från, till, toner)]. Korta toner uppgår i nästa, utom i ett snabbt arpeggio."""
    found = []
    for f, x in enumerate(tones):
        if found and found[-1][2] == x:
            found[-1][1] = f + 1
        else:
            found.append([f, f + 1, x, bool(arp[f])])
    out, waiting = [], None
    for a, b, x, moving in found:
        start = a if waiting is None else waiting
        if b - a >= SHORTEST or fast and moving:
            if out and out[-1][2] == x:
                out[-1][1] = b
            else:
                out.append([start, b, x])
            waiting = None
        elif out and a == out[-1][1]:
            waiting = a
        elif waiting is None:
            waiting = a
    if not out:                                          # bara ett snabbt svep: tonen det börjar på
        return [(0, len(tones), found[0][2])]
    out[-1][1] = len(tones)
    return [tuple(x) for x in out]


def sounding(n, ins, clock, fps):
    """Bildrutan där tonen ska släppas. Klingar tonen minst halva tiden till efter släppet är det svansen som är tonen:
    håll den då medan den hörs, så att det fungerar även med en synt utan lång release."""
    off = min(max(n.gate_off, n.start + 1), n.end)
    ad, sr = n.env or (ins.ad, ins.sr)
    level = envelope.level_at(envelope.gate_on(ad, sr, clock), (off - n.start) / fps)
    quiet = next((t for t, v in envelope.release(sr, level, clock) if v < 0.3 * level), 0) * fps
    tail = min(n.end - off, int(quiet))
    return off + tail if 2 * tail >= off - n.start else off


def after(ns, ins, clock, fps):
    """Så många sekunder klingar tonerna efter att noten släppts. Resten av svansen ligger redan i noten, se sounding."""
    return float(np.percentile([max(0, n.end - sounding(n, ins, clock, fps)) for n in ns], 90)) / fps


class Track:
    """Ett spårs toner, fördelade på notkolumner."""

    def __init__(self):
        self.columns, self.lost = [], 0

    def add(self, on, off, note, volume, index, row):
        """on, off: tick från låtens början. row(tick) -> (rad, fördröjning)"""
        for c in self.columns:
            if c[-1][1] <= on and row(c[-1][0])[0] < row(on)[0]:
                break
        else:
            if len(self.columns) == COLUMNS:
                self.lost += 1
                return
            c = []
            self.columns.append(c)
        c.append((on, max(off, on + 1), note, volume, index))

    def cells(self, row):
        """{rad: {kolumn: cell}}"""
        out = {}
        for k, c in enumerate(self.columns):
            for i, (on, off, note, volume, index) in enumerate(c):
                r, delay = row(on)
                cell = {"Note": xrns.note_name(note), "Instrument": f"{index:02X}"}
                if volume < 127:
                    cell["Volume"] = f"{volume:02X}"
                if delay:
                    cell["Delay"] = f"{delay:02X}"
                out.setdefault(r, {})[k] = cell
                end, delay = row(off)
                if end == r:                             # ryms inom raden: släpp på nästa
                    end, delay = r + 1, 0
                if i + 1 == len(c) or end < row(c[i + 1][0])[0]:
                    out.setdefault(end, {})[k] = {"Note": "OFF", **({"Delay": f"{delay:02X}"} if delay else {})}
        return out


def export(song, sidlog, path, m8580=False, fast=False):
    clock, fps = sidlog.clock, song.fps
    if fast:
        song = xrns._join_pairs(song)
    song.layout = "instrument"
    is_drum = lambda ins: ins.drum or ins.digi or bool(ins.kit)
    chans = allocate_channels(song)
    patterns, restart, fpr, speed, *_ = build_patterns(song, chans, clock, rich=True, split=is_drum)
    row = fpr / fps
    lpb = 4 if 60 / (4 * row) <= 200 else 8
    bpm = 60 / (lpb * row)
    grid = vst.Grid(song, patterns, fpr, speed, len(sidlog.regs))
    size = [round(len(rows) * sp / speed) for rows, sp in zip(patterns, grid.sp)]        # i vanliga rader
    first = np.cumsum([0, *size]) * speed
    total = int(first[-1])

    def tick(frame, snap=False):
        t = round(grid.row[min(frame, len(grid.row) - 1)] * speed)
        near = round(t / speed) * speed
        return near if snap and speed >= 4 and abs(t - near) <= 1 else t

    synth = surge.TEMPLATE.exists()
    gain, sounds = vst.GAIN, {}
    for i in {ch["notes"][0].inst for ch in chans}:
        if is_drum(song.instruments[i]) or not synth:
            sounds[i] = instrument_samples(song.instruments[i], sidlog, m8580)
    gain = min([gain] + [32000 / max(1, np.abs(x.data).max()) for ss in sounds.values() for x in ss])

    tracks, used, instruments, packed = [], {}, [], []    # tracks: (namn, [(on, off, ton, volym, instrument)], trummor)
    short = np.zeros(len(size), bool)                    # mönster med snabba arpeggion behöver fler rader
    for ci, ch in enumerate(chans):
        i = ch["notes"][0].inst
        ins, drums = song.instruments[i], is_drum(song.instruments[i])
        alone = fast and not drums                       # en ton i taget: ett instrument per spår
        if i in used and not alone:
            index, events = used[i]
        else:
            index, events = len(instruments), []
            used[i] = index, events
            tracks.append((f"{index:02X} {ins.name}", events, drums))
            if i in sounds:
                instruments.append(xrns._instrument(ins, [], [((), sounds[i])], row / speed, clock))
                packed.append((index, ins, sounds[i]))
            else:
                mine = ch["notes"] if alone else ins.notes
                rest = after(mine, ins, clock, fps)
                still, _ = vst._controls(ins, sidlog, m8580)
                fxp = surge.patch(ins.name, still, ins.ad, ins.sr, clock, m8580, level=20 * float(np.log10(gain)),
                                  lead=vst.lead(ins, still, clock, fps), release=surge.release_time(ins.sr, clock, rest), hit=vst.hit(mine, fps),
                                  poly=not fast)
                instruments.append(vst._instrument(ins.name, surge.plugin(fxp)))
        if drums:
            events += _drum_hits(patterns, grid, ci, speed, index)
            continue
        ns = ch["notes"]
        for k, n in enumerate(ns):
            on = tick(n.start, True)
            off = tick(sounding(n, ins, clock, fps))
            if k + 1 < len(ns):
                off = min(off, tick(ns[k + 1].start, True))
            volume = min(127, max(1, round(127 * n.gain)))
            parts = runs(*tones_per_frame(n, fast), fast)
            held = {}                                    # ackordets toner som redan ljuder: {ton: från}
            for j, (a, b, tones) in enumerate(parts):
                t = on if j == 0 else max(on, tick(n.start + a))
                if t >= max(off, on + 1):
                    break
                for m in [m for m in held if m not in tones]:
                    late = 1 if len(held) == 1 else 0    # bunden ton: släpp den förra strax efter att den nya börjat
                    events.append((held.pop(m), t + late, m - vst.MIDI, volume, index))
                for m in tones:
                    held.setdefault(m, t)
                if fast and b - a < SHORTEST:
                    short[min(len(size) - 1, int(np.searchsorted(first, t, "right")) - 1)] = True
            for m, t in held.items():
                events.append((t, max(off, t + 1), m - vst.MIDI, volume, index))

    # så många rader per vanlig rad får varje mönster. Renoise klarar 512 rader och 256 rader per slag
    finest = max(f for f in range(1, speed + 1) if speed % f == 0 and f * max(size) <= 512 and f * lpb <= 256)
    fine = np.where(short, finest, 1)
    start = np.cumsum([0, *(s * f for s, f in zip(size, fine))])

    def place(t):
        p = min(len(size) - 1, max(0, int(np.searchsorted(first, t, "right")) - 1))
        ticks = speed // int(fine[p])
        r, rest = divmod(int(t - first[p]), ticks)
        return int(start[p]) + r, rest * 256 // ticks

    written, lost = [], 0
    for _, events, drums in tracks:
        t = Track()
        once = {(e[0], e[2]): e for e in sorted(events) if e[0] < total}       # samma ton från två stämmor: den längsta
        for e in sorted(once.values()):
            t.add(*e, place)
        written.append((t.cells(place), len(t.columns)))
        lost += t.lost
    bodies, order, seen = [], [], {}
    many = len(set(fine.tolist())) > 1 or fine[0] > 1
    for p in range(len(size)):
        out, f = [], int(fine[p])
        for cells, wide in written:
            lines = ""
            for r in range(size[p] * f):
                here = cells.get(int(start[p]) + r)
                if here:
                    lines += xrns._line(r, [here.get(k, {}) for k in range(max(here) + 1)], [])
            out.append((lines, ""))
        master = "<Lines>" + xrns._line(0, [], [("ZL", lpb * f), ("ZK", speed // f)]) + "</Lines>" if many else ""
        body = vst.pattern(size[p] * f, out, master)
        if body not in seen:
            seen[body] = len(bodies)
            bodies.append(body)
        order.append(seen[body])
    any_cell = lambda cells, key: any(key in c for r in cells.values() for c in r.values())
    shown = [(name, max(1, wide), 0, any_cell(cells, "Volume"), any_cell(cells, "Delay"), "")
             for (name, *_), (cells, wide) in zip(tracks, written)]
    xml = vst.document(song.title, song.author, bpm, lpb, speed, instruments, shown, bodies, order,
                       restart if song.loop_step is not None else None, 2 if many else 1)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("Song.xml", xml)
        for index, ins, samples in packed:
            name = ins.name.replace("/", "_")
            for k, s in enumerate(samples):
                data = np.clip(np.round(s.data * gain), -32768, 32767).astype(np.int16)
                z.writestr(f"SampleData/Instrument{index:02d} ({name})/Sample{k:02d} ({name}).flac", xrns.flac(data))
    return dict(channels=len(tracks), rows=int(start[-1]), patterns=len(bodies), speed=speed, bpm=f"{bpm:.4g}",
                notes={LOST: lost})


def _drum_hits(patterns, grid, ci, speed, index):
    """Trumslagen ur de färdiga cellerna, där rätt tangent för varje ljud redan är vald."""
    out, now = [], None
    for p, rows in enumerate(patterns):
        for r, rw in enumerate(rows):
            c = rw[ci]
            fx = [(c.fx, c.arg), *c.more]
            at = round((grid.first[p] + r * grid.sp[p] / speed) * speed)
            cut = next((a for f, a in fx if f == 0x14 or f == 0xE and a >> 4 == 0xC), None)
            if c.note:
                late = next((a & 15 for f, a in fx if f == 0xE and a >> 4 == 0xD), 0)
                if now:
                    out.append((now[0], min(at + late, now[0] + 4000), *now[1:]))
                    now = None
                if c.note != KEYOFF:
                    volume = (c.vol - 0x10) * 2 if 0x10 <= c.vol <= 0x50 else 127
                    now = (at + late, c.note - 1, min(127, volume), index)
            elif cut is not None and now:
                out.append((now[0], max(now[0] + 1, at + (cut & 15)), *now[1:]))
                now = None
    if now:
        out.append((now[0], now[0] + 200, *now[1:]))
    return out
