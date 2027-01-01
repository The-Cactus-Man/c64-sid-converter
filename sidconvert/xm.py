"""Exporterar Song som FastTracker II-modul (.xm)."""
import math
import struct
from collections import defaultdict

import numpy as np

from . import envelope
from .render import instrument_samples

KEYOFF = 97
LOST = "lost notes"


PATTERN = 64                   # rader per mönster


def tempo(song):
    """Rader per rutnätssteg, speed och BPM. En tick ska vara en bildruta på SID:en,
    för arpeggion, glid och toningar stegar per tick och ska gå lika fort som i originalet."""
    best = None
    for k in (1 / 8, 1 / 4, 1 / 2, 1, 2, 4):
        frames = song.grid / k
        if k < 1 and song.grid >= 3:       # varje steg ska ha en egen rad
            continue
        sec = frames / song.fps
        for speed in range(2, 32):
            bpm = round(speed * 2.5 / sec)
            if not 32 <= bpm <= 255:
                continue
            err = abs(speed * 2.5 / bpm / sec - 1)
            cost = abs(math.log2(sec / 0.13)) + max(0, err - 0.003) * 200 + abs(math.log2(frames / speed)) * 8
            if best is None or cost < best[0]:
                best = cost, frames, speed, bpm
    _, frames, speed, bpm = best
    if speed >= 8 and speed % 2 == 0:
        # långa rader där toner släpps mitt i raden: halva rader, så att toningen får plats
        notes = [n for i in song.instruments if not i.drum and not i.digi for n in i.notes]
        early = sum(n.gate_off < n.end and n.gate_off - n.start < 0.75 * frames for n in notes)
        if early > 0.2 * len(notes):
            return frames / 2, speed // 2, bpm
    return frames, speed, bpm


class Cell:
    """fade och start används bara av format som kan tona mjukt: ändringen under raden respektive volymen
    vid anslaget, i 1/256. Där fade är satt ersätter den vol."""
    __slots__ = ("note", "inst", "vol", "fx", "arg", "fade", "start", "more", "lane")

    def __init__(self):
        self.note = self.inst = self.vol = self.fx = self.arg = 0
        self.fade = self.start = None
        self.more = []                                   # fler effekter på raden: [(fx, arg), ...]

    def bends(self):
        """Sant om något redan styr tonhöjden: glid, bunden ton, vibrato eller finjustering."""
        return any(f in (1, 2, 3, 4) or f == 0xE and a >> 4 in (1, 2) for f, a in [(self.fx, self.arg), *self.more])

    def key(self):
        return self.note, self.inst, self.vol, self.fx, self.arg


def xm_note(midi):
    return min(max(midi - 11, 1), 96)


def allocate_channels(song):
    """Fördela tonerna på spår enligt song.layout.

    voice: ett spår per SID-stämma. Nästa ton stoppar den förra, precis som i SID:en. Den andra
           tonen i en dubbelton får ett eget spår.
    instrument: ett spår per instrument, för den som vill byta ut eller tysta ett i taget.
    sound: ett spår per ljudfamilj.
    I de två sista blir det fler spår bara när samma ljud spelas i flera stämmor samtidigt."""
    chans = []
    families = {}
    for ins in song.instruments:
        for n in ins.notes:
            key = (n.inst if song.layout == "instrument" else ins.family if song.layout == "sound"
                   else (n.ghost, 0 if n.ghost else n.voice))
            families.setdefault(key, []).append(n)
    if song.layout == "voice":
        families = dict(sorted(families.items()))
    for notes in families.values():
        mine = []
        for n in sorted(notes, key=lambda n: (n.start, n.voice)):
            for c in mine:
                if c["end"] <= n.start:
                    break
            else:
                c = {"notes": [], "end": 0}
                mine.append(c)
            c["notes"].append(n)
            c["end"] = n.end
        chans += mine
    return chans


def release_matters(ins, clock):
    return not (ins.sr >> 4 == 0 and (ins.ad & 15) == (ins.sr & 15))


def arpeggio_line(s):
    """Ett rörligt arpeggio som (toner per ruta, nummer på läget per ruta). Läget byts vid hopp; mellan hoppen
    glider tonerna. Lägen på några få rutor är bara övergångar."""
    tones = s.tones.copy()
    cuts = [0, *(np.flatnonzero((np.abs(np.diff(tones, axis=0)) > 0.9).any(axis=1)) + 1).tolist(), len(tones)]
    parts = [(a, b) for a, b in zip(cuts, cuts[1:]) if b - a > 3] or [(0, len(tones))]
    where = np.zeros(len(tones), int)
    for i, (a, b) in enumerate(parts):
        e = parts[i + 1][0] if i + 1 < len(parts) else len(tones)
        tones[b:e] = tones[b - 1]
        where[a:e] = i
        for k in range(tones.shape[1]):               # ett par varv i snitt: små svängningar är inte glid
            pad = np.pad(tones[a:e, k], 4, mode="edge")
            tones[a:e, k] = np.convolve(pad, np.ones(9) / 9, "valid")
    tones[:parts[0][0]] = tones[parts[0][0]]
    return tones, where


def build_patterns(song, chans, clock, rich=False, split=lambda ins: True):
    """rich: formatet klarar flera effekter på samma rad (Cell.more). split: vilka instrument som får ett extra
    spår när två anslag inte ryms på samma rad.

    Mönster om 64 rader. Där toner annars skulle krocka får just de mönstren fler rader och
    lägre speed (Fxx); BPM och takt är desamma i hela låten."""
    fpr, speed, bpm = tempo(song)
    found = _find_patterns(song, chans, clock, fpr, speed, bpm, rich)
    if found[-1][LOST]:                           # två slag på samma rad och inga finare rader hjälper: ett spår till
        for ch in [c for c in chans if split(song.instruments[c["notes"][0].inst])]:
            used, extra = set(), []
            for n in ch["notes"]:
                r = int(round(song.to_step(n.start) * song.grid / fpr * speed) // speed)
                if r in used:
                    extra.append(n)
                used.add(r)
            if extra:
                ch["notes"] = [n for n in ch["notes"] if not any(n is x for x in extra)]
                chans.append({"notes": extra, "end": extra[-1].end})
        found = _find_patterns(song, chans, clock, fpr, speed, bpm, rich)
    return found


def _find_patterns(song, chans, clock, fpr, speed, bpm, rich):
    base = _build_rows(song, chans, clock, fpr, speed, bpm, rich)
    rows, lost = base[0], base[1]
    fine = {}
    if lost:
        for f in (2, 3, 4, 6):
            if speed % f == 0 and speed // f >= 2:   # effekter behöver minst två ticks
                fine[f] = _build_rows(song, chans, clock, fpr / f, speed // f, bpm, rich)
    loop_row = round((song.loop_step or 0) * song.grid / fpr)
    out, start, r = [], 0, 0
    while r < len(rows):
        e = min(r + PATTERN, len(rows))
        if r < loop_row < e:                      # slingan ska börja på rad 0
            e = loop_row
        if r == loop_row:
            start = len(out)
        n = sum(r <= x < e for x in lost)
        pick = rows[r:e], speed, n
        for f, (frows, flost, _) in fine.items():
            m = sum(r * f <= x < e * f for x in flost)
            if m < pick[2]:
                pick = frows[r * f:e * f], speed // f, m
        out.append(pick)
        r = e
    speeds = {s for _, s, _ in out}
    if len(speeds) > 1:
        need = any(all(c.fx or c.arg for c in rw[0]) for rw, _, _ in out)
        done = []
        for rw, s, m in out:
            rw = [row + ([Cell()] if need else []) for row in rw]
            c = next(c for c in reversed(rw[0]) if not c.fx and not c.arg)
            c.fx, c.arg = 0xF, s
            done.append((rw, s, m))
        out = done
    notes = dict(base[2])
    notes[LOST] = sum(m for _, _, m in out)
    return [rw for rw, _, _ in out], start, fpr, speed, bpm, sorted(speeds), notes


def _build_rows(song, chans, clock, fpr, speed, bpm, rich=False):
    total = max(1, math.ceil(song.steps * song.grid / fpr - 0.01))
    rows = [[Cell() for _ in chans] for _ in range(total)]
    log, lost = defaultdict(int), []

    def pos(frame):
        """bildruta -> (rad, tick)"""
        t = round(song.to_step(frame) * song.grid / fpr * speed)
        return divmod(max(t, 0), speed)

    def stop(r, ci):
        """Notslut. Volym 0 i samma cell gör att instrumentets release inte klingar kvar."""
        rows[r][ci].note, rows[r][ci].vol = KEYOFF, 0x10

    def let_go(n, ins, ci, starts, fx):
        """Skriv tonens slut i mönstret, så att det fungerar med vilket instrument som helst: notslut om tonen
        tystnar snabbt, annars ett volymvärde per rad som följer SID:ens release."""
        (r0, t0), (r, t), last = pos(n.start), pos(n.gate_off), pos(n.end)
        if r >= total or not (r0, t0) < (r, t) < last:
            return
        gate = n.gate_off - n.start
        on = envelope.gate_on(ins.ad, ins.sr, clock)
        top = envelope.level_at(on, gate / song.fps)
        rel = envelope.release(ins.sr, top, clock)
        faint = float(np.interp(-top / 4, [-l for _, l in rel], [s for s, _ in rel])) * song.fps
        near = r + (t * 2 >= speed)

        def off(x):
            if r0 < x < min(last[0], total) and x not in starts and not rows[x][ci].note:
                rows[x][ci].note = KEYOFF
                return True
            return False

        if faint <= max(gate, 2):
            if (t <= 1 or t == speed - 1) and off(near):
                return
            free = not rows[r][ci].fx and not rows[r][ci].arg
            if free or rich and not (r > r0 and rows[r][ci].note):   # en bunden ton får inte klippas
                fx(r, 0x14, t)
                return
            if off(near):
                return
        base = round(64 * n.level * n.gain)

        def want(frame):
            if frame <= n.gate_off:
                return base
            held = envelope.level_at(on, (frame - n.start) / song.fps)
            return base * min(1.0, envelope.level_at(rel, (frame - n.gate_off) / song.fps) / max(held, 1))

        now, soft = base, 4 * base
        for x in range(r, min(last[0] + (last[1] > 0), total)):
            c = rows[x][ci]
            if x > r0 and (x in starts or c.inst or c.note == KEYOFF):
                break                                         # bundna noter (3FF) hör till samma ton
            f0 = song.to_frame(x * fpr / song.grid)
            level = round(want(f0))
            # volymen som SID:en har under varje tick på raden
            goal = np.array([want(min(f0 + (i + 0.5) * fpr / speed, n.end)) for i in range(speed)])
            if x > r0 and level <= 3:
                for y in range(x, min(last[0] + (last[1] > 0), total)):
                    d = rows[y][ci]                           # inget kvar att böja när tonen har tystnat
                    if y in starts or d.inst or d.note == KEYOFF:
                        break
                    if d.fx in (0, 1, 2, 3, 4):
                        d.note = d.fx = d.arg = d.vol = 0
                        d.more = []
                stop(x, ci)
                break
            if c.vol:
                continue
            after = round(4 * want(min(f0 + fpr, n.end)))
            c.fade, soft = after - soft, after
            # utskriven volym: Renoise tappar volymkolumnens toningar (6x) när en XM läses in
            flat = round(float(goal.mean()))
            if x > r0 and flat < now:
                c.vol, now = 0x10 + flat, flat

    def write_level(n, ins, ci, starts, first):
        """Skriv hela volymförloppet från raden first, där varianten med jämn volym har tagit över. En ton med egen
        volymkurva (n.env) skrivs i förhållande till instrumentets."""
        ad, sr = n.env or (ins.ad, ins.sr)
        on, below = envelope.gate_on(ad, sr, clock), envelope.gate_on(ins.ad, ins.sr, clock)
        gate = (n.gate_off - n.start) / song.fps
        rel = envelope.release(sr, envelope.level_at(on, gate), clock)
        last, now, soft = pos(n.end), None, None

        def level_from(frame):
            t = max(0.5 if n.env else 0, frame - n.start) / song.fps
            level = envelope.level_at(on, t) if t <= gate else envelope.level_at(rel, t - gate)
            full = max(envelope.level_at(below, t), 1) if n.env else 255
            return n.level * n.gain * min(1.0, level / full)

        for x in range(first, min(last[0] + (last[1] > 0), total)):
            c = rows[x][ci]
            if x in starts and x > first:
                break
            level = round(64 * level_from(song.to_frame((x + 0.5) * fpr / song.grid)))
            if level <= 3:
                for y in range(x, min(last[0] + (last[1] > 0), total)):
                    if y not in starts:
                        d = rows[y][ci]
                        d.note = d.inst = d.vol = d.fx = d.arg = 0
                stop(x, ci)
                break
            if c.inst or soft is None:
                c.start = soft = round(256 * level_from(song.to_frame(x * fpr / song.grid)))
            after = round(256 * level_from(song.to_frame((x + 1) * fpr / song.grid)))
            c.fade, soft = after - soft, after
            if c.inst or level != now:                        # ett anslag återställer volymen
                c.vol, now = 0x10 + level, level

    held_notes = set()
    voice_starts = defaultdict(list)
    for ins in song.instruments:
        for n in ins.notes:
            voice_starts[n.voice].append(n)
    home = {id(n): ci for ci, ch in enumerate(chans) for n in ch["notes"]}
    for ci, ch in enumerate(chans):
        starts = {pos(n.start)[0] for n in ch["notes"]}

        def fx(r, code, arg):
            if r < total and not rows[r][ci].fx and not rows[r][ci].arg:
                rows[r][ci].fx, rows[r][ci].arg = code, arg
                return True
            if rich and r < total and not (code in (1, 2, 3, 4) and rows[r][ci].bends()):
                rows[r][ci].more.append((code, arg))
                return True
            log["effects that did not fit"] += 1
            return False

        for n in ch["notes"]:
            ins = song.instruments[n.inst]
            r0, t0 = pos(n.start)
            if r0 >= total:
                continue
            c = rows[r0][ci]
            if c.note and c.note != KEYOFF:
                lost.append(r0)
                continue
            c.note, c.inst = xm_note(n.segments[0].pitch), n.inst + 1
            c.fx = c.arg = 0
            if t0:
                fx(r0, 0xE, 0xD0 | t0)
            rend = pos(n.end)[0]
            if n.level * n.gain < 0.99:
                c.vol = 0x10 + round(64 * n.level * n.gain)
            if n.level < 1:                                   # två toner delar på stämman
                r = pos(n.level_to)[0]
                if r0 < r < min(rend, total) and not n.ghost:
                    rows[r][ci].vol = 0x10 + round(64 * n.gain)
            prev, tied = n.segments[0].pitch, None
            first_end = song.to_frame((r0 + 1) * fpr / song.grid)
            longest = min(n.segments[0].end, first_end) - n.start
            sound = float(prev)                               # tonhöjden som mönstret ger just nu
            if n.curve is not None and abs(n.curve[0] - prev) <= 0.5:
                sound = float(n.curve[0])
            for k, s in enumerate(n.segments):
                (a, ta), (b, tb) = pos(s.start), pos(s.end)
                a, b = a + (ta * 2 >= speed), b + (tb * 2 >= speed)
                if k and a <= r0:                             # flera tonhöjder på tonens första rad: den längsta gäller
                    long = min(s.end, first_end) - s.start
                    if long < longest:
                        continue
                    longest = long
                    sound = float(round(s.pitch + s.slide) if s.slide and b <= a else s.pitch)
                    c.note = xm_note(int(sound))
                elif k and (s.pitch != prev or n.segments[k - 1].slide or n.segments[k - 1].bend) and r0 < a < min(rend, total) and a not in starts and not s.slide:
                    if not rows[a][ci].note:
                        rows[a][ci].note = xm_note(s.pitch)
                        fx(a, 3, 0xFF)
                        sound = float(s.pitch)
                    elif a == tied:                           # två byten på samma rad: det sista gäller
                        rows[a][ci].note = xm_note(s.pitch)
                        sound = float(s.pitch)
                    tied = a
                prev = s.pitch
                if (s.slide or s.bend) and b > a:
                    now = sound
                    for r in range(a, min(b, total)):         # följ kurvan rad för rad
                        f = min(s.end - 1, song.to_frame((r + 1) * fpr / song.grid)) - n.start
                        want = float(np.interp(f, np.arange(len(n.curve)), n.curve))
                        if s.slide and f >= s.end - 1 - n.start:      # framme: hela glidet ska hinna med
                            want = float(n.curve[s.start - n.start]) + s.slide
                        amt = min(255, round(abs(want - now) * 16 / (speed - 1)))
                        if amt and (r not in starts or r == r0) and fx(r, 1 if want > now else 2, amt):
                            now += math.copysign(amt * (speed - 1) / 16, want - now)
                    sound = now
                if s.chords and rich:
                    tones, where = arpeggio_line(s)
                    at, now = None, float(s.pitch)
                    for r in range(max(a, r0), min(b, total)):
                        if r != r0 and r in starts:
                            break
                        f0, f1 = (min(max(round(song.to_frame(x * fpr / song.grid)) - s.start, 0), len(tones) - 1)
                                  for x in (r, r + 1))
                        mid, cell, begin = (f0 + f1) // 2, rows[r][ci], now
                        if where[mid] != at:
                            tone = round(float(tones[max(f0, int(np.argmax(where == where[mid]))), 0]))
                            if r == r0 or cell.note and cell.note != KEYOFF:
                                cell.note = xm_note(tone)
                            elif tone != round(now):          # nytt läge: bind över, inget nytt anslag
                                cell.note = xm_note(tone)
                                fx(r, 3, 0xFF)
                            at, now = where[mid], float(tone)
                            begin = now
                        if not cell.bends():
                            want = float(tones[f1 if where[f1] == at else mid, 0])
                            amt = min(255, round(abs(want - now) * 16 / (speed - 1)))
                            if abs(want - now) > 0.25 and amt and fx(r, 1 if want > now else 2, amt):
                                now += math.copysign(amt * (speed - 1) / 16, want - now)
                        here = tones[f0:max(f1, f0 + 1)][where[f0:max(f1, f0 + 1)] == at]
                        gaps = np.median(here if len(here) else tones[mid:mid + 1], axis=0) - (begin + now) / 2
                        off = sorted({round(float(x)) for x in gaps} - {0})
                        off = [x for x in off if 0 < x <= 15][:2]
                        if off:
                            x, y = (off + [0])[:2]
                            fx(r, 0, x << 4 | y)
                elif s.chords:
                    now, stepped = s.pitch, None
                    for r in range(max(a, r0), min(b, total)):
                        f = round(song.to_frame((r + 0.5) * fpr / song.grid)) - s.start
                        tone, off = s.chords[min(max(f, 0), len(s.chords) - 1)]
                        cell = rows[r][ci]
                        if r != r0 and r in starts:
                            break
                        if tone != now and r != r0 and not cell.note and ins.held >= 0:
                            # nytt läge: slå an varianten utan anslag. Glid i volymkolumnen tappas av Renoise
                            cell.note, cell.inst = xm_note(tone), ins.held + 1
                            now, stepped = tone, r if stepped is None else stepped
                        elif tone != now:
                            off = tuple(x + tone - now for x in off if 0 <= x + tone - now <= 15)
                        if off:
                            x, y = (off + (0,))[:2]
                            fx(r, 0, x << 4 | y)
                    if stepped is not None:
                        write_level(n, ins, ci, starts, stepped)
                        held_notes.add(id(n))
                elif s.arp:
                    for r in range(max(a, r0), min(b, total)):
                        if r == r0 or r not in starts:
                            # fyra toner ryms inte i 0xy: växla mellan de två nedre och de två övre
                            x, y = (tuple(s.arp[r % 2:] if len(s.arp) > 2 else s.arp) + (0,))[:2]
                            fx(r, 0, x << 4 | y)
            if n.env and not ins.drum:
                write_level(n, ins, ci, starts, r0)
            elif id(n) not in held_notes and n.gate_off < n.end and not ins.drum and release_matters(ins, clock):
                let_go(n, ins, ci, starts, fx)
            # stämman tas över av ett annat instrument: tysta svansen
            if rend < total:
                nxt = next((m for m in voice_starts[n.voice] if m.start == n.end), None)
                if nxt is None or home.get(id(nxt)) != ci:
                    if rend > r0 and rend not in starts:
                        stop(rend, ci)
                    elif rend == r0 and rend + 1 not in starts:   # tonen ryms inom raden
                        t = max(1, pos(n.end)[1])
                        fx(r0, *((0x14, t) if rich else (0xE, 0xC0 | t)))
            if n.ghost and rend < total and rend not in starts:
                stop(rend, ci)
            if n.vib_depth >= 0.06:
                if abs(n.vib_shift) > 0.1 and not c.fx and not c.arg:
                    # vibratot svänger inte kring tonen: finjustera mittpunkten
                    amt = round(abs(n.vib_shift) * 16)
                    if amt > 15:                              # ryms inte i ett fint steg: glid dit under första raden
                        c.fx, c.arg = 1 if n.vib_shift > 0 else 2, min(255, round(amt / (speed - 1)))
                    else:
                        c.fx, c.arg = 0xE, (0x10 if n.vib_shift > 0 else 0x20) | amt
                tpr = fpr / speed
                x = min(15, max(1, round(64 / (n.vib_period / tpr) * speed / (speed - 1))))
                y = min(15, max(1, round(n.vib_depth / 0.125)))
                for r in range(max(r0, pos(n.vib_from)[0]), min(pos(n.vib_to + fpr / 2)[0], rend, total)):
                    cc = rows[r][ci]
                    if not cc.fx and not cc.arg:
                        cc.fx, cc.arg = 4, x << 4 | y
                    elif rich and not cc.bends() and not any(f == 0x14 or not f and v for f, v in [(cc.fx, cc.arg), *cc.more]):
                        cc.more.append((4, x << 4 | y))
    # när låten går runt får inget från slutet klinga vidare in i början av slingan
    if song.loop_step is not None:
        lr = round(song.loop_step * song.grid / fpr)
        for ci, ch in enumerate(chans):
            held = any(pos(n.start)[0] < lr < pos(n.end)[0] for n in ch["notes"])
            if lr < total and not held and not rows[lr][ci].note:
                stop(lr, ci)
    return rows, lost, dict(log)


def pack_pattern(rows):
    out = bytearray()
    for row in rows:
        for c in row:
            k = c.key()
            mask = sum(1 << i for i, v in enumerate(k) if v)
            if mask == 31:
                out += bytes(k)
            else:
                out.append(0x80 | mask)
                out += bytes(v for v in k if v)
    return struct.pack("<IBHH", 9, 0, len(rows), len(out)) + bytes(out)


def volume_envelope(ins, tick, clock):
    """(punkter, sustainpunkt, fadeout)"""
    pts = []
    curve = envelope.gate_on(ins.ad, ins.sr, clock)
    for t, l in curve:
        x, y = min(round(t / tick), 320), round(l / 255 * 64)
        if pts and x <= pts[-1][0]:
            if x >= 320:
                break
            if len(pts) == 1 or y >= pts[-1][1]:
                pts[-1] = (pts[-1][0], max(y, pts[-1][1]))
                continue
            x = pts[-1][0] + 1
        pts.append((x, y))
    if len(pts) == 1:
        pts.append((pts[0][0] + 1, pts[0][1]))
    # fadeout: anpassa mot SID:ens release vid instrumentets vanligaste tonlängd
    gate = float(np.median([n.gate_off - n.start for n in (ins.source or ins).notes])) * tick_frames(clock)
    on = envelope.gate_on(ins.ad, ins.sr, clock)
    rel = envelope.release(ins.sr, envelope.level_at(on, gate), clock)
    ts = np.arange(0, max(rel[-1][0], tick) + tick, tick / 2)
    want = np.interp(ts, [p[0] for p in rel], [p[1] for p in rel]) / 255
    xs, ys = [p[0] * tick for p in pts], [p[1] / 64 for p in pts]
    env = np.interp(gate + ts, xs, ys)
    best = min(range(8, 1500), key=lambda n: float(((env * np.maximum(0, 1 - ts / (n * tick)) - want) ** 2).sum()))
    return pts[:12], len(pts[:12]) - 1, min(4095, max(1, round(32768 / best)))


def tick_frames(clock):
    return (312 * 63 if clock < 1_000_000 else 263 * 65) / clock


def pack_instrument(ins, samples, gain, tick, clock):
    head = struct.pack("<I22sBH", 263, ins.name.encode("latin-1", "replace")[:22], 0, len(samples))
    keymap = bytearray(96)
    for n in range(96):
        m = n + 12
        keymap[n] = next(i for i, s in enumerate(samples) if s.lo <= m <= s.hi)
    if ins.drum:
        pts, sus, fade, flags = [(0, 64), (1, 64)], 0, 0, 0
    else:
        pts, sus, fade = volume_envelope(ins, tick, clock)
        flags = 3
    env = b"".join(struct.pack("<HH", *p) for p in pts).ljust(48, b"\0")
    vd = vr = 0
    if 0 < ins.vib_depth <= 0.35:
        vd = min(15, max(1, round(ins.vib_depth * 64)))
        vr = min(255, round(256 / (ins.vib_period * tick_frames(clock) / tick)))
    head += struct.pack("<I", 40) + bytes(keymap) + env + bytes(48)
    head += bytes([len(pts), 0, sus, 0, 0, 0, 0, 0, flags, 0, 0, 0, vd, vr]) + struct.pack("<H", fade)
    head = head.ljust(263, b"\0")
    hdrs, datas = b"", b""
    for s in samples:
        d = np.clip(np.round(s.data * gain), -32768, 32767).astype(np.int16)
        semis = 12 * math.log2(s.rate / 8363) - (xm_note(s.root) - 49)
        rel = math.floor(semis + 0.5)
        fine = min(127, max(-128, round((semis - rel) * 128)))
        ls, ll = s.loop or (0, 0)
        hdrs += struct.pack("<IIIBbBBbB22s", len(d) * 2, ls * 2, ll * 2, 64, fine,
                            0x10 | (1 if s.loop else 0), 128, rel, 0, f"{ins.name}"[:22].encode("latin-1", "replace"))
        datas += np.diff(d.astype(np.int32), prepend=0).astype(np.int16).tobytes()
    return head + hdrs + datas


def export(song, sidlog, path, m8580=False):
    chans = allocate_channels(song)
    if len(chans) > 32:
        raise ValueError(f"needs {len(chans)} channels, XM has 32: try -f xrns or --layout voice")
    patterns, restart, fpr, speed, bpm, speeds, notes = build_patterns(song, chans, sidlog.clock)
    nch = len(patterns[0][0])
    if nch % 2:
        patterns = [[row + [Cell()] for row in p] for p in patterns]
        nch += 1
    pats, order, seen = [], [], {}
    for rows in patterns:
        p = pack_pattern(rows)
        if p not in seen:
            seen[p] = len(pats)
            pats.append(p)
        order.append(seen[p])
    if len(order) > 256 or len(pats) > 256:
        raise ValueError("the tune is too long for XM; try --seconds")
    all_samples = [instrument_samples(i, sidlog, m8580) for i in song.instruments]
    peak = max(np.abs(s.data).max() for ss in all_samples for s in ss)
    gain = 30000 / peak
    tick = 2.5 / bpm
    out = b"Extended Module: " + song.title.encode("latin-1", "replace")[:20].ljust(20) + b"\x1a"
    out += b"sidconvert".ljust(20) + struct.pack("<H", 0x0104)
    out += struct.pack("<IHHHHHHHH", 276, len(order), restart, nch, len(pats), len(song.instruments), 1, speed, bpm)
    out += bytes(order).ljust(256, b"\0") + b"".join(pats)
    for ins, ss in zip(song.instruments, all_samples):
        out += pack_instrument(ins, ss, gain, tick, sidlog.clock)
    with open(path, "wb") as f:
        f.write(out)
    return dict(channels=len(chans), rows=sum(map(len, patterns)), patterns=len(pats),
                speed="/".join(map(str, speeds)), bpm=bpm, notes=notes)
