"""Renoise-låt där tonerna spelas av Surge XT: noterna i mönstret, resten som automation av synten.

Renoise egna tonhöjdseffekter (0A, U, D, G, V) gäller bara samplingar, och pitchbend via MIDI når inte fram till
Surge XT som VST3 (provat i Renoise 3.5.3). Därför styrs syntens egna rattar direkt: tonhöjden för glid, vibrato och
arpeggion, och makro 1 och 2 för svep. Notslutet skrivs där SID:en släpper tonen, så att syntens release tar över.
Varje spår har ett eget instrument, för rattarna gäller alla toner i ett instrument. Trummorna är kvar som samplingar."""
import zipfile

import numpy as np

from . import envelope, surge, xrns
from .render import instrument_samples, plain
from .sweep import _values, find_sweeps
from .xm import KEYOFF, allocate_channels, build_patterns

REACH = surge.PITCH_REACH
GAIN = 4                       # så mycket starkare än SID:en spelas allt, som i en vanlig .xrns
FULL = 0.707945764             # volymreglagets läge för 0 dB, som automation
MIDI = 12                      # xm_note ger MIDI-tonen minus 11, och Renoise räknar en oktav lägre


def _controls(ins, log, m8580):
    """(stillastående klang, [(axel, lägsta, högsta, namn, värde 0-1 per bildruta)])"""
    still = plain(ins.program, ins.attack, ins, log)[-1]
    out = []
    found = find_sweeps(ins, log, m8580)
    if found:
        values, held = _values(ins, log, still[0] & 0xF6)
        for w in found:
            v = values[:, w.axis] if w.axis else np.clip(values[:, 0], 256, 3840)      # som i sweep
            known = np.flatnonzero(~np.isnan(v))
            filled = v[known[np.clip(np.searchsorted(known, np.arange(len(v)), "right") - 1, 0, None)]]
            lo, hi = (float(x) for x in np.percentile(v[held & ~np.isnan(v)], (2, 98)))
            if hi > lo:
                out.append((w.axis, lo, hi, w.name, np.clip((filled - lo) / (hi - lo), 0, 1)))
    return still, out + _partners(ins, still, log)


def _partners(ins, still, log):
    """Ringmodulering, sync och brus som återkommer i tonen, som _controls ger svepen."""
    regs = np.asarray(log.regs).astype(int)
    main, size = still[0] & 0xF0, len(regs)
    apart, noisy, total, pitches = np.full(size, np.nan), np.zeros(size), 0, []
    if not main or main & 0x80:
        return []
    kind = surge.SYNC if still[0] & 2 else surge.RING if still[0] & 4 and main == 0x10 else None
    first = lead(ins, still, log.clock, 1)
    skip = range(round(first[0]), round(first[1])) if first else ()
    for n in ins.notes:
        f = np.arange(n.start, min(n.end, size))
        own, other = (regs[f, v * 7] + 256 * regs[f, v * 7 + 1] for v in (n.voice, (n.voice - 1) % 3))
        ctrl = regs[f, n.voice * 7 + 4]
        ok = (ctrl & (2 if kind == surge.SYNC else 4) > 0) & (ctrl & 0xF0 == main) & (own > 0) & (other > 0)
        apart[f[ok]] = np.clip(12 * np.log2(other[ok] / own[ok]), -60, 60)
        hit = [k for k in np.flatnonzero(ctrl & 0xF0 == 0x80) if k not in skip]
        noisy[f[hit]] = 1
        pitches += [69 + 12 * np.log2(max(x, 1) * log.clock / 2 ** 24 / 440) for x in own[hit]]
        total += len(f)
    out, known = [], np.flatnonzero(~np.isnan(apart))
    if kind is not None and len(known) > 0.4 * total:              # en kort modulering i anslaget räknas inte
        filled = apart[known[np.clip(np.searchsorted(known, np.arange(size), "right") - 1, 0, None)]]
        steps = np.concatenate([np.abs(np.diff(filled[n.start:n.end])) for n in ins.notes])
        if kind == surge.SYNC and (steps > 3).mean() > 0.1:
            # Styrstämman hoppar. Då hörs styrstämmans ton, eller när den ligger
            # lägre än den egna den av dess övertoner som är närmast den egna
            ratio = 2 ** (-filled / 12)
            near = np.maximum(np.round(ratio), 1)
            if main == 0x10 and (first is None or first[2] & 0x80):
                # en triangel är så ren att övertonen på andra sidan också hörs, mer ju längre bort den närmaste är
                other = np.maximum(near + np.where(ratio > near, 1, -1), 1)
                part = np.clip(np.abs(ratio - near), 0, 0.5) * (other != near)
                away = np.clip(filled + 12 * np.log2(other), -REACH, REACH)
                out.append((surge.SIDE, -REACH, REACH, surge.LABELS[surge.SIDE], 0.5 + away / (2 * REACH)))
                out.append((surge.SIDE_LEVEL, 0, 1, surge.LABELS[surge.SIDE_LEVEL], np.cbrt(part / (1 - part))))
            kind, filled = surge.LEAP, filled + 12 * np.log2(near)
        if kind in surge.DIRECT:
            out.append((kind, -REACH, REACH, surge.LABELS[kind], 0.5 + filled / (2 * REACH)))
        else:
            lo, hi = float(filled.min()), max(float(filled.max()), float(filled.min()) + 1)
            out.append((kind, lo, hi, surge.LABELS[kind], (filled - lo) / (hi - lo)))
    if noisy.sum() > 0.03 * total:
        mid = float(np.median(pitches))
        out.append((surge.NOISY, mid, mid, surge.LABELS[surge.NOISY], noisy))
    return out


def lead(ins, still, clock, fps):
    """Anslagets avvikande vågform, till exempel två rutor brus, som surge.patch vill ha den."""
    main, waves = still[0] & 0xF0, [p[0] & 0xF0 for p in ins.program[:12]]
    a = next((i for i, w in enumerate(waves) if w & 0xF0 and w != main and (w & 0x80 or not main & 0x80)), None)
    if a is None or a > 5 or not main:
        return None
    b = next((i for i in range(a, len(waves)) if waves[i] != waves[a]), None)
    if b is None:
        return None
    ctrl, pw, *_, freq = ins.program[a]
    midi = 69 + 12 * np.log2(max(freq, 1) * clock / 2 ** 24 / 440)
    return a / fps, b / fps, ctrl, min(pw, 4096 - pw) if pw else 2048, midi


def real_pitch(n):
    """Tonhöjden per bildruta, med vibrato och arpeggio."""
    size = n.end - n.start
    if n.raw is not None:
        out = np.array(n.raw[:size], float)
    else:
        out = np.array(n.curve[:size], float) if n.curve is not None and len(n.curve) else np.full(size, float(n.segments[0].pitch))
    return np.r_[out, np.full(size - len(out), out[-1])] if len(out) < size else out


def tail(notes, fps):
    """Hur länge släppta toner hinner klinga innan stämman tar nästa ton, i sekunder. Toner som följs direkt av nästa
    har ingen svans och räknas inte."""
    tails = [n.end - n.gate_off for n in notes if n.end - n.gate_off > 1]
    return float(np.percentile(tails, 90)) / fps if tails else 0.0


def hit(notes, fps):
    """Hur länge gaten är öppen, i sekunder, för ljud som alltid släpps efter en eller två bildrutor. Annars None."""
    gates = [max(1, min(n.gate_off, n.end) - n.start) for n in notes]
    return float(np.median(gates)) / fps if np.percentile(gates, 95) <= 2 else None


def silence(notes, frames, fps, release):
    """Volymen per bildruta, 0 där SID-stämman har gått vidare till ett annat ljud men synten skulle klinga vidare
    länge. None om det inte behövs. release: syntens, i sekunder."""
    out, ns = np.ones(frames), sorted(notes, key=lambda n: n.start)
    for n, after in zip(ns, [m.start for m in ns[1:]] + [frames]):
        if after > n.end + 1 and 0.75 * release - (n.end - n.gate_off) / fps > 0.5:       # hörs i ungefär 0,75 release
            out[n.end:after] = 0
    return None if out.all() else out


def loudness(notes, instruments, frames, fps, clock):
    """Volymen per bildruta för toner med en annan ADSR än instrumentets, annars 1. None om det inte behövs."""
    if not any(n.env for n in notes):
        return None
    out = np.ones(frames)
    for n in notes:
        if n.env:
            t = np.arange(max(1, min(n.end, frames) - n.start)) / fps
            gate, levels = (n.gate_off - n.start) / fps, []
            for ad, sr in (n.env, (instruments[n.inst].ad, instruments[n.inst].sr)):
                on = envelope.gate_on(ad, sr, clock)
                rel = envelope.release(sr, envelope.level_at(on, gate), clock)
                levels.append(np.where(t <= gate, np.interp(t, *zip(*on)), np.interp(t - gate, *zip(*rel))))
            out[n.start:n.start + len(t)] = np.clip(levels[0] / np.maximum(levels[1], 1), 0, 1)
    return out


class Grid:
    """Bildruta -> (mönster, rad, tick) när mönstren kan ha olika många rader per slag."""

    def __init__(self, song, patterns, fpr, speed, frames):
        self.speed = speed
        self.row = np.array([song.to_step(f) for f in range(frames)]) * song.grid / fpr
        self.first, self.sp = [], []
        at = 0
        for rows in patterns:
            sp = next((c.arg for c in rows[0] if c.fx == 0xF), speed)
            self.first.append(at)
            self.sp.append(sp)
            at += len(rows) * sp / speed
        self.end = at

    def at(self, frame):
        tick = round(self.row[min(frame, len(self.row) - 1)] * self.speed)
        p = max(0, int(np.searchsorted(self.first, tick / self.speed + 1e-6, "right")) - 1)
        return (p, *divmod(max(0, tick - round(self.first[p] * self.speed)), self.sp[p]))


def rewrite(ch, ci, patterns, grid):
    """Gör om spårets celler till noter och notslut. Ger avvikelsen från noten, i halvtoner per bildruta."""
    away = np.zeros(len(grid.row))
    notes = sorted(ch["notes"], key=lambda n: n.start)
    spots = [grid.at(n.start) for n in notes]
    starts = {(p, r) for p, r, _ in spots}
    for p, rows in enumerate(patterns):
        for r, rw in enumerate(rows):
            c = rw[ci]
            if c.note == KEYOFF:
                c.note = 0
            fx = [(f, a) for f, a in [(c.fx, c.arg), *c.more] if f in (3, 0xF) or f == 0xE and a >> 4 == 0xD]
            (c.fx, c.arg), c.more = (fx or [(0, 0)])[0], fx[1:]
            c.vol, c.fade = (c.vol if (p, r) in starts else 0), None
    for i, n in enumerate(notes):
        p0, r0, _ = spots[i]
        if p0 >= len(patterns) or r0 >= len(patterns[p0]) or not patterns[p0][r0][ci].note:
            continue
        nxt = spots[i + 1] if i + 1 < len(notes) else (len(patterns), 0, 0)
        off = min(max(n.gate_off, n.start + 1), n.end)
        p1, r1, t1 = grid.at(off)
        if (p1, r1) == (p0, r0):                              # ryms inom raden: notslut på nästa
            r1, t1 = r1 + 1, 0
        real = real_pitch(n)
        note = patterns[p0][r0][ci].note - 1 + MIDI
        base = np.full(len(real), float(note))
        # bundna noter i mönstret: från den raden räknas avvikelsen från den nya noten
        p, r = p0, r0 + 1
        while True:
            if p < len(patterns) and r >= len(patterns[p]):
                p, r = p + 1, 0
            if p >= len(patterns) or (p, r) >= nxt[:2]:
                break
            c = patterns[p][r][ci]
            if c.note and (p, r) >= (p1, r1):                 # efter släppet: inget nytt anslag, böj i stället
                c.note = 0
            if (p, r) >= (p1, r1 + (t1 > 0)):                 # på släppets egen rad går arpeggiot fram till släppet
                c.fx = c.arg = 0
                c.more = []
            elif c.note:
                x = grid.first[p] + r * grid.sp[p] / grid.speed
                f = int(np.searchsorted(grid.row, x - 0.25 / grid.speed)) - n.start
                base[max(f, 0):] = c.note - 1 + MIDI
            r += 1
        end = min(len(away), n.end)
        away[n.start:end] = (real - base)[:end - n.start]
        after = notes[i + 1].start if i + 1 < len(notes) else len(away)
        if end > n.start:
            away[end:after] = away[end - 1]                   # svansen behåller sin tonhöjd
        if p1 < len(patterns) and r1 >= len(patterns[p1]):
            p1, r1 = p1 + 1, 0
        if p1 < len(patterns) and (p1, r1) < nxt[:2] and not patterns[p1][r1][ci].note:
            c = patterns[p1][r1][ci]
            if t1:
                c.more = [x for x in [(c.fx, c.arg), *c.more] if any(x)]
                c.note, c.fx, c.arg = 0, 0x14, t1
            else:
                c.note, c.fx, c.arg, c.more = KEYOFF, 0, 0, []
    return away


def _device(index, name, controls):
    """*Instr. Automation: tonhöjden först, sedan ett makro eller en ratt per svep."""
    slots = [(surge.PITCH, 0.5)] + [(surge.DIRECT.get(c[0], i), c[4][0]) for i, c in enumerate(controls)]
    return ('<InstrumentAutomationDevice type="InstrumentAutomationDevice">' + xrns.PRESET + xrns._tag("CustomDeviceName", name)
            + "<IsMaximized>true</IsMaximized><IsSelected>false</IsSelected>" + xrns._knob("IsActive", "1.0")
            + "".join(xrns._tag(f"ParameterNumber{i}", number) + xrns._knob(f"ParameterValue{i}", f"{value:.4g}")
                      for i, (number, value) in enumerate(slots))
            + xrns._tag("LinkedInstrument", index) + "</InstrumentAutomationDevice>")


class Lane:
    """Skriver ett spårs noter. En bunden ton läggs i den andra kolumnen medan den förra ännu ljuder, så att synten
    byter tonhöjd utan nytt anslag."""

    def __init__(self):
        self.column, self.sounding = 0, False

    def lines(self, cells, speed):
        out = []
        for r, c in enumerate(cells):
            notes = [{}, {}]
            fx = [(c.fx, c.arg), *c.more]
            delay = next((a & 15 for f, a in fx if f == 0xE and a >> 4 == 0xD), 0)
            cut = next((a for f, a in fx if f == 0x14), None)
            if c.note == KEYOFF or cut is not None and not c.note:
                if self.sounding:
                    notes[self.column] = {"Note": "OFF"}
                    delay = cut or 0
                    self.sounding = False
            elif c.note:
                if any(f == 3 for f, _ in fx) and self.sounding:
                    notes[self.column] = {"Note": "OFF", "Delay": f"{256 // speed:02X}"}       # en tick senare
                    self.column = 1 - self.column
                elif not self.sounding:
                    self.column = 0
                notes[self.column] = {"Note": xrns.note_name(c.note - 1), "Instrument": f"{c.lane:02X}"}
                if 0x10 <= c.vol <= 0x50:
                    notes[self.column]["Volume"] = f"{(c.vol - 0x10) * 2:02X}"
                self.sounding = True
            if delay:
                notes[self.column]["Delay"] = f"{min(255, round(delay * 256 / speed)):02X}"
            while notes and not notes[-1]:
                notes.pop()
            out.append(xrns._line(r, notes, []))
        return "".join(out)


def _instrument(name, plugin):
    return (f"<Instrument>{xrns.PRESET}" + xrns._tag("Name", name) + "<GlobalProperties>"
            + "".join(xrns._knob(f"Macro{i}", 50, f"Macro {i + 1}") for i in range(8)) + "</GlobalProperties>" + plugin + "</Instrument>")


def document(title, author, bpm, lpb, speed, instruments, tracks, bodies, order, restart=None, master=1):
    """tracks: [(namn, notkolumner, effektkolumner, volym syns, fördröjning syns, enheter)]"""
    tag, knob = xrns._tag, xrns._knob
    lanes = "".join(
        f'<SequencerTrack type="SequencerTrack">{tag("Name", name)}' + tag("NumberOfVisibleNoteColumns", wide)
        + tag("NumberOfVisibleEffectColumns", columns) + tag("VolumeColumnIsVisible", vol)
        + "<PanningColumnIsVisible>false</PanningColumnIsVisible>" + tag("DelayColumnIsVisible", delay)
        + xrns._mixer("TrackMixerDevice", "Mixer", devices=devices) + "</SequencerTrack>"
        for name, wide, columns, vol, delay, devices in tracks)
    loop = "" if restart is None else (f"<LoopSelection><CursorPos>{restart}</CursorPos>"
                                       f"<RangePos>{len(order) - 1}</RangePos></LoopSelection>")
    return ('<?xml version="1.0" encoding="UTF-8"?>\n<RenoiseSong doc_version="67"><GlobalSongData>'
            + tag("BeatsPerMin", f"{bpm:.6g}") + tag("LinesPerBeat", lpb) + tag("TicksPerLine", speed)
            + tag("SongName", title) + tag("Artist", author)
            + "<PitchEffectsCompatibilityMode>true</PitchEffectsCompatibilityMode></GlobalSongData><Instruments>"
            + "".join(instruments) + f"</Instruments><Tracks>{lanes}"
            '<SequencerMasterTrack type="SequencerMasterTrack"><Name>Mst</Name>'
            + tag("NumberOfVisibleEffectColumns", master)
            + xrns._mixer("MasterTrackMixerDevice", "Mixer & Transport", 0.707945764,
                          knob("BpmAutomator", f"{bpm:.6g}") + knob("LpbAutomator", lpb) + knob("TplAutomator", speed))
            + f"</SequencerMasterTrack></Tracks><PatternPool><Patterns>{''.join(bodies)}</Patterns></PatternPool>"
            "<PatternSequence><SequenceEntries>"
            + "".join(f"<SequenceEntry><Pattern>{p}</Pattern></SequenceEntry>" for p in order)
            + f"</SequenceEntries>{loop}</PatternSequence></RenoiseSong>")


def pattern(lines, tracks, master="", name=""):
    """tracks: [(rader, automation)]"""
    return ("<Pattern>" + (xrns._tag("Name", name) if name else "") + f"<NumberOfLines>{lines}</NumberOfLines><Tracks>"
            + "".join(f'<PatternTrack type="PatternTrack">{xrns.PRESET}<Lines>{x}</Lines>'
                      + (f"<Automations><Envelopes>{e}</Envelopes></Automations>" if e else "") + "</PatternTrack>" for x, e in tracks)
            + f'<PatternMasterTrack type="PatternMasterTrack">{xrns.PRESET}{master}</PatternMasterTrack></Tracks></Pattern>')


def export(song, sidlog, path, m8580=False):
    if not surge.TEMPLATE.exists():
        raise ValueError("--vst needs the free synth Surge XT, which was not found")
    song = xrns._join_pairs(song)
    song.layout = "instrument"
    chans = allocate_channels(song)
    patterns, restart, fpr, speed, _, speeds, notes = build_patterns(song, chans, sidlog.clock, rich=True)
    row = fpr / song.fps
    lpb = 4 if 60 / (4 * row) <= 200 else 8
    bpm = 60 / (lpb * row)
    grid = Grid(song, patterns, fpr, speed, len(sidlog.regs))

    keep, used, instruments = [], {}, []
    lanes, count, played = [], {}, 0
    # trummornas samplingar och synten ska ha samma volym i förhållande till varandra som i SID:en
    is_drum = lambda ins: ins.drum or ins.digi or bool(ins.kit)
    sounds = {i: instrument_samples(song.instruments[i], sidlog, m8580)
              for i in {ch["notes"][0].inst for ch in chans} if is_drum(song.instruments[i])}
    gain = min([GAIN] + [32000 / max(1, np.abs(x.data).max()) for ss in sounds.values() for x in ss])
    for ci, ch in enumerate(chans):
        i = ch["notes"][0].inst
        ins = song.instruments[i]
        count[i] = count.get(i, 0) + 1
        drums = is_drum(ins)
        if drums and i in used:
            index = used[i]
        else:
            index = used[i] = len(instruments)
            instruments.append(None)
        name = f"{index:02X} {ins.name}" + (f" ({count[i]})" if drums and count[i] > 1 else "")
        for rows in patterns:
            for rw in rows:
                if rw[ci].inst:
                    rw[ci].inst = index + 1
        if drums:
            keep.append((index, i))
            lanes.append((name, "", None, None, []))
            continue
        away = rewrite(ch, ci, patterns, grid)
        for c in (rw[ci] for rows in patterns for rw in rows):
            c.lane = index
        still, controls = _controls(ins, sidlog, m8580)
        struck = hit(ch["notes"], song.fps)
        release = surge.release_time(ins.sr, sidlog.clock, tail(ch["notes"], song.fps), struck)
        fxp = surge.patch(ins.name, still, ins.ad, ins.sr, sidlog.clock, m8580, [c[:3] for c in controls],
                          level=20 * float(np.log10(gain)), lead=lead(ins, still, sidlog.clock, song.fps),
                          release=release, hit=struck)
        instruments[index] = _instrument(ins.name, surge.plugin(fxp))
        volume = loudness(ch["notes"], song.instruments, len(away), song.fps, sidlog.clock)
        cut = silence(ch["notes"], len(away), song.fps, release)
        if cut is not None:
            volume = cut if volume is None else volume * cut
        lanes.append((name, _device(index, "Surge XT", controls), away, volume, controls))
        played += 1

    packed = []
    for index, i in keep:
        if instruments[index] is None:
            ins, sets = song.instruments[i], [((), sounds[i])]
            instruments[index] = xrns._instrument(ins, [], sets, row / speed, sidlog.clock)
            packed.append((index, ins, sets))
    columns = [xrns._columns([rw[ci] for rows in patterns for rw in rows]) for ci in range(len(chans))]
    shown = [(any(rw[ci].vol for rows in patterns for rw in rows),
              any(f in (0xE, 0x14) for rows in patterns for rw in rows for f, _ in [(rw[ci].fx, 0), *rw[ci].more]))
             for ci in range(len(chans))]
    writers = [None if away is None else Lane() for _, _, away, _, _ in lanes]
    two = [w is not None and any(f == 3 for rows in patterns for rw in rows for f, _ in [(rw[ci].fx, 0), *rw[ci].more])
           for ci, w in enumerate(writers)]
    tracks = [(name, 1 + two[ci], 1, shown[ci][0], shown[ci][1] or two[ci], device) if writers[ci] else
              (name, 1, columns[ci], *shown[ci], device) for ci, (name, device, *_) in enumerate(lanes)]

    bodies, order, seen = [], [], {}
    for p, rows in enumerate(patterns):
        sp = grid.sp[p]
        here = (grid.row - grid.first[p]) * speed / sp
        for c in rows[0]:
            if c.fx == 0xF:
                c.fx = c.arg = 0
        out = []
        for ci, (_, _, away, volume, controls) in enumerate(lanes):
            cells, curves = [rw[ci] for rw in rows], ""
            if away is not None:
                curves = xrns._pitch_automation(np.clip(away, -REACH, REACH), here, 1, 1, len(rows), 1 / sp, REACH)
                if volume is not None:
                    curves += xrns._automation(FULL * volume, here, 0, 2, len(rows), 1 / sp)
                curves += "".join(
                    xrns._pitch_automation((c[4] - 0.5) * 2 * REACH, here, 1, 2 + k, len(rows), 1 / sp, REACH) if c[0] in surge.DIRECT
                    else xrns._automation(c[4], here, 1, 2 + k, len(rows), 1 / sp) for k, c in enumerate(controls))
            out.append((writers[ci].lines(cells, sp) if writers[ci] else xrns._track(cells, sp, columns[ci]), curves))
        master = "<Lines>" + xrns._line(0, [], [("ZL", lpb * speed // sp), ("ZK", sp)]) + "</Lines>" if len(speeds) > 1 else ""
        body = pattern(len(rows), out, master)
        if body not in seen:
            seen[body] = len(bodies)
            bodies.append(body)
        order.append(seen[body])

    xml = document(song.title, song.author, bpm, lpb, speed, instruments, tracks, bodies, order,
                   restart if song.loop_step is not None else None, 2 if len(speeds) > 1 else 1)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("Song.xml", xml)
        for index, ins, sets in packed:
            name = ins.name.replace("/", "_")
            for k, s in enumerate(sets[0][1]):
                data = np.clip(np.round(s.data * gain), -32768, 32767).astype(np.int16)
                z.writestr(f"SampleData/Instrument{index:02d} ({name})/Sample{k:02d} ({name}).flac", xrns.flac(data))
    notes.pop("effects that did not fit", None)            # gäller bara böjningar, och de ligger i automationen
    return dict(channels=len(chans), rows=sum(map(len, patterns)), patterns=len(bodies), speed="/".join(map(str, speeds)),
                bpm=f"{bpm:.4g}", synths=played, notes=notes)
