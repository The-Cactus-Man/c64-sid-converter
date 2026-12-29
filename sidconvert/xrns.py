"""Export till Renoise eget format (.xrns): en zip med Song.xml och samplingar som FLAC.

Bygger på samma rader som XM-exporten men skriver Renoise egna effekter, så att inget tappas i en import."""
import struct
import zipfile
from copy import deepcopy
from xml.sax.saxutils import escape

import numpy as np

from .model import Segment
from .sweep import find_sweeps, layers, simplify
from .xm import KEYOFF, allocate_channels, build_patterns, volume_envelope

NAMES = ("C-", "C#", "D-", "D#", "E-", "F-", "F#", "G-", "G#", "A-", "A#", "B-")


def _crc(data, poly, bits):
    top, mask, c = 1 << bits - 1, (1 << bits) - 1, 0
    for b in data:
        c ^= b << bits - 8
        for _ in range(8):
            c = (c << 1 ^ poly if c & top else c << 1) & mask
    return c


def _crc16_table():
    out = []
    for b in range(256):
        c = b << 8
        for _ in range(8):
            c = (c << 1 ^ 0x8005 if c & 0x8000 else c << 1) & 0xFFFF
        out.append(c)
    return out


CRC16 = _crc16_table()


def flac(x, rate=44100, block=4096):
    """Okomprimerad FLAC (bara verbatim-block), mono 16 bitar. Zip-filen komprimerar i stället."""
    info = struct.pack(">HH", block, block) + bytes(6)
    info += (rate << 44 | 0 << 41 | 15 << 36 | len(x)).to_bytes(8, "big") + bytes(16)
    out = [b"fLaC\x80" + len(info).to_bytes(3, "big") + info]
    for i in range(0, len(x), block):
        part = np.asarray(x[i:i + block], ">i2")
        n = i // block                                   # blocknumret kodas som UTF-8
        head = b"\xff\xf8\x70\x08" + chr(n).encode("utf-8") + struct.pack(">H", len(part) - 1)
        frame = head + bytes([_crc(head, 0x07, 8), 0x02]) + part.tobytes()
        c = 0
        for b in frame:
            c = (c << 8 & 0xFFFF) ^ CRC16[c >> 8 ^ b]
        out.append(frame + struct.pack(">H", c))
    return b"".join(out)


def note_name(n):
    n = min(max(n, 0), 119)
    return f"{NAMES[n % 12]}{n // 12}"


def _tag(name, value):
    if isinstance(value, bool):
        value = "true" if value else "false"
    return f"<{name}>{escape(str(value))}</{name}>"


PITCH_RANGE = 96               # halvtoner åt varje håll för tonhöjdsmakrot
PRESET = ("<SelectedPresetName>Init</SelectedPresetName><SelectedPresetLibrary>Bundled Content</SelectedPresetLibrary>"
          "<SelectedPresetIsModified>false</SelectedPresetIsModified>")


def _knob(name, value, label="", extra=""):
    return (f"<{name}><Value>{value}</Value><Visualization>Device only</Visualization>"
            + (_tag("Name", label) if label else "") + extra + f"</{name}>")


def _join_pairs(song):
    """Stämmor som växlar mellan två tonhöjder varannan ruta delas i två toner i format som bara har noter.
    Här räcker en ton, med växlingen som automation av tonhöjden."""
    song = deepcopy(song)
    for ins in song.instruments:
        ins.notes = [n for n in ins.notes if not n.ghost]
        for n in ins.notes:
            if n.raw is not None:
                n.level, n.vib_depth = 1.0, 0.0
                n.segments = [Segment(n.start, n.end, n.segments[0].pitch)]
    return song


def _swing(ins, frames):
    """Tonhöjden för sådana toner, i halvtoner från noten per bildruta, eller None."""
    if all(n.raw is None for n in ins.notes):
        return None
    out = np.zeros(frames)
    for n in ins.notes:
        if n.raw is not None:
            q = n.raw[:max(0, frames - n.start)]
            out[n.start:n.start + len(q)] = np.clip(q - n.segments[0].pitch, -PITCH_RANGE, PITCH_RANGE)
    return out


def _pitch_automation(swing, rows, device, parameter, length, tick, reach=PITCH_RANGE):
    """Ett värde per bildruta som ligger still tills nästa, som i SID:en. tick: rader per tick.
    Bytet sker en kvarts tick före bildrutan. Renoise läser värdet vid varje tick, så kommer bytet det minsta
    för sent hörs det gamla värdet en ruta till och växlingen går för långsamt."""
    t, v = np.floor((rows - tick / 4) * 256).astype(int), 0.5 + swing / (2 * reach)
    end = length * 256 - 1
    now = v[max(0, int(np.searchsorted(t, 0, "right")) - 1)]
    points = [(0, now)]
    for i in range(int(np.searchsorted(t, 0, "right")), int(np.searchsorted(t, end))):
        if v[i] != now:
            if t[i] - 1 > points[-1][0]:
                points.append((t[i] - 1, now))
            now = v[i]
            if t[i] > points[-1][0]:
                points.append((t[i], now))
    if len(points) > 1 and end > points[-1][0]:
        points.append((end, now))
    return _envelope(points, device, parameter, length, 5)


def _macros(sweeps, corners, pitch=False):
    """Ett makro per svep, som tonar mellan lagren. Byts instrumentet ut kan makrot kopplas till något i det nya."""
    # volymrattens område är 0-2 (uppmätt i Renoise 3.5.3), så halva makrots väg är full styrka
    out = "<GlobalProperties>"
    for i in range(8):
        if pitch and i == len(sweeps):
            last = 1 + sum(len(w.weights[0]) for w in sweeps) + 1             # efter volymkurvan
            maps = "".join("<Mapping><DestChainType>ModulationSet</DestChainType>" + _tag("DestChainIndex", k)
                           + _tag("DestDeviceIndex", last) + "<DestParameterIndex>1</DestParameterIndex>"
                           "<Min>0.0</Min><Max>1.0</Max><Scaling>Linear</Scaling></Mapping>" for k in range(len(corners)))
            out += _knob(f"Macro{i}", 50, "Pitch", f"<Mappings>{maps}</Mappings>")
            continue
        if i >= len(sweeps):
            out += _knob(f"Macro{i}", 50, f"Macro {i + 1}")
            continue
        first = 1 + sum(len(w.weights[0]) for w in sweeps[:i])
        maps = "".join("<Mapping><DestChainType>ModulationSet</DestChainType>" + _tag("DestChainIndex", k)
                       + _tag("DestDeviceIndex", first + d) + "<DestParameterIndex>1</DestParameterIndex>"
                       + _tag("Min", (1 - on) / 2) + _tag("Max", on / 2) + "<Scaling>Linear</Scaling></Mapping>"
                       for k, c in enumerate(corners) for d, on in enumerate(c[i]))
        out += _knob(f"Macro{i}", f"{100 * sweeps[i].curve[0]:.4g}", sweeps[i].name, f"<Mappings>{maps}</Mappings>")
    return (out + _knob("PitchbendMacro", 50, "Pitchbend") + _knob("ModulationWheelMacro", "0.0", "Modulation")
            + _knob("ChannelPressureMacro", "0.0", "Channel Pressure") + "</GlobalProperties>")


def _macro_device(index, ins, sweeps):
    """Enheten i spåret som låter automationen styra instrumentets makron."""
    value = [f"{sweeps[i].curve[0]:.4g}" if i < len(sweeps) else 0.5 for i in range(8)]
    return (f'<InstrumentMacroDevice type="InstrumentMacroDevice">{PRESET}' + _tag("CustomDeviceName", ins.name)
            + "<IsMaximized>true</IsMaximized><IsSelected>false</IsSelected>" + _knob("IsActive", "1.0")
            + "".join(_knob(f"ParameterValue{i}", v) for i, v in enumerate(value)) + _knob("PitchbendValue", 0.5)
            + _knob("ModulationValue", "0.0") + _knob("ChannelPressureValue", "0.0")
            + _knob("PhraseProgrammValue", "1.0") + _tag("LinkedInstrument", index) + "</InstrumentMacroDevice>")


def _automation(curve, rows, device, parameter, length, tick):
    """curve: värde per bildruta, rows: bildrutornas rad räknat från mönstrets början, tick: rader per tick."""
    t = (rows - tick / 2) * 256                          # strax före raden, så att tonen börjar med rätt klang
    end = length * 256 - 1
    at = lambda x: float(np.interp(x, t, curve))
    points = [(0, at(0))]
    for i in range(max(1, int(np.searchsorted(t, 0, "right"))), int(np.searchsorted(t, end))):
        x = round(t[i])
        if abs(curve[i] - curve[i - 1]) > 0.1 and x - 1 > points[-1][0]:
            points.append((x - 1, float(curve[i - 1])))  # hopp: ligg kvar ända fram
        if x > points[-1][0]:
            points.append((x, float(curve[i])))
    if end > points[-1][0]:
        points.append((end, at(end)))
    return _envelope(simplify(points), device, parameter, length, 3)


def _envelope(points, device, parameter, length, digits):
    return (f"<Envelope>{_tag('DeviceIndex', device)}{_tag('ParameterIndex', parameter)}<Envelope><PlayMode>Lines</PlayMode>"
            f"<Length>{length * 256}</Length><ValueQuantum>0.0</ValueQuantum><Polarity>Unipolar</Polarity><Points>"
            + "".join(f"<Point>{x},{y:.{digits}f},0.0</Point>" for x, y in points) + "</Points></Envelope></Envelope>")


def _mixer(kind, name, volume="1.0", extra="", devices=""):
    """Varje spår måste ha en mixer, annars kraschar Renoise när låten ritas upp."""
    return (f'<FilterDevices>{PRESET}<Devices><{kind} type="{kind}">{PRESET}' + _tag("CustomDeviceName", name)
            + "<IsMaximized>true</IsMaximized><IsSelected>false</IsSelected>" + _knob("IsActive", "1.0")
            + _knob("Panning", 0.5) + _knob("Volume", "1.0") + _knob("Surround", "0.0") + _knob("PostPanning", 0.5)
            + _knob("PostVolume", volume) + "<SmoothParameterChanges>true</SmoothParameterChanges>" + extra
            + f"</{kind}>{devices}</Devices></FilterDevices>")


def _sample(ins, s, layer=0, volume=1.0):
    """Tonhöjden läggs i grundtonen och finstämningen, så att alla samplingar kan ha 44,1 kHz."""
    base = s.root - 12 - 12 * float(np.log2(s.rate / 44100))
    root = round(base)
    fine = min(127, max(-127, round((root - base) * 128)))
    move, root = min(root, 0), max(root, 0)
    loop = _tag("LoopMode", "Off")
    if s.loop:
        loop = _tag("LoopMode", "Forward") + _tag("LoopStart", s.loop[0]) + _tag("LoopEnd", s.loop[0] + s.loop[1])
    lo, hi = max(0, s.lo - 12), min(119, s.hi - 12)
    return (f"<Sample>{PRESET}" + _tag("Name", ins.name) + _tag("Volume", f"{volume:.6g}") + _tag("Transpose", -move) + _tag("Finetune", fine)
            + _tag("NewNoteAction", "Cut") + loop + _tag("ModulationSetIndex", layer)
            + "<Mapping><Layer>Note-On Layer</Layer>" + _tag("BaseNote", root) + _tag("NoteStart", lo)
            + _tag("NoteEnd", hi) + "</Mapping></Sample>")


def _loudness(sets):
    """Ett mittlager kan vara starkare än de andra. Då sparas det svagare och höjs i samplingens volym,
    så att det inte sänker hela låten."""
    peak = [max(np.abs(s.data).max() for s in ss) for _, ss in sets]
    ends = [p for p, (c, _) in zip(peak, sets) if (0, 1) not in c]
    return [min(4.0, max(1.0, p / max(ends))) for p in peak]


def _instrument(ins, sweeps, sets, tick, clock, pitch=False):
    env = ""
    if not ins.drum:
        pts, sus, fade = volume_envelope(ins, tick, clock)
        points = "".join(f"<Point>{x},{y / 64:.6g},0.0</Point>" for x, y in pts)
        env = ('<SampleCompatibilityModulationDevice type="SampleCompatibilityModulationDevice">'
               + PRESET + "<IsActive><Value>1.0</Value></IsActive><Target>Volume</Target><Operator>*</Operator>"
               "<EnvelopeIsActive>true</EnvelopeIsActive><EnvelopeSustainIsActive>true</EnvelopeSustainIsActive>"
               + _tag("EnvelopeSustainPos", pts[sus][0]) + "<EnvelopeLoopMode>Off</EnvelopeLoopMode>"
               + f"<EnvelopeDecay><Value>{fade}</Value></EnvelopeDecay>" + "<EnvelopeNodes><PlayMode>Lines</PlayMode><Length>325</Length>"
               f"<Points>{points}</Points></EnvelopeNodes></SampleCompatibilityModulationDevice>")
    corners = [c for c, _ in sets]
    chains = ""
    for k, c in enumerate(corners):
        blend = "".join('<SampleOperandModulationDevice type="SampleOperandModulationDevice">' + PRESET
                        + _tag("CustomDeviceName", w.name) + _knob("IsActive", "1.0")
                        + "<Target>Volume</Target><Operator>*</Operator><Bipolar>false</Bipolar><TempoSynced>false</TempoSynced>"
                        + _knob("Value", f"{w.curve[0] if on else 1 - w.curve[0]:.4g}") + "</SampleOperandModulationDevice>"
                        for w, ons in zip(sweeps, c) for on in ons)
        mixer = '<SampleMixerModulationDevice type="SampleMixerModulationDevice"/>'
        move = ""
        if pitch:
            mixer = mixer[:-2] + ">" + _tag("PitchModulationRange", PITCH_RANGE) + "</SampleMixerModulationDevice>"
            move = ('<SampleOperandModulationDevice type="SampleOperandModulationDevice">' + PRESET
                    + _tag("CustomDeviceName", "Pitch") + _knob("IsActive", "1.0")
                    + "<Target>Pitch</Target><Operator>+</Operator><Bipolar>true</Bipolar><TempoSynced>false</TempoSynced>"
                    + _knob("Value", 0.5) + "</SampleOperandModulationDevice>")
        chains += ("<ModulationSet>" + PRESET + "<Devices>" + mixer + blend + env + move + "</Devices>" + _tag("Name", f"Set {k + 1:02d}") + "</ModulationSet>")
    return (f"<Instrument>{PRESET}" + _tag("Name", ins.name) + _macros(sweeps, corners, pitch) + "<SampleGenerator><Samples>"
            + "".join(_sample(ins, s, k, v) for k, ((_, samples), v) in enumerate(zip(sets, _loudness(sets))) for s in samples)
            + f"</Samples><ModulationSets>{chains}</ModulationSets>"
            f"<SelectedModulationSetIndex>0</SelectedModulationSetIndex><SplitMap>{PRESET}</SplitMap></SampleGenerator></Instrument>")


def _line(index, notes, effects):
    if not any(notes) and not effects:
        return ""
    out = f'<Line index="{index}">'
    if any(notes):
        out += "<NoteColumns>" + "".join(
            "<NoteColumn>" + "".join(_tag(k, v) for k, v in n.items()) + "</NoteColumn>" for n in notes) + "</NoteColumns>"
    if effects:
        out += "<EffectColumns>" + "".join(
            f"<EffectColumn><Value>{e[1]:02X}</Value><Number>{e[0]}</Number></EffectColumn>" if e else "<EffectColumn/>"
            for e in effects) + "</EffectColumns>"
    return out + "</Line>"


def _track(cells, speed, columns):
    """Översätt ett spår från XM-celler till Renoise-rader. Toningar (0I/0O) står efter de andra effekterna,
    i kolumn nummer columns."""
    lines = []
    late = None                                          # notslut som inte fick plats på tonens egen rad
    for r, c in enumerate(cells):
        note, fx = {}, []
        if c.note == KEYOFF:
            note["Note"] = "OFF"
        elif c.note:
            note["Note"] = note_name(c.note - 1)
            if c.inst:
                note["Instrument"] = f"{c.inst - 1:02X}"
        elif late:
            note["Note"] = "OFF"
        late = None
        if c.start is not None and c.inst:
            note["Volume"] = f"{min(128, c.start // 2):02X}"
        elif c.note == KEYOFF and c.vol == 0x10:
            note["Volume"] = "C0"                        # klipp direkt: volym 00 på ett OFF gör ingenting i Renoise
        elif c.fade is None and 0x10 <= c.vol <= 0x50:
            note["Volume"] = f"{(c.vol - 0x10) * 2:02X}"
        for f, a in [(c.fx, c.arg), *c.more]:
            if f == 0 and a:
                fx.append(("0A", a))
            elif f in (1, 2):                            # per tick, som i XM (se PitchEffectsCompatibilityMode)
                fx.append(("0U" if f == 1 else "0D", a))
            elif f == 3:
                fx.append(("0G", 0xFF))
            elif f == 4:
                fx.append(("0V", a))
            elif f == 0xE and a >> 4 in (1, 2):
                step = round((a & 15) / max(1, speed - 1))   # en gång per rad i XM, här delat på radens ticks
                if step:
                    fx.append(("0U" if a >> 4 == 1 else "0D", step))
            elif f == 0xE and a >> 4 == 0xD:
                note["Delay"] = f"{min(255, round((a & 15) * 256 / speed)):02X}"
            elif f == 0x14:
                if note.get("Note"):                     # tonen börjar och slutar på samma rad
                    fx.append(("0C", min(a, 15)))
                    late = True
                else:
                    note["Note"] = "OFF"
                    if a:
                        note["Delay"] = f"{min(255, round(a * 256 / speed)):02X}"
        fx.sort(key=lambda e: e[0] != "0A")              # arpeggiot alltid i första kolumnen
        if c.fade:
            fx += [None] * (columns - 1 - len(fx)) + [("0I" if c.fade > 0 else "0O", min(255, abs(c.fade)))]
        lines.append(_line(r, [note], fx))
    return "".join(lines)


def _columns(cells):
    """Så många effektkolumner som spåret behöver."""
    plain = max(sum(bool(f == 0 and a or f in (1, 2, 3, 4) or f == 0xE and a >> 4 in (1, 2) or f == 0x14 and c.note)
                    for f, a in [(c.fx, c.arg), *c.more]) for c in cells)
    return max(1, plain + any(c.fade for c in cells))


def export(song, sidlog, path, m8580=False):
    if song.sweeps:
        song = _join_pairs(song)
    chans = allocate_channels(song)
    patterns, restart, fpr, speed, _, speeds, notes = build_patterns(song, chans, sidlog.clock, rich=True)
    row = fpr / song.fps                                 # sekunder per rad
    lpb = 4 if 60 / (4 * row) <= 200 else 8
    bpm = 60 / (lpb * row)
    bodies, order, seen, used = [], [], {}, {}
    columns = [_columns([rw[ci] for rows in patterns for rw in rows]) for ci in range(len(chans))]
    # varianter av instrument som bara XM behöver tas bort
    playing = {c.inst - 1 for rows in patterns for rw in rows for c in rw if c.inst}
    keep = [i for i, ins in enumerate(song.instruments) if i in playing or ins.source is None]
    for rows in patterns:
        for c in (c for rw in rows for c in rw if c.inst):
            c.inst = keep.index(c.inst - 1) + 1
    instruments = [song.instruments[i] for i in keep]
    sweeps = [find_sweeps(i, sidlog, m8580) if song.sweeps else [] for i in instruments]
    swings = [_swing(i, len(sidlog.regs)) if song.sweeps else None for i in instruments]
    # ett makro gäller hela instrumentet, så kurvan läggs i det spår där instrumentet spelar mest
    devices = [[] for _ in chans]
    for i, w in enumerate(sweeps):
        if w or swings[i] is not None:
            count = [sum(n.inst == keep[i] for n in ch["notes"]) for ch in chans]
            devices[count.index(max(count))].append(i)
    at_row = np.array([song.to_step(f) for f in range(len(sidlog.regs))]) * song.grid / fpr
    first = 0
    for rows in patterns:
        sp = next((c.arg for c in rows[0] if c.fx == 0xF), speed)
        for c in rows[0]:
            if c.fx == 0xF:
                c.fx = c.arg = 0
        tracks = []
        size = len(rows) * sp / speed                    # i vanliga rader
        here = (at_row - first) * speed / sp
        for ci in range(len(chans)):
            curves = ""
            for d, i in enumerate(devices[ci]):
                if any(at_row[n.start] < first + size and at_row[min(n.end, len(at_row) - 1)] > first
                       for n in instruments[i].notes):
                    curves += "".join(_automation(w.curve, here, d + 1, k + 1, len(rows), 1 / sp)
                                      for k, w in enumerate(sweeps[i]))
                    if swings[i] is not None:
                        curves += _pitch_automation(swings[i], here, d + 1, len(sweeps[i]) + 1, len(rows), 1 / sp)
            tracks.append('<PatternTrack type="PatternTrack">' + PRESET + '<Lines>' + _track([rw[ci] for rw in rows], sp, columns[ci])
                          + "</Lines>" + (f"<Automations><Envelopes>{curves}</Envelopes></Automations>" if curves else "")
                          + "</PatternTrack>")
        first += size
        master = ""
        if len(speeds) > 1:                              # täta mönster: fler rader per slag, färre ticks per rad
            master = "<Lines>" + _line(0, [], [("ZL", lpb * speed // sp), ("ZK", sp)]) + "</Lines>"
        body = (f"<Pattern><NumberOfLines>{len(rows)}</NumberOfLines><Tracks>{''.join(tracks)}"
                f'<PatternMasterTrack type="PatternMasterTrack">{PRESET}{master}</PatternMasterTrack></Tracks></Pattern>')
        if body not in seen:
            seen[body] = len(bodies)
            bodies.append(body)
        order.append(seen[body])
    for ci in range(len(chans)):
        used[ci] = any(rw[ci].vol for rows in patterns for rw in rows), any(
            rw[ci].fx in (0xE, 0x14) for rows in patterns for rw in rows)

    everything = [layers(i, w, sidlog, m8580) for i, w in zip(instruments, sweeps)]
    gain = 30000 / max(np.abs(s.data).max() / v for sets in everything for (_, ss), v in zip(sets, _loudness(sets)) for s in ss)
    tick = row / speed
    names, count = [], {}
    for ch in chans:
        name = _track_name(ch)
        if song.layout == "instrument":                  # samma nummer som i instrumentlistan
            i = keep.index(ch["notes"][0].inst)
            count[i] = count.get(i, 0) + 1
            name = f"{i:02X} {instruments[i].name}" + (f" ({count[i]})" if count[i] > 1 else "")
        names.append(name)
    tracks = "".join(
        f'<SequencerTrack type="SequencerTrack"><Name>{escape(names[ci])}</Name>'
        "<NumberOfVisibleNoteColumns>1</NumberOfVisibleNoteColumns>" + _tag("NumberOfVisibleEffectColumns", columns[ci])
        + _tag("VolumeColumnIsVisible", used[ci][0]) + "<PanningColumnIsVisible>false</PanningColumnIsVisible>"
        + _tag("DelayColumnIsVisible", used[ci][1])
        + _mixer("TrackMixerDevice", "Mixer", devices="".join(_macro_device(i, instruments[i], sweeps[i]) for i in devices[ci]))
        + "</SequencerTrack>" for ci, ch in enumerate(chans))
    xml = ('<?xml version="1.0" encoding="UTF-8"?>\n<RenoiseSong doc_version="67"><GlobalSongData>'
           + _tag("BeatsPerMin", f"{bpm:.6g}") + _tag("LinesPerBeat", lpb) + _tag("TicksPerLine", speed)
           + _tag("SongName", song.title) + _tag("Artist", song.author)
           # utan läget blir arpeggion och vibraton fel när raden inte har 6 ticks
           + "<PitchEffectsCompatibilityMode>true</PitchEffectsCompatibilityMode></GlobalSongData><Instruments>"
           + "".join(_instrument(i, w, ss, tick, sidlog.clock, q is not None)
                     for i, w, ss, q in zip(instruments, sweeps, everything, swings))
           + f"</Instruments><Tracks>{tracks}"
           '<SequencerMasterTrack type="SequencerMasterTrack"><Name>Mst</Name>'
           f"<NumberOfVisibleEffectColumns>{2 if len(speeds) > 1 else 1}</NumberOfVisibleEffectColumns>"
           + _mixer("MasterTrackMixerDevice", "Mixer & Transport", 0.707945764,
                    _knob("BpmAutomator", f"{bpm:.6g}") + _knob("LpbAutomator", lpb) + _knob("TplAutomator", speed))
           + "</SequencerMasterTrack></Tracks>"
           f"<PatternPool><Patterns>{''.join(bodies)}</Patterns></PatternPool><PatternSequence><SequenceEntries>"
           + "".join(f"<SequenceEntry><Pattern>{p}</Pattern></SequenceEntry>" for p in order)
           + "</SequenceEntries>"
           + (f"<LoopSelection><CursorPos>{restart}</CursorPos><RangePos>{len(order) - 1}</RangePos></LoopSelection>"
              if song.loop_step is not None else "")
           + "</PatternSequence></RenoiseSong>")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("Song.xml", xml)
        for i, (ins, sets) in enumerate(zip(instruments, everything)):
            name = ins.name.replace("/", "_")
            for k, (s, v) in enumerate((s, v) for (_, ss), v in zip(sets, _loudness(sets)) for s in ss):
                data = np.clip(np.round(s.data * gain / v), -32768, 32767).astype(np.int16)
                z.writestr(f"SampleData/Instrument{i:02d} ({name})/Sample{k:02d} ({name}).flac", flac(data))
    return dict(channels=len(chans), rows=sum(map(len, patterns)), patterns=len(bodies),
                speed="/".join(map(str, speeds)), sweeps=sum(map(len, sweeps)), bpm=f"{bpm:.4g}", notes=notes)


def _track_name(ch):
    voices = sorted({n.voice for n in ch["notes"]})
    if voices == [3]:
        return "Digi"
    return "Voice " + "+".join(str(v + 1) for v in voices) + (" ghost" if all(n.ghost for n in ch["notes"]) else "")
