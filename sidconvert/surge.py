"""Ljud till den fria synten Surge XT, ett per instrument, med samma vågform och ADSR som i SID:en.

Utgår från mallen Init Saw i en installerad Surge XT, så att filen passar den versionen."""
import base64
import re
import struct
from collections import defaultdict
from pathlib import Path

import numpy as np

from .envelope import RATE, fall, gate_on, level_at

TEMPLATE = Path("C:/ProgramData/Surge XT/patches_factory/Templates/Init Saw.fxp")
MACRO = 7                      # modulationskällans nummer för det första makrot


# Uppmätt mot reSIDfp. Filtrets gräns i Hz för olika registervärden, och Surges resonans för SID:ens 0-15.
CUTOFF = {True: ((0, 2047), (30, 17000)),
          False: ((0, 64, 128, 256, 384, 512, 640, 800, 1100, 2047), (450, 525, 675, 1200, 2100, 3200, 4460, 7100, 11000, 18000))}
RESONANCE = ((0, 3, 6, 9, 12, 15), (0.2, 0.35, 0.38, 0.42, 0.5, 0.58))
FILTERS = {0x10: 1, 0x20: 6, 0x40: 4}                      # lågpass, bandpass, högpass, alla 12 dB
LOUDER = {True: 1.9, False: 0.1}     # så många dB starkare än SID:en (8580, 6581) är en ton med mallens volym
NOISE = ((36, 48, 60, 69, 80, 95), (-0.85, -0.75, -0.65, -0.5, -0.35, -0.15))     # brusets färg för olika toner
ENVELOPE = 6                   # LFO-formen
RING, SYNC, NOISY = 2, 3, 4    # axlar utöver pulsbredd (0) och filter (1)
LEAP = 5                       # sync där den styrande stämman hoppar
SIDE, SIDE_LEVEL = 6, 7        # den näst starkaste övertonen i en sådan sync: avstånd och styrka
DIRECT = {RING: 270, LEAP: 258, SIDE: 270}    # de ställs med oscillatorns egen tonhöjdsratt, för makron och sync-ratten glider i Surge
LABELS = "Pulse width", "Filter cutoff", "Ring mod", "Sync", "Noise", "Sync", "Sync 2", "Sync mix"
LFO1 = 17                      # modulationskällans nummer
FALL = 700                     # med form 2 tar SID:ens fall från full volym så här många steg i Surge


def _seconds(rate, clock, steps=255):
    return RATE[rate] * steps / clock


def _log2(sec):
    return float(np.clip(np.log2(max(sec, 1e-3)), -8, 5))


def cutoff_hz(value, m8580):
    return float(np.exp(np.interp(value, CUTOFF[bool(m8580)][0], np.log(CUTOFF[bool(m8580)][1])))) if not m8580 else \
        float(np.interp(value, *CUTOFF[True]))


def _semitones(value, m8580):
    return float(np.clip(12 * np.log2(cutoff_hz(value, m8580) / 440), -60, 70))


def _route(source, depth):
    return f'<modrouting source="{source}" depth="{depth:.6f}" muted="0" source_index="0" />'


TRIANGLE = 0.75                # reglaget som ger FM-triangeln samma styrka som de andra vågformerna


def _tone(osc, ctrl, pw, sync=False):
    """(värden, tillägg) för en oscillator med SID:ens vågform. Surges egen triangel glider mellan toner och gör snabba
    arpeggion otydliga. Den här är FM med SID-triangelns tredje, femte och sjunde delton, men den kan inte synkas."""
    o = f"a_osc{osc}_"
    if ctrl & 0x40:
        return {o + "type": 0, o + "param0": -1.0, o + "param1": pw / 4096}, {o + "param1": 'extend_range="0"'}
    if ctrl & 0x20:
        return {o + "type": 0, o + "param0": 0.0}, {}
    if not sync:
        return dict(zip([o + "type"] + [f"{o}param{i}" for i in range(7)], (6, 0.195, 2, 0.137, 6, 0.0, 0.0, 0.0))), {}
    return ({o + "type": 8, o + "param0": 0.0, o + "param1": 0.0, o + "param2": 1.0, o + "param3": 0.5},
            {o + "param2": 'deform_type="0"'})


def late_release(ad, sr, clock, gate):
    """Så många sekunder dröjer SID:en innan volymen faller efter släppet. Räknaren för decay har ofta redan passerat
    gränsen för release, och måste då gå runt sina 32768 steg först (ADSR-buggen)."""
    since = max(gate * clock - 255 * RATE[ad >> 4], 0)
    counter = since if since < RATE[ad & 15] else RATE[ad & 15] / 2
    return (32768 - counter) / clock if counter > RATE[sr & 15] else 0.0


def release_time(sr, clock, tail, hit=None):
    """Syntens release i sekunder. Efter halva tiden återstår en tiondel. Synten klipps inte av nästa ton som SID:en, så
    release får inte vara mycket längre än svansen.
    tail: så många sekunder hinner en släppt ton klinga i låten innan stämman tar nästa ton."""
    return min(_seconds(sr & 15, clock, FALL), (4 if hit is None else 10) * (tail + 0.05))   # en stöt är nästan bara svans


def patch(name, still, ad, sr, clock, m8580, sweeps=(), template=TEMPLATE, level=0.0, lead=None, release=None, hit=None, poly=False):
    """still: (kontrollregister, pulsbredd, cutoff, filterval, filterläge ...). sweeps: [(axel, lägsta, högsta)], ett makro var:
    pulsbredd, filter, den styrande stämmans avstånd i halvtoner (SYNC) eller brus i stället för tonen (NOISY).
    RING och LEAP har ingen makro utan styrs direkt, se DIRECT.
    level: volym i dB jämfört med SID:en.
    lead: (från, till, kontrollregister, pulsbredd, ton) när en annan vågform hörs under de sekunderna av anslaget.
    hit: så många sekunder är gaten öppen när det är kortare än en rad i mönstret, så att notslutet kommer för sent.
    Då börjar tonen falla av sig själv, i SID:ens release-takt.
    release: syntens release i sekunder, se release_time. Utan den gäller SID:ens."""
    data = Path(template).read_bytes()
    at = data.find(b"<?xml")
    if at < 0:
        raise ValueError("unknown Surge XT patch format")
    xml = data[at:].decode("utf-8")
    ctrl, pw, cut, res, mode = still[:5]
    values = {"a_pitch": 0.0, "a_polymode": 0 if poly else 2,          # en ton i taget, bundna toner utan nytt anslag
              "a_env1_attack": _log2(_seconds(ad >> 4, clock)), "a_env1_decay": _log2(_seconds(ad & 15, clock, FALL)),
              "a_env1_sustain": (sr >> 4) / 15, "a_env1_release": _log2(_seconds(sr & 15, clock, FALL)),
              "a_env1_decay_shape": 2, "a_env1_release_shape": 2, "a_vca_level": float(level - LOUDER[bool(m8580)]),
              "a_vca_velsense": -12.0}
    if release is not None:
        values["a_env1_release"] = _log2(release)
    if hit is not None and (sr >> 4 or sr & 15 > ad & 15):       # annars dör tonen ut lika bra av sig själv
        peak = level_at(gate_on(ad, sr, clock), max(hit, _seconds(ad >> 4, clock)))
        values.update(a_env1_decay=_log2(_seconds(sr & 15, clock, FALL)), a_env1_sustain=0.0)
        hold = hit + late_release(ad, sr, clock, hit)
        drop = next(t for t, v in fall(255, 0, sr & 15, clock) if v <= 14)
        if hold > hit and hold > 0.3 * drop:            # ligger kvar först och faller sedan: närmast en rak linje
            values.update(a_env1_decay=_log2(hold + drop), a_env1_decay_shape=0)
        values["a_vca_level"] += float(20 * np.log10((255 + peak) / 510))       # fallet medan gaten är öppen
    routes, extra = defaultdict(str), {"a_pitch": 'extend_range="1"'}           # tolv gånger större område, se PITCH_REACH
    synced = any(s[0] == SYNC for s in sweeps)
    full = lambda c, sync=False: 1.0 if c & 0xE0 or not c & 0x10 or sync else TRIANGLE
    if ctrl & 0x80:
        values.update(a_mute_o1=1, a_mute_noise=0)
    else:
        for old, new in zip((values, extra), _tone(1, ctrl, pw, synced)):
            old.update(new)
    tone = "a_level_o1"
    ring = any(s[0] == RING for s in sweeps) and ctrl & 0xF0 == 0x10
    if ring:                                             # triangeln gånger en fyrkant med den styrande stämmans ton
        for old, new in zip((values, extra), _tone(2, 0x40, 2048)):
            old.update(new)
        values.update(a_mute_o1=1, a_mute_ring12=0)
        tone = "a_level_ring12"
    loud = 0.85 if ring else full(ctrl, synced)
    if not ctrl & 0x80:
        values[tone] = loud
    if lead and not (ring and not lead[2] & 0x80) and not ctrl & 0x80:                         # LFO 1 som envelope byter vågform under anslaget
        start, stop, other, width, midi = lead
        if other & 0x80:
            values.update(a_mute_noise=0, a_level_noise=0.0, a_noisecol=float(np.interp(midi, *NOISE)))
            routes["a_level_noise"] += _route(LFO1, 1)
        else:
            for old, new in zip((values, extra), _tone(2, other, width)):
                old.update(new)
            values.update(a_mute_o2=0, a_level_o2=0.0)
            routes["a_level_o2"] += _route(LFO1, full(other))
        routes[tone] += _route(LFO1, -loud)
        values.update(a_lfo0_shape=ENVELOPE, a_lfo0_unipolar=1, a_lfo0_delay=_log2(start) if start else -8.0, a_lfo0_attack=-8.0,
                      a_lfo0_hold=_log2(stop - start - 2 ** -7),     # upp och ner tar 4 ms var
                      a_lfo0_decay=-8.0, a_lfo0_sustain=0.0, a_lfo0_release=5.0)      # 5 = fortsätt även när tonen släpps
    kind = next((FILTERS[k] for k in FILTERS if mode & k), None)
    if res & 8 and kind:
        values.update(a_filter1_type=kind, a_filter1_cutoff=_semitones(cut, m8580),
                      a_filter1_resonance=float(np.interp(res >> 4, *RESONANCE)))
        if not m8580:
            values["a_vca_level"] += 4.0                  # filtret i 6581 släpper igenom mer
    labels = {}
    for i, (axis, lo, hi) in enumerate(sweeps):
        if axis == 0 and ctrl & 0x40 and not ctrl & 0x80:
            ends = [("a_osc1_param1", lo / 4096, hi / 4096)]
        elif axis == 1 and "a_filter1_type" in values:
            ends = [("a_filter1_cutoff", _semitones(lo, m8580), _semitones(hi, m8580))]
        elif axis == RING and ring:
            values["a_osc2_pitch"], extra["a_osc2_pitch"] = 0.0, 'extend_range="1"'
            continue
        elif axis == SIDE:
            values["a_osc2_pitch"], extra["a_osc2_pitch"] = 0.0, 'extend_range="1"'
            continue
        elif axis == SIDE_LEVEL:
            for old, new in zip((values, extra), _tone(2, 0x20, 0)):         # såg: sync gör skarpa hopp i triangeln
                old.update({k: v for k, v in new.items() if k != "a_osc2_pitch"})
            values["a_mute_o2"] = 0
            if lead:
                routes["a_level_o2"] += _route(LFO1, -1)      # tyst under anslagets brus
            ends = [("a_level_o2", 0.0, 1.0)]
        elif axis == LEAP and not ctrl & 0x80:
            values["a_osc1_pitch"], extra["a_osc1_pitch"] = 0.0, 'extend_range="1"'
            continue
        elif axis == SYNC and not ctrl & 0x80:           # tonen blir den styrande stämmans, klangen den egna
            ends = [("a_osc1_pitch", lo / 12, hi / 12), ("a_osc1_param4", -lo, -hi)]
            extra["a_osc1_pitch"] = 'extend_range="1"'
        elif axis == NOISY and not ctrl & 0x80:
            ends = [("a_level_noise", 0.0, 1.0), (tone, loud, 0.0)]
            values["a_mute_noise"] = 0
            values.setdefault("a_noisecol", float(np.interp(lo, *NOISE)))
        else:
            continue
        for key, a, b in ends:
            values[key] = float(max(a, 0) if key == "a_osc1_param4" else a)
            routes[key] += _route(MACRO + i, b - a)
        labels[i] = LABELS[axis]
    for key, v in values.items():
        kind, text = ("0", str(v)) if isinstance(v, int) else ("2", f"{v:.14f}")
        found = re.search(rf"<{key} [^>]*?/>", xml)
        if not found:
            raise ValueError(f"the Surge XT template has no {key}")
        attrs = re.sub(r'type="\d"', f'type="{kind}"', found.group(0)[:-2].rstrip())
        attrs = re.sub(r'value="[^"]*"', f'value="{text}"', attrs)
        if key in extra:
            attrs = re.sub(rf' {extra[key].split("=")[0]}="\d+"', "", attrs) + " " + extra[key]
        new = attrs + (f">{routes[key]}</{key}>" if key in routes else " />")
        xml = xml[:found.start()] + new + xml[found.end():]
    for i, label in labels.items():
        xml = re.sub(rf'(<entry i="{i}"[^>]*?label=")[^"]*"', rf'\g<1>{label}"', xml)
    safe = re.sub(r"[^A-Za-z0-9 +._-]", "_", name)
    xml = re.sub(r'<meta name="[^"]*" category="[^"]*" comment="[^"]*" author="[^"]*"',
                 f'<meta name="{safe}" category="SID" comment="" author="sidconvert"', xml, count=1)
    body = xml.encode("utf-8")
    head = bytearray(data[:at])
    # fxp: CcnK, storlek, ..., namn (28 tecken från 28), chunkens storlek på 56, och sedan sub3 med xml-längden
    head[28:56] = safe.encode()[:27].ljust(28, b"\0")
    head[56:60] = struct.pack(">I", len(head) - 60 + len(body))
    head[64:68] = struct.pack("<I", len(body))
    return bytes(head) + body


IDENTIFIER = "ABCDEF019182FAEB566D624153675854"
PITCH, PITCH_REACH = 229, 84   # scenens tonhöjdsratt som pluginparameter, och dess område i halvtoner


def plugin(fxp):
    """Surge XT med ljudet laddat, som Renoise sparar det: VST3:s förinställningsformat med syntens tillstånd.
    Renoise skickar C-4 som MIDI-ton 48, men för Surge är den tonen 60. Därav Transpose."""
    state = fxp[60:] + bytes(16) + b"JUCEPrivateData"
    end = 48 + len(state)
    data = (b"VST3" + struct.pack("<i", 1) + IDENTIFIER.encode() + struct.pack("<q", end) + state
            + b"List" + struct.pack("<i", 2) + struct.pack("<4sqq", b"Comp", 48, len(state)) + struct.pack("<4sqq", b"Cont", end, 0))
    return ('<PluginGenerator><Transpose>12</Transpose><AutoSuspend>false</AutoSuspend><PluginDevice type="AudioPluginDevice"><ActiveProgram>-1</ActiveProgram>'
            f"<PluginType>VST3</PluginType><PluginIdentifier>{IDENTIFIER}</PluginIdentifier>"
            "<PluginDisplayName>VST3: Surge Synth Team: Surge XT</PluginDisplayName><PluginShortDisplayName>Surge XT</PluginShortDisplayName>"
            f"<ParameterChunkType>Chunk</ParameterChunkType><ParameterChunk>{base64.b64encode(data).decode()}</ParameterChunk>"
            "</PluginDevice></PluginGenerator><ActiveGeneratorTab>Plugin</ActiveGeneratorTab>")
