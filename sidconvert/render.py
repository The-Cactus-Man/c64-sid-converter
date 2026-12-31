"""Ljud från reSIDfp: referensinspelning och instrumentsamplingar."""
from dataclasses import dataclass

import numpy as np
from pyresidfp import SoundInterfaceDevice, WritableRegister
from pyresidfp._pyresidfp import ChipModel

REG = list(WritableRegister)[:25]
assert [int(x.value) for x in REG] == list(range(25))
TOP = 106           # högsta hela ton som ryms i SID:ens frekvensregister


# pyresidfp 0.17 kraschar ibland (access violation) när emulatorn skapas sent i en process som redan
# använt mycket minne. Därför skapas den en gång vid import och återanvänds; setters nollställer den.
_CHIP = SoundInterfaceDevice()


def new_sid(clock, rate, m8580=False):
    _CHIP.chip_model = ChipModel.MOS8580 if m8580 else ChipModel.MOS6581
    _CHIP.clock_frequency = clock
    _CHIP.sampling_frequency = rate
    sid = _CHIP._sid
    for v in range(3):
        sid.mute(v, False)
    for r in REG:
        sid.write(r, 0)
    # Omsamplarens buffert innehåller skräp ur minnet från början (bugg i biblioteket): spola ur den.
    sid.clock(int(clock * 0.06))
    return sid


def settle(sid, clock, first):
    """Ställ in filter och volym och vänta in likspänningen, med oscillatorn hållen i noll."""
    _, _, cut, res, mode, *_ = first
    for reg, val in ((21, cut & 7), (22, cut >> 3), (23, res & 0xF0 | (1 if res & 8 else 0)), (24, mode & 0x7F), (4, 8)):
        sid.write(REG[reg], val)
    sid.clock(int(clock * 0.3))


def render_log(log, frames, rate=44100, m8580=False, only=None):
    """Spela upp registerloggen cykelexakt. only = 0..2 ger bara den stämman."""
    sid = new_sid(log.clock, rate, m8580)
    if only is not None:
        for v in range(3):
            if v != only:
                sid.mute(v, True)
    out = []
    for w in log.writes[:frames]:
        t = 0
        for cyc, reg, val in w:
            cyc = min(max(cyc, t), log.frame_cycles)
            if cyc > t:
                out.append(np.array(sid.clock(cyc - t), np.int16))
                t = cyc
            sid.write(REG[reg], val)
        out.append(np.array(sid.clock(log.frame_cycles - t), np.int16))
    return np.concatenate(out)


@dataclass
class Sample:
    data: np.ndarray       # float, gemensam skala för alla instrument
    rate: float            # uppspelningshastighet vid tonen root
    root: int              # MIDI-ton
    lo: int                # tangentområde
    hi: int
    loop: tuple | None     # (start, längd) i samplingar


def _find_loop(prog, frames):
    """Två rutor med så lika klang som möjligt, sent i förloppet."""
    def st(i):
        c, pw, cut, res, mode, _ = prog[i]
        return c & 0xF6, pw, cut if res & 8 else 0
    last = frames - 2
    tail = last
    while tail > 0 and st(tail - 1) == st(last):
        tail -= 1
    if last - tail >= 4 or last < 6:
        return tail + 1, None                     # klangen är stilla: kort slinga
    best = None
    for a in range(min(8, last // 3), last - 4):
        if st(a)[0] != st(last)[0]:
            continue
        for b in range(max(a + 5, last - 12), last + 1):
            A, B = st(a), st(b)
            slope = abs((prog[a + 1][1] - prog[a][1]) - (prog[b][1] - prog[b - 1][1])) / 64
            cost = abs(A[1] - B[1]) / 32 + abs(A[2] - B[2]) / 16 + slope - (b - a) / 40
            if best is None or cost < best[0]:
                best = cost, a, b
    return (best[1], best[2]) if best else (last - 2, None)


def fade_in(x, rate):
    """En millisekund, så att samplingen börjar i noll utan knäpp."""
    k = min(int(rate * 0.001), len(x))
    x[:k] *= np.linspace(0, 1, k)
    return x


def usual(ins, log, wave):
    """(pulsbredd, cutoff) i det vanligaste läget medan instrumentets alla toner ljuder. Svepen löper ofta fritt
    från ton till ton, så en enskild ton kan ligga i ett ovanligt läge. None om vågformen aldrig ljuder."""
    pw, cut = [], []
    for n in (ins.source or ins).notes:
        x = log.regs[n.start:max(n.gate_off, n.start + 1)].astype(int)
        o = 7 * n.voice
        x = x[x[:, o + 4] & 0xF6 == wave]
        pw.append(x[:, o + 2] | (x[:, o + 3] & 15) << 8)
        cut.append(x[:, 21] & 7 | x[:, 22] << 3)
    pw, cut = np.concatenate(pw), np.concatenate(cut)
    if not len(pw):
        return None
    if wave & 0xF0 == 0x40:
        pw = np.minimum(pw, 4096 - pw)                # 30 och 70 procent är samma klang
    return int(np.median(pw)), int(np.median(cut))


def plain(prog, attack, ins, log, at=None):
    """Kort och enkel klang: anslagets rutor, sedan en stillastående vågform. Svep i pulsbredd och filter
    tas inte med, för de skulle ligga fastlåsta i samplingen."""
    waves = [c & 0xF6 for c, *_ in prog]
    lead = attack
    for i in range(1, min(8, len(prog))):
        if waves[i] != waves[i - 1] and waves[i] & 0xF0:
            lead = max(lead, i)
    rest = [x for x in prog[lead:] if x[0] & 0x70 and not x[0] & 0x80] or \
           [x for x in prog if x[0] & 0x70 and not x[0] & 0x80] or prog[-1:]
    wave = max({x[0] & 0xF6 for x in rest}, key=[x[0] & 0xF6 for x in rest].count)
    rest = [x for x in rest if x[0] & 0xF6 == wave]
    pw, cut = at or usual(ins, log, wave) or (int(np.median([x[k] for x in rest])) for k in (1, 2))
    if wave & 0x40:
        pw = min(3840, max(256, pw))
    still = (wave | 1, pw, cut, *rest[0][3:])
    return prog[:lead] + [still] * 8


def tone_sample(ins, midi, log, m8580, at=None):
    """at: (pulsbredd, cutoff) för den stillastående klangen, annars det vanligaste läget."""
    attack = ins.attack
    prog = plain(ins.program, attack, ins, log, at)
    freq = int(round(440 * 2 ** ((midi - 69) / 12) * 2 ** 24 / log.clock))
    hz = freq * log.clock / 2 ** 24
    n = 64
    while n * hz < 26000 and n < 1024:
        n *= 2                                    # n samplingar per period, exakt
    while n * hz > 120000:
        n //= 2                                   # pyresidfp kraschar över ca 200 kHz
    rate = n * hz
    sid = new_sid(log.clock, rate, m8580)
    ref = max(1, prog[-1][5])
    pitch = [min(65535, round(freq * x[5] / ref)) if attack and (i < attack or x[0] & 0x80) else freq
             for i, x in enumerate(prog)]
    f = max(len(prog), int(np.ceil(8 * log.fps / hz)))       # riktigt låga toner behöver fler rutor
    prog = prog + [prog[-1]] * (f - len(prog))
    pitch += [freq] * (f - len(pitch))
    ctrl_on = [i for i, p in enumerate(prog) if p[0] & 0xF0] or [0]
    for v in range(3):
        sid.mute(v, v != 0)
    settle(sid, log.clock, prog[0])
    sid.write(REG[5], 0x00)
    sid.write(REG[6], 0xF0)
    chunks = []
    last_wave = prog[ctrl_on[0]][0]
    for (c, pw, cut, res, mode, _), hz_reg in zip(prog, pitch):
        wave = c & 0xF6
        if not wave & 0xF0 or c & 8:
            wave = last_wave & 0xF6
        last_wave = wave
        for reg, val in ((0, hz_reg & 255), (1, hz_reg >> 8), (2, pw & 255), (3, pw >> 8), (21, cut & 7),
                         (22, cut >> 3), (23, res & 0xF0 | (1 if res & 8 else 0)),
                         (24, mode & 0x7F), (4, wave & 0xF0 | 1)):
            sid.write(REG[reg], val)
        chunks.append(np.array(sid.clock(log.frame_cycles), np.int16))
    x = np.concatenate(chunks).astype(float)
    # ta bort likspänningen: glidande medelvärde över exakt en period
    pad = np.concatenate([np.full(n // 2, x[:n].mean()), x, np.full(n - n // 2, x[-n:].mean())])
    x = x - np.convolve(pad, np.ones(n) / n, "valid")[:len(x)]
    spf = len(x) / f
    a, b = _find_loop(prog, f)
    if b is None:
        s = int(np.ceil(a * spf / n)) * n
        per = 4 * n
        s = max(0, min(s, len(x) - per - n))
    else:
        s = int(round(a * spf / n)) * n
        per = max(1, int(round((b - a) * spf / n))) * n
        per = min(per, (len(x) - s) // n * n)
    # övertoning så att skarven inte hörs
    fade = min(8 * n if b else n, s, per)
    if fade > 0:
        w = np.linspace(0, 1, fade)
        e = s + per
        x[e - fade:e] = x[e - fade:e] * (1 - w) + x[s - fade:s] * w
    if s > rate * 0.001:                          # rör inte slingan
        x = fade_in(x, rate)
    return x[:s + per], rate, (s, per)


def drum_sample(ins, program, log, m8580, rate=44100):
    sid = new_sid(log.clock, rate, m8580)
    for v in range(3):
        sid.mute(v, v != 0)
    settle(sid, log.clock, program[0])
    sid.write(REG[5], ins.ad)
    sid.write(REG[6], ins.sr)
    out = []
    for c, pw, cut, res, mode, fr, other in program:      # other: stämma 3 styr ringmodulering och sync i stämma 1
        for reg, val in ((14, other & 255), (15, other >> 8), (0, fr & 255), (1, fr >> 8), (2, pw & 255), (3, pw >> 8), (21, cut & 7),
                         (22, cut >> 3), (23, res & 0xF0 | (1 if res & 8 else 0)), (24, mode & 0x7F),
                         (4, c)):
            sid.write(REG[reg], val)
        out.append(np.array(sid.clock(log.frame_cycles), np.int16))
    x = np.concatenate(out).astype(float)
    x -= np.median(x[-500:])
    loud = np.flatnonzero(np.abs(x) > 0.01 * np.abs(x).max())
    x = x[:max(int(loud[-1]) + 441 if len(loud) else 0, 1000)]      # ingen tystnad på slutet
    k = min(400, len(x))
    x[-k:] *= np.linspace(1, 0, k)
    return fade_in(x, rate)


def digi_sample(w, a, b, log, m8580, rate=44100):
    """Spela skrivningarna w[(cykel, värde)] till volymregistret mellan cykel a och b med tysta stämmor."""
    sid = new_sid(log.clock, rate, m8580)
    f = a // log.frame_cycles
    for r in (21, 22, 23):
        sid.write(REG[r], int(log.regs[f, r]))
    i, e = np.searchsorted(w[:, 0], [a, b])
    sid.write(REG[24], int(w[max(i - 1, 0), 1]))
    sid.clock(int(log.clock * 0.3))
    out, t = [], a
    for c, v in w[i:e]:
        if c > t:
            out.append(np.array(sid.clock(int(c - t)), np.int16))
            t = c
        sid.write(REG[24], int(v))
    out.append(np.array(sid.clock(int(log.clock * 0.004)), np.int16))
    x = np.concatenate(out).astype(float)
    x -= x.mean()
    k = min(200, len(x))
    x[-k:] *= np.linspace(1, 0, k)
    return fade_in(x, rate)


def instrument_samples(ins, log, m8580, step=3, max_samples=16, at=None):
    if ins.digi:
        out = [Sample(x, 44100, key, key, key, None) for key, x in ins.kit]
        out[0].lo, out[-1].hi = 0, 127
        return out
    if ins.drum:
        out = [Sample(drum_sample(ins, prog, log, m8580), 44100, key, key, key, None) for key, prog in ins.kit]
        out[0].lo, out[-1].hi = 0, 127
        return out
    ps = [x for n in (ins.source or ins).notes for s in n.segments
          for x in ({c[0] for c in s.chords} if s.chords else (s.pitch,))]
    ps = [max(12, x) for x in ps]                 # under 16 Hz hörs ingen ton
    lo, hi = min(ps), max(ps)
    while (hi - lo) // step + 1 > max_samples:
        step += 1
    out = []
    for z in range(lo, hi + 1, step):
        root = min(z + step // 2, hi, TOP)
        x, rate, loop = tone_sample(ins, root, log, m8580, at)
        out.append(Sample(x, rate, root, z, z + step - 1, loop))
    out[0].lo, out[-1].hi = 0, 127
    return out
