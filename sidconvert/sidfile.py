"""Läser PSID-filer och loggar alla skrivningar till SID-chippet, bildruta för bildruta."""
import struct
from dataclasses import dataclass, field

import numpy as np

from .c64 import C64
from .cpu6502 import CPU

PAL_CLOCK, NTSC_CLOCK = 985248, 1022727
PAL_FRAME, NTSC_FRAME = 312 * 63, 263 * 65


@dataclass
class SidFile:
    title: str
    author: str
    released: str
    load: int
    init: int
    play: int
    songs: int
    start: int
    speed: int
    ntsc: bool
    model8580: bool
    data: bytes

    @classmethod
    def read(cls, path):
        raw = open(path, "rb").read()
        if len(raw) < 124:
            raise ValueError("not a SID file")
        magic, ver, off, load, init, play, songs, start, speed = struct.unpack(">4sHHHHHHHI", raw[:22])
        if magic not in (b"PSID", b"RSID"):
            raise ValueError("not a SID file")
        txt = [raw[p:p + 32].split(b"\0")[0].decode("latin-1") for p in (22, 54, 86)]
        flags = struct.unpack(">H", raw[118:120])[0] if ver >= 2 else 0
        if magic == b"RSID" and flags & 2:
            raise ValueError("BASIC tunes are not supported")
        if ver >= 3 and raw[122]:
            raise ValueError("tunes for more than one SID chip are not supported yet")
        data = raw[off:]
        if load == 0:
            load, data = data[0] | data[1] << 8, data[2:]
        return cls(*txt, load, init or load, play, songs, start, speed,
                   (flags >> 2 & 3) == 2, (flags >> 4 & 3) == 2, data)


@dataclass
class RegLog:
    """regs[f] = de 25 registren efter bildruta f; writes[f] = [(cykel, reg, värde), ...]"""
    clock: int
    frame_cycles: int
    regs: np.ndarray
    writes: list = field(repr=False)
    digi: int = 0          # antal skrivningar till volymregistret som är digi-ljud
    stream: int = 0        # stämma (1-3) som används som ljudutgång för en mjukvarusynt eller samplingar

    @property
    def fps(self):
        return self.clock / self.frame_cycles


def capture(sid: SidFile, song=None, seconds=300):
    song = (song or sid.start) - 1
    if sid.play == 0:
        return capture_irq(sid, song, seconds)
    clock = NTSC_CLOCK if sid.ntsc else PAL_CLOCK
    frame = NTSC_FRAME if sid.ntsc else PAL_FRAME
    out, base = [], 0
    regs = bytearray(25)

    def wh(a, v):
        if 0xD400 <= a < 0xD800 and (a & 31) < 25:
            regs[a & 31] = v
            out.append((cpu.cycles - base, a & 31, v))

    def rh(a):
        if a == 0xD012 or a == 0xD41B:
            return cpu.cycles // 63 & 255
        return cpu.mem[a]

    cpu = CPU(rh, wh)
    cpu.mem[1] = 0x37
    cpu.mem[sid.load:sid.load + len(sid.data)] = sid.data
    cpu.mem[0xDC04], cpu.mem[0xDC05] = 0x25, 0x40
    cpu.call(sid.init, song)
    if sid.speed >> min(song, 31) & 1:                  # CIA-timern styr hastigheten
        frame = (cpu.mem[0xDC04] | cpu.mem[0xDC05] << 8) + 1
    n = int(seconds * clock / frame)
    snap, writes = np.zeros((n, 25), np.uint8), []
    pending = [(0, r, v) for _, r, v in out]
    for f in range(n):
        out.clear()
        base = cpu.cycles
        cpu.call(sid.play)
        writes.append(pending + list(out))
        pending = []
        snap[f] = np.frombuffer(bytes(regs), np.uint8)
    return RegLog(clock, frame, snap, writes)


def capture_irq(sid, song, seconds):
    """Låtar som sköter sina egna avbrott: kör en hel C64 och dela upp skrivningarna i rutor efteråt."""
    clock = NTSC_CLOCK if sid.ntsc else PAL_CLOCK
    log = []
    c = C64(lambda t, r, v: log.append((t, r, v)), 263 if sid.ntsc else 312)
    c.mem[sid.load:sid.load + len(sid.data)] = sid.data
    c.start(sid.init, song)
    c.run(int(seconds * clock))
    if not log:
        raise ValueError("the tune never writes to the SID chip")
    frame = c.frame
    t0 = c.cia1.t[0]
    if not c.vic_mask & 1 and c.cia1.mask & 1 and t0.running and t0.latch > 4000:
        frame = t0.latch + 1                                # CIA-timern styr hastigheten
    # dela rutorna där det är tystast, så att varje ruta rymmer en hel omgång av spelrutinen
    at = np.array([t for t, r, _ in log if r != 24] or [0])
    phase = np.unique(at[at > clock // 2] % frame // 63) if (at > clock // 2).any() else np.array([0])
    gaps = np.diff(np.append(phase, phase[0] + -(-frame // 63)))
    cut = int(phase[(gaps.argmax() + 1) % len(phase)]) * 63 - 63
    n = int((seconds * clock - cut) / frame)
    snap, writes = np.zeros((n, 25), np.uint8), [[] for _ in range(n)]
    for t, r, v in log:
        f = max(0, (t - cut) // frame)
        if f < n:
            writes[f].append((max(0, t - cut - f * frame), r, v))
    # en stämma vars frekvens skrivs om tusentals gånger i sekunden spelar ett färdigmixat ljud, inga toner
    stream = next((v + 1 for v in range(3) if sum(r == 7 * v + 1 for _, r, _ in log) > 1000 * seconds), 0)
    if stream:
        writes = [[x for x in w if x[1] // 7 != stream - 1] for w in writes]
    regs = np.zeros(25, np.uint8)
    # digi-ljud: volymregistret skrivs många gånger per ruta. Räkna det inte som musikens volym.
    digi, volume = 0, 15
    for f, w in enumerate(writes):
        vols = [v for _, r, v in w if r == 24]
        for _, r, v in w:
            regs[r] = v
        if len(vols) > 6:
            digi += len(vols)
            regs[24] = regs[24] & 0xF0 | volume
        elif vols:
            volume = vols[-1] & 15
        snap[f] = regs
    return RegLog(clock, frame, snap, writes, digi, stream)
