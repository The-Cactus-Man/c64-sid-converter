"""En enkel C64 runt processorn, för låtar som styr sina egna avbrott (RSID).

Emuleras: rasteravbrott, CIA 1 och 2 med timer A och B (IRQ och NMI), minnesbanker i $01 och de delar av
KERNAL som avbrott passerar. Inte med: badlines, sprites, tangentbord, BASIC."""
from .cpu6502 import CPU, I, CPUError

LINE = 63
IDLE = 0xFFF0                     # hit återvänder init, sedan väntar vi bara på avbrott
NEVER = 1 << 62
LATE = 3                          # så långt före en instruktions slut måste avbrottet komma för att hinna med


class Timer:
    def __init__(self):
        self.latch, self.count, self.running, self.oneshot, self.zero = 0xFFFF, 0xFFFF, False, False, NEVER

    def value(self, now):
        return max(0, self.zero - now) & 0xFFFF if self.running else self.count

    def control(self, v, now):
        count = self.latch if v & 0x10 else self.value(now)
        self.oneshot = bool(v & 8)
        if v & 1:
            if not self.running or v & 0x10:
                self.zero = now + count + 1
            self.running = True
        else:
            self.running, self.count, self.zero = False, count, NEVER

    def underflow(self):
        if self.oneshot:
            self.running, self.count, self.zero = False, self.latch, NEVER
        else:
            self.zero += self.latch + 1


class Cia:
    def __init__(self):
        self.t = Timer(), Timer()
        self.flags = self.mask = 0

    def read(self, r, now):
        if 4 <= r <= 7:
            v = self.t[(r - 4) // 2].value(now)
            return v >> 8 if r & 1 else v & 255
        v = self.flags | (0x80 if self.flags & self.mask else 0)          # $0d
        self.flags = 0
        return v

    def write(self, r, v, now):
        if 4 <= r <= 7:
            t = self.t[(r - 4) // 2]
            t.latch = (t.latch & 0xFF) | v << 8 if r & 1 else (t.latch & 0xFF00) | v
            if r & 1 and not t.running:
                t.count = t.latch
        elif r == 13:
            self.mask = self.mask | v & 31 if v & 0x80 else self.mask & ~v
        elif r in (14, 15):
            self.t[r - 14].control(v, now)

    @property
    def line(self):
        return bool(self.flags & self.mask)


class C64(CPU):
    def __init__(self, on_sid, lines=312):
        super().__init__()
        self.on_sid = on_sid                       # f(cykel, register, värde)
        self.io = bytearray(4096)
        self.cia1, self.cia2 = Cia(), Cia()
        self.lines, self.frame = lines, lines * LINE
        self.vic_flags = self.vic_mask = 0
        self.compare, self.next_raster = 311, 311 * LINE
        self.nmi_seen = False
        self.next_event = 0
        self.noise = 0x7FFFF8
        self.touched = True                        # har något ändrats sedan förra varvet i en slinga?
        m = self.mem
        m[0], m[1] = 0x2F, 0x37
        m[0x0314:0x031A] = bytes((0x31, 0xEA, 0x66, 0xFE, 0x47, 0xFE))
        m[0x02A6] = 1
        self.io[0x11] = 0x1B
        t = self.cia1.t[0]                         # KERNAL:s vanliga 60 Hz-avbrott
        t.latch = 0x4025
        self.cia1.mask = 1
        t.control(0x11, 0)
        self.schedule()

    # --- minne -----------------------------------------------------------
    def io_visible(self):
        b = self.mem[1]
        return b & 4 and b & 3

    def rd(self, a):
        if not 0xD000 <= a < 0xE000 or not self.io_visible():
            return self.mem[a]
        if a in (0xDC00, 0xDC01):
            return 0xFF                            # ingen tangent nedtryckt
        self.touched = True
        now = self.cycles
        if a < 0xD400:
            r = a & 63
            line = now % self.frame // LINE
            if r == 0x12:
                return line & 255
            if r == 0x11:
                return self.io[0x11] & 0x7F | (line >> 1 & 0x80)
            if r == 0x19:
                return self.vic_flags | 0x70 | (0x80 if self.vic_flags & self.vic_mask else 0)
            return self.io[r]
        if a < 0xD800:
            if a & 31 in (0x1B, 0x1C):
                self.noise = (self.noise * 1103515245 + 12345 + now) & 0x7FFFFFFF
                return self.noise >> 16 & 255
            return 0
        if a >= 0xDC00 and a < 0xDE00:
            r = a & 15
            if 4 <= r <= 7 or r == 13:
                v = (self.cia1 if a < 0xDD00 else self.cia2).read(r, now)
                if r == 13 and a >= 0xDD00:
                    self.nmi_seen = False
                return v
        return self.io[a & 0xFFF]

    def wr(self, a, v):
        if not 0xD000 <= a < 0xE000 or not self.io_visible():
            if self.mem[a] != v:
                self.mem[a] = v
                self.touched = True
            return
        self.touched = True
        now = self.cycles
        if a < 0xD400:
            r = a & 63
            self.io[r] = v
            if r in (0x11, 0x12):
                self.compare = self.io[0x12] | (self.io[0x11] & 0x80) << 1
                base = now - now % self.frame + self.compare * LINE
                self.next_raster = (base if base > now else base + self.frame) if self.compare < self.lines else NEVER
            elif r == 0x19:
                self.vic_flags &= ~v
            elif r == 0x1A:
                self.vic_mask = v & 15
        elif a < 0xD800:
            if a & 31 < 25:
                self.on_sid(now, a & 31, v)
        else:
            self.io[a & 0xFFF] = v
            if 0xDC00 <= a < 0xDE00:
                (self.cia1 if a < 0xDD00 else self.cia2).write(a & 15, v, now)
        self.schedule()

    def _rmw(self, e, f):
        if e is not None and 0xD000 <= e < 0xD400 and self.io_visible():
            self.wr(e, self.rd(e))                 # 6510 skriver först tillbaka det gamla värdet
        return super()._rmw(e, f)

    # --- avbrott ---------------------------------------------------------
    def schedule(self):
        self.next_event = min(self.next_raster, *(t.zero for c in (self.cia1, self.cia2) for t in c.t))

    def events(self):
        now = self.cycles - LATE
        while self.next_event <= now:
            if self.next_raster <= now:
                self.vic_flags |= 1
                self.next_raster += self.frame
            for c in (self.cia1, self.cia2):
                for k, t in enumerate(c.t):
                    if t.zero <= now:
                        c.flags |= 1 << k
                        t.underflow()
            self.schedule()

    def interrupt(self, vector, soft, save):
        self.touched = True
        self.push(self.pc >> 8)
        self.push(self.pc & 255)
        self.push(self.p & ~0x10 | 0x20)
        self.p |= I
        self.cycles += 7
        if self.mem[1] & 2:                        # KERNAL inkopplat: via $0314/$0318
            if save:
                for r in (self.a, self.x, self.y):
                    self.push(r)
                self.cycles += 29
            vector = soft
        self.pc = self.mem[vector] | self.mem[vector + 1] << 8

    def kernal(self):
        """Hopp in i KERNAL. Avbrottsslut hanteras, övriga rutiner gör bara RTS."""
        pc = self.pc
        if pc in (0xEA31, 0xEA7B, 0xEA7E):
            self.cia1.read(13, self.cycles)
        if pc in (0xEA31, 0xEA7B, 0xEA7E, 0xEA81, 0xFEBC):
            self.y, self.x, self.a = self.pull(), self.pull(), self.pull()
            self.cycles += 22
            self.i_rti(None)
        elif pc in (0xFE47, 0xFE66, 0xFEC1):
            self.cia2.read(13, self.cycles)
            self.nmi_seen = False
            self.cycles += 12
            self.i_rti(None)
        else:
            self.cycles += 6
            self.i_rts(None)

    def fetch_io(self, pc):
        """Programkod som körs ur en timer: hoppadressen är då timerns värde, för att få exakt takt."""
        now = self.cycles
        code = []
        for k in range(3):
            self.cycles = now + k
            code.append(self.rd(pc + k))
        self.cycles = now
        self.mem[pc:pc + 3] = bytes(code)

    def run(self, until):
        mem, seen = self.mem, set()
        while self.cycles < until:
            if self.cycles - LATE >= self.next_event:
                self.events()
            if self.cia2.line:
                if not self.nmi_seen:
                    self.nmi_seen = True
                    self.interrupt(0xFFFA, 0x0318, False)
            if not self.p & I and (self.vic_flags & self.vic_mask or self.cia1.line):
                self.interrupt(0xFFFE, 0x0314, True)
            pc = self.pc
            if pc >= 0xE000 and mem[1] & 2 and pc != IDLE:
                self.kernal()
                continue
            if pc != IDLE:
                if 0xDC00 <= pc < 0xDE00 and self.io_visible():
                    self.fetch_io(pc)
                self.step()
                if self.pc > pc:
                    continue
                if self.pc != pc:
                    # samma läge som tidigare och inget ändrat sedan dess: slingan väntar på ett avbrott
                    state = self.pc, self.a, self.x, self.y, self.p, self.sp
                    if self.touched:
                        seen.clear()
                        self.touched = False
                    if state not in seen:
                        seen.add(state)
                        continue
            else:
                self.p &= ~I
                if self.vic_flags & self.vic_mask or self.cia1.line:
                    continue
            self.cycles = max(self.cycles, min(self.next_event + LATE, until))   # väntar: hoppa till nästa händelse

    def start(self, init, song):
        self.sp = 0xFF
        self.push(IDLE - 1 >> 8)
        self.push(IDLE - 1 & 255)
        self.a, self.pc = song, init
        self.p |= I
