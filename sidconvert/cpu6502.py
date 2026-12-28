"""Liten 6502/6510-emulator: officiella opkoder plus de vanligaste odokumenterade."""

N, V, B, D, I, Z, C = 0x80, 0x40, 0x10, 0x08, 0x04, 0x02, 0x01

# opkod: (instruktion, adressläge, cykler)
_T = """
00 brk imp 7|01 ora izx 6|03 slo izx 8|04 nop zp 3|05 ora zp 3|06 asl zp 5|07 slo zp 5|08 php imp 3|09 ora imm 2|0a asl acc 2|0b anc imm 2|0c nop abs 4|0d ora abs 4|0e asl abs 6|0f slo abs 6
10 bpl rel 2|11 ora izy 5|13 slo izy 8|14 nop zpx 4|15 ora zpx 4|16 asl zpx 6|17 slo zpx 6|18 clc imp 2|19 ora aby 4|1a nop imp 2|1b slo aby 7|1c nop abx 4|1d ora abx 4|1e asl abx 7|1f slo abx 7
20 jsr abs 6|21 and izx 6|23 rla izx 8|24 bit zp 3|25 and zp 3|26 rol zp 5|27 rla zp 5|28 plp imp 4|29 and imm 2|2a rol acc 2|2b anc imm 2|2c bit abs 4|2d and abs 4|2e rol abs 6|2f rla abs 6
30 bmi rel 2|31 and izy 5|33 rla izy 8|34 nop zpx 4|35 and zpx 4|36 rol zpx 6|37 rla zpx 6|38 sec imp 2|39 and aby 4|3a nop imp 2|3b rla aby 7|3c nop abx 4|3d and abx 4|3e rol abx 7|3f rla abx 7
40 rti imp 6|41 eor izx 6|43 sre izx 8|44 nop zp 3|45 eor zp 3|46 lsr zp 5|47 sre zp 5|48 pha imp 3|49 eor imm 2|4a lsr acc 2|4b alr imm 2|4c jmp abs 3|4d eor abs 4|4e lsr abs 6|4f sre abs 6
50 bvc rel 2|51 eor izy 5|53 sre izy 8|54 nop zpx 4|55 eor zpx 4|56 lsr zpx 6|57 sre zpx 6|58 cli imp 2|59 eor aby 4|5a nop imp 2|5b sre aby 7|5c nop abx 4|5d eor abx 4|5e lsr abx 7|5f sre abx 7
60 rts imp 6|61 adc izx 6|63 rra izx 8|64 nop zp 3|65 adc zp 3|66 ror zp 5|67 rra zp 5|68 pla imp 4|69 adc imm 2|6a ror acc 2|6b arr imm 2|6c jmp ind 5|6d adc abs 4|6e ror abs 6|6f rra abs 6
70 bvs rel 2|71 adc izy 5|73 rra izy 8|74 nop zpx 4|75 adc zpx 4|76 ror zpx 6|77 rra zpx 6|78 sei imp 2|79 adc aby 4|7a nop imp 2|7b rra aby 7|7c nop abx 4|7d adc abx 4|7e ror abx 7|7f rra abx 7
80 nop imm 2|81 sta izx 6|82 nop imm 2|83 sax izx 6|84 sty zp 3|85 sta zp 3|86 stx zp 3|87 sax zp 3|88 dey imp 2|89 nop imm 2|8a txa imp 2|8c sty abs 4|8d sta abs 4|8e stx abs 4|8f sax abs 4
90 bcc rel 2|91 sta izy 6|94 sty zpx 4|95 sta zpx 4|96 stx zpy 4|97 sax zpy 4|98 tya imp 2|99 sta aby 5|9a txs imp 2|9d sta abx 5
a0 ldy imm 2|a1 lda izx 6|a2 ldx imm 2|a3 lax izx 6|a4 ldy zp 3|a5 lda zp 3|a6 ldx zp 3|a7 lax zp 3|a8 tay imp 2|a9 lda imm 2|aa tax imp 2|ab lax imm 2|ac ldy abs 4|ad lda abs 4|ae ldx abs 4|af lax abs 4
b0 bcs rel 2|b1 lda izy 5|b3 lax izy 5|b4 ldy zpx 4|b5 lda zpx 4|b6 ldx zpy 4|b7 lax zpy 4|b8 clv imp 2|b9 lda aby 4|ba tsx imp 2|bc ldy abx 4|bd lda abx 4|be ldx aby 4|bf lax aby 4
c0 cpy imm 2|c1 cmp izx 6|c2 nop imm 2|c3 dcp izx 8|c4 cpy zp 3|c5 cmp zp 3|c6 dec zp 5|c7 dcp zp 5|c8 iny imp 2|c9 cmp imm 2|ca dex imp 2|cb axs imm 2|cc cpy abs 4|cd cmp abs 4|ce dec abs 6|cf dcp abs 6
d0 bne rel 2|d1 cmp izy 5|d3 dcp izy 8|d4 nop zpx 4|d5 cmp zpx 4|d6 dec zpx 6|d7 dcp zpx 6|d8 cld imp 2|d9 cmp aby 4|da nop imp 2|db dcp aby 7|dc nop abx 4|dd cmp abx 4|de dec abx 7|df dcp abx 7
e0 cpx imm 2|e1 sbc izx 6|e2 nop imm 2|e3 isc izx 8|e4 cpx zp 3|e5 sbc zp 3|e6 inc zp 5|e7 isc zp 5|e8 inx imp 2|e9 sbc imm 2|ea nop imp 2|eb sbc imm 2|ec cpx abs 4|ed sbc abs 4|ee inc abs 6|ef isc abs 6
f0 beq rel 2|f1 sbc izy 5|f3 isc izy 8|f4 nop zpx 4|f5 sbc zpx 4|f6 inc zpx 6|f7 isc zpx 6|f8 sed imp 2|f9 sbc aby 4|fa nop imp 2|fb isc aby 7|fc nop abx 4|fd sbc abx 4|fe inc abx 7|ff isc abx 7
"""
_READS_PAGE = {"ora", "and", "eor", "adc", "sbc", "cmp", "lda", "ldx", "ldy", "lax", "nop"}


class CPUError(Exception):
    pass


class CPU:
    def __init__(self, read_hook=None, write_hook=None):
        self.mem = bytearray(65536)
        self.a = self.x = self.y = 0
        self.sp = 0xFF
        self.p = 0x24
        self.pc = 0
        self.cycles = 0
        self.rh = read_hook
        self.wh = write_hook
        self.ops = [None] * 256
        for item in _T.replace("\n", "|").split("|"):
            if item.strip():
                op, name, mode, cyc = item.split()
                self.ops[int(op, 16)] = (getattr(self, "i_" + name), mode, int(cyc),
                                         name in _READS_PAGE)

    # --- minne -----------------------------------------------------------
    def rd(self, a):
        if 0xD000 <= a < 0xE000 and self.rh:
            return self.rh(a)
        return self.mem[a]

    def wr(self, a, v):
        self.mem[a] = v
        if 0xD000 <= a < 0xE000 and self.wh:
            self.wh(a, v)

    def push(self, v):
        self.mem[0x100 + self.sp] = v
        self.sp = (self.sp - 1) & 255

    def pull(self):
        self.sp = (self.sp + 1) & 255
        return self.mem[0x100 + self.sp]

    def nz(self, v):
        self.p = (self.p & 0x7D) | (v & 0x80) | (0 if v else 2)

    # --- körning ---------------------------------------------------------
    def step(self):
        m, pc = self.mem, self.pc
        op = self.ops[m[pc]]
        if op is None:
            raise CPUError(f"unknown opcode ${m[pc]:02x} at ${pc:04x}")
        fn, mode, cyc, pg = op
        b1 = m[(pc + 1) & 0xFFFF]
        if mode == "imp" or mode == "acc":
            self.pc = pc + 1
            ea = None
        elif mode == "imm":
            ea = pc + 1
            self.pc = pc + 2
        elif mode == "zp":
            ea = b1
            self.pc = pc + 2
        elif mode == "zpx":
            ea = (b1 + self.x) & 255
            self.pc = pc + 2
        elif mode == "zpy":
            ea = (b1 + self.y) & 255
            self.pc = pc + 2
        elif mode == "rel":
            self.pc = pc + 2
            ea = (pc + 2 + (b1 - 256 if b1 > 127 else b1)) & 0xFFFF
        elif mode == "izx":
            z = (b1 + self.x) & 255
            ea = m[z] | m[(z + 1) & 255] << 8
            self.pc = pc + 2
        elif mode == "izy":
            base = m[b1] | m[(b1 + 1) & 255] << 8
            ea = (base + self.y) & 0xFFFF
            if pg and (base ^ ea) & 0xFF00:
                cyc += 1
            self.pc = pc + 2
        else:
            base = b1 | m[(pc + 2) & 0xFFFF] << 8
            self.pc = pc + 3
            if mode == "abs":
                ea = base
            elif mode == "ind":
                ea = m[base] | m[(base & 0xFF00) | ((base + 1) & 255)] << 8
            else:
                ea = (base + (self.x if mode == "abx" else self.y)) & 0xFFFF
                if pg and (base ^ ea) & 0xFF00:
                    cyc += 1
        self.cycles += cyc
        fn(ea)

    def call(self, addr, a=0, max_instr=2_000_000):
        """Kör en subrutin tills den gör RTS (eller RTI) tillbaka till oss."""
        self.sp = 0xFF
        self.push(0xFF)
        self.push(0xEF)          # RTS -> $fff0
        self.a, self.pc = a, addr
        for _ in range(max_instr):
            if self.pc == 0xFFF0:
                return
            self.step()
        raise CPUError(f"routine at ${addr:04x} never returns")

    # --- instruktioner ---------------------------------------------------
    def i_nop(self, e): pass
    def i_lda(self, e): self.a = self.rd(e); self.nz(self.a)
    def i_ldx(self, e): self.x = self.rd(e); self.nz(self.x)
    def i_ldy(self, e): self.y = self.rd(e); self.nz(self.y)
    def i_lax(self, e): self.a = self.x = self.rd(e); self.nz(self.a)
    def i_sta(self, e): self.wr(e, self.a)
    def i_stx(self, e): self.wr(e, self.x)
    def i_sty(self, e): self.wr(e, self.y)
    def i_sax(self, e): self.wr(e, self.a & self.x)
    def i_tax(self, e): self.x = self.a; self.nz(self.x)
    def i_tay(self, e): self.y = self.a; self.nz(self.y)
    def i_txa(self, e): self.a = self.x; self.nz(self.a)
    def i_tya(self, e): self.a = self.y; self.nz(self.a)
    def i_tsx(self, e): self.x = self.sp; self.nz(self.x)
    def i_txs(self, e): self.sp = self.x
    def i_pha(self, e): self.push(self.a)
    def i_pla(self, e): self.a = self.pull(); self.nz(self.a)
    def i_php(self, e): self.push(self.p | 0x30)
    def i_plp(self, e): self.p = self.pull() | 0x20
    def i_inx(self, e): self.x = (self.x + 1) & 255; self.nz(self.x)
    def i_iny(self, e): self.y = (self.y + 1) & 255; self.nz(self.y)
    def i_dex(self, e): self.x = (self.x - 1) & 255; self.nz(self.x)
    def i_dey(self, e): self.y = (self.y - 1) & 255; self.nz(self.y)
    def i_clc(self, e): self.p &= ~C
    def i_sec(self, e): self.p |= C
    def i_cli(self, e): self.p &= ~I
    def i_sei(self, e): self.p |= I
    def i_clv(self, e): self.p &= ~V
    def i_cld(self, e): self.p &= ~D
    def i_sed(self, e): self.p |= D
    def i_ora(self, e): self.a |= self.rd(e); self.nz(self.a)
    def i_and(self, e): self.a &= self.rd(e); self.nz(self.a)
    def i_eor(self, e): self.a ^= self.rd(e); self.nz(self.a)

    def i_bit(self, e):
        v = self.rd(e)
        self.p = (self.p & 0x3D) | (v & 0xC0) | (0 if v & self.a else 2)

    def _add(self, v):
        c = self.p & C
        if self.p & D:
            lo = (self.a & 15) + (v & 15) + c
            hi = (self.a >> 4) + (v >> 4)
            if lo > 9:
                lo += 6
                hi += 1
            z = (self.a + v + c) & 255
            self.p = (self.p & 0x3C) | (0 if z else 2) | ((hi << 4) & 0x80)
            if ~(self.a ^ v) & (self.a ^ (hi << 4)) & 0x80:
                self.p |= V
            if hi > 9:
                hi += 6
                self.p |= C
            self.a = ((hi << 4) | (lo & 15)) & 255
            return
        r = self.a + v + c
        self.p = (self.p & 0x3C) | (1 if r > 255 else 0)
        if ~(self.a ^ v) & (self.a ^ r) & 0x80:
            self.p |= V
        self.a = r & 255
        self.nz(self.a)

    def _sub(self, v):
        if not self.p & D:
            return self._add(v ^ 255)
        c = 1 - (self.p & C)
        r = self.a - v - c
        lo = (self.a & 15) - (v & 15) - c
        hi = (self.a >> 4) - (v >> 4)
        if lo < 0:
            lo -= 6
            hi -= 1
        if hi < 0:
            hi -= 6
        self.p = (self.p & 0x3C) | (1 if r >= 0 else 0)
        if (self.a ^ v) & (self.a ^ r) & 0x80:
            self.p |= V
        self.nz(r & 255)
        self.a = ((hi << 4) | (lo & 15)) & 255

    def i_adc(self, e): self._add(self.rd(e))
    def i_sbc(self, e): self._sub(self.rd(e))

    def _cmp(self, r, v):
        self.p = (self.p & ~C) | (1 if r >= v else 0)
        self.nz((r - v) & 255)

    def i_cmp(self, e): self._cmp(self.a, self.rd(e))
    def i_cpx(self, e): self._cmp(self.x, self.rd(e))
    def i_cpy(self, e): self._cmp(self.y, self.rd(e))

    def _rmw(self, e, f):
        if e is None:
            self.a = f(self.a)
            self.nz(self.a)
            return self.a
        v = f(self.rd(e))
        self.wr(e, v)
        self.nz(v)
        return v

    def _asl(self, v): self.p = (self.p & ~C) | v >> 7; return (v << 1) & 255
    def _lsr(self, v): self.p = (self.p & ~C) | v & 1; return v >> 1
    def _rol(self, v): c = self.p & C; self.p = (self.p & ~C) | v >> 7; return (v << 1) & 255 | c
    def _ror(self, v): c = self.p & C; self.p = (self.p & ~C) | v & 1; return v >> 1 | c << 7
    def i_asl(self, e): self._rmw(e, self._asl)
    def i_lsr(self, e): self._rmw(e, self._lsr)
    def i_rol(self, e): self._rmw(e, self._rol)
    def i_ror(self, e): self._rmw(e, self._ror)
    def i_inc(self, e): self._rmw(e, lambda v: (v + 1) & 255)
    def i_dec(self, e): self._rmw(e, lambda v: (v - 1) & 255)
    def i_slo(self, e): self.a |= self._rmw(e, self._asl); self.nz(self.a)
    def i_rla(self, e): self.a &= self._rmw(e, self._rol); self.nz(self.a)
    def i_sre(self, e): self.a ^= self._rmw(e, self._lsr); self.nz(self.a)
    def i_rra(self, e): self._add(self._rmw(e, self._ror))
    def i_dcp(self, e): self._cmp(self.a, self._rmw(e, lambda v: (v - 1) & 255))
    def i_isc(self, e): self._sub(self._rmw(e, lambda v: (v + 1) & 255))

    def i_anc(self, e):
        self.i_and(e)
        self.p = (self.p & ~C) | self.a >> 7

    def i_alr(self, e):
        self.a = self._lsr(self.a & self.rd(e))
        self.nz(self.a)

    def i_arr(self, e):
        self.a = (self.a & self.rd(e)) >> 1 | (self.p & C) << 7
        self.nz(self.a)
        b6, b5 = self.a >> 6 & 1, self.a >> 5 & 1
        self.p = (self.p & ~(C | V)) | b6 | (b6 ^ b5) << 6

    def i_axs(self, e):
        v, t = self.rd(e), self.a & self.x
        self.p = (self.p & ~C) | (1 if t >= v else 0)
        self.x = (t - v) & 255
        self.nz(self.x)

    def _br(self, cond, e):
        if cond:
            self.cycles += 2 if (self.pc ^ e) & 0xFF00 else 1
            self.pc = e

    def i_bpl(self, e): self._br(not self.p & N, e)
    def i_bmi(self, e): self._br(self.p & N, e)
    def i_bvc(self, e): self._br(not self.p & V, e)
    def i_bvs(self, e): self._br(self.p & V, e)
    def i_bcc(self, e): self._br(not self.p & C, e)
    def i_bcs(self, e): self._br(self.p & C, e)
    def i_bne(self, e): self._br(not self.p & Z, e)
    def i_beq(self, e): self._br(self.p & Z, e)
    def i_jmp(self, e): self.pc = e

    def i_jsr(self, e):
        r = self.pc - 1
        self.push(r >> 8 & 255)
        self.push(r & 255)
        self.pc = e

    def i_rts(self, e):
        lo = self.pull()
        self.pc = ((self.pull() << 8 | lo) + 1) & 0xFFFF

    def i_rti(self, e):
        self.p = self.pull() | 0x20
        lo = self.pull()
        self.pc = self.pull() << 8 | lo

    def i_brk(self, e):
        raise CPUError(f"BRK at ${self.pc - 1:04x}")
