"""Bygger en liten SID-låt från grunden och kontrollerar att noterna kommer rätt ut i modulen."""
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TUNE = [48, 52, 55, 60, 57, 53, 50, 47]          # MIDI-toner
STEP, GATE = 12, 8                               # bildrutor


def make_sid():
    freq = [round(440 * 2 ** ((n - 69) / 12) * 2 ** 24 / 985248) for n in TUNE]
    init = bytes([0xA9, 0, 0x85, 0xFB, 0x85, 0xFC,                       # räknare = 0
                  0xA9, 0x0F, 0x8D, 0x18, 0xD4,                          # volym
                  0xA9, 0x09, 0x8D, 0x05, 0xD4, 0xA9, 0xA4, 0x8D, 0x06, 0xD4, 0x60])
    play = 0x1000 + len(init)
    table = play + 53
    code = bytes([0xA5, 0xFB, 0xD0, 25,                                  # ny ton när räknaren är 0
                  0xA6, 0xFC, 0xBD, table & 255, table >> 8, 0x8D, 0x00, 0xD4,
                  0xBD, (table + 8) & 255, (table + 8) >> 8, 0x8D, 0x01, 0xD4,
                  0xA9, 0x21, 0x8D, 0x04, 0xD4, 0xE8, 0x8A, 0x29, 7, 0x85, 0xFC,
                  0xE6, 0xFB, 0xA5, 0xFB, 0xC9, GATE, 0xD0, 5, 0xA0, 0x20, 0x8C, 0x04, 0xD4,
                  0xC9, STEP, 0xD0, 4, 0xA9, 0, 0x85, 0xFB, 0x60, 0xEA, 0xEA])
    assert len(code) == 53
    data = init + code + bytes(f & 255 for f in freq) + bytes(f >> 8 for f in freq)
    head = struct.pack(">4sHHHHHHHI", b"PSID", 2, 124, 0x1000, 0x1000, play, 1, 1, 0)
    head += b"Test".ljust(32, b"\0") + b"sidconvert".ljust(32, b"\0") + b"2026".ljust(32, b"\0")
    return head + struct.pack(">HHH", 0x14, 0, 0) + data


def read_notes(xm):
    """[(rad, not)] för första kanalen, notslut borträknade."""
    order, _, channels, patterns = struct.unpack("<HHHH", xm[64:72])
    pos, pats = 60 + struct.unpack("<I", xm[60:64])[0], []
    for _ in range(patterns):
        rows, size = struct.unpack("<HH", xm[pos + 5:pos + 9])
        p, notes = pos + 9, []
        for r in range(rows):
            for c in range(channels):
                mask, cell = xm[p], [0] * 5
                p += 1
                if not mask & 0x80:
                    mask, p = 0x9F, p - 1
                for k in range(5):
                    if mask >> k & 1:
                        cell[k] = xm[p]
                        p += 1
                if c == 0 and 0 < cell[0] < 97:
                    notes.append((r, cell[0]))
        pats.append((rows, notes))
        pos += 9 + size
    out, start = [], 0
    for i in xm[80:80 + order]:
        out += [(start + r, n) for r, n in pats[i][1]]
        start += pats[i][0]
    return out


def run(*args):
    return subprocess.run([sys.executable, "-m", "sidconvert", *map(str, args)],
                          capture_output=True, text=True, encoding="utf-8")


class Convert(unittest.TestCase):
    def test_notes_and_timing(self):
        with tempfile.TemporaryDirectory() as tmp:
            sid = Path(tmp) / "tune.sid"
            sid.write_bytes(make_sid())
            res = run(sid, "-o", tmp, "--seconds", 20, "--no-wav")
            self.assertEqual(res.returncode, 0, res.stderr)
            xm = (Path(tmp) / "tune.xm").read_bytes()
        self.assertTrue(xm.startswith(b"Extended Module: Test"))
        notes = read_notes(xm)
        self.assertEqual([n for _, n in notes[:8]], [m - 11 for m in TUNE])
        gaps = {b[0] - a[0] for a, b in zip(notes, notes[1:])}
        self.assertEqual(len(gaps), 1, "alla toner ska ligga lika tätt")

    def test_not_a_sid(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.sid"
            bad.write_bytes(b"hello")
            res = run(bad, "-o", tmp)
        self.assertEqual(res.returncode, 1)
        self.assertIn("not a SID file", res.stderr)


if __name__ == "__main__":
    unittest.main()
