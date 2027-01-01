"""Bygger en liten SID-låt från grunden och kontrollerar att noterna kommer rätt ut i modulen."""
import struct
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree

import numpy as np

from sidconvert import xm, xrns
from sidconvert.analyze import bound_run, join_rare, siren, split_segments, tuning, slow_or_short, unplayable, wide_arpeggio, wide_vibrato
from sidconvert.model import Instrument, Note, Segment, Song

TUNE = [48, 52, 55, 60, 57, 53, 50, 47]          # MIDI-toner
STEP, GATE = 12, 8                               # bildrutor


def make_sid(sweep=False):
    """sweep: pulsvåg där pulsbredden sveper fritt, i stället för sågtand."""
    lead = bytes([0xE6, 0xFD, 0xA5, 0xFD, 0x4A, 0x8D, 0x03, 0xD4]) if sweep else b""
    freq = [round(440 * 2 ** ((n - 69) / 12) * 2 ** 24 / 985248) for n in TUNE]
    init = bytes([0xA9, 0, 0x85, 0xFB, 0x85, 0xFC,                       # räknare = 0
                  0xA9, 0x0F, 0x8D, 0x18, 0xD4,                          # volym
                  0xA9, 0x09, 0x8D, 0x05, 0xD4, 0xA9, 0xA4, 0x8D, 0x06, 0xD4, 0x60])
    play = 0x1000 + len(init)
    table = play + len(lead) + 53
    code = bytes([0xA5, 0xFB, 0xD0, 25,                                  # ny ton när räknaren är 0
                  0xA6, 0xFC, 0xBD, table & 255, table >> 8, 0x8D, 0x00, 0xD4,
                  0xBD, (table + 8) & 255, (table + 8) >> 8, 0x8D, 0x01, 0xD4,
                  0xA9, 0x41 if sweep else 0x21, 0x8D, 0x04, 0xD4, 0xE8, 0x8A, 0x29, 7, 0x85, 0xFC,
                  0xE6, 0xFB, 0xA5, 0xFB, 0xC9, GATE, 0xD0, 5, 0xA0, 0x40 if sweep else 0x20, 0x8C, 0x04, 0xD4,
                  0xC9, STEP, 0xD0, 4, 0xA9, 0, 0x85, 0xFB, 0x60, 0xEA, 0xEA])
    assert len(code) == 53
    data = init + lead + code + bytes(f & 255 for f in freq) + bytes(f >> 8 for f in freq)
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

    def test_renoise(self):
        with tempfile.TemporaryDirectory() as tmp:
            sid = Path(tmp) / "tune.sid"
            sid.write_bytes(make_sid())
            res = run(sid, "-o", tmp, "--seconds", 20, "--no-wav", "-f", "xrns", "--layout", "instrument")
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertFalse((Path(tmp) / "tune.xm").exists())
            with zipfile.ZipFile(Path(tmp) / "tune.xrns") as z:
                root = ElementTree.fromstring(z.read("Song.xml"))
                files = [n for n in z.namelist() if n.startswith("SampleData/")]
                self.assertTrue(all(z.read(n).startswith(b"fLaC") for n in files))
        self.assertEqual(len(files), len(root.findall(".//Samples/Sample")))
        self.assertEqual(root.findtext("GlobalSongData/PitchEffectsCompatibilityMode"), "true")
        for track in root.find("Tracks"):                # Renoise crashes on a track without a mixer
            self.assertTrue(any(d.tag.endswith("MixerDevice") for d in track.find("FilterDevices/Devices")))
        self.assertTrue(root.findtext("Tracks/SequencerTrack/Name").startswith("00 "))
        names = [n.text for n in root.findall(".//PatternTrack/Lines//Note") if n.text != "OFF"]
        self.assertEqual(names[:8], ["C-3", "E-3", "G-3", "C-4", "A-3", "F-3", "D-3", "B-2"])

    def test_sweep(self):
        with tempfile.TemporaryDirectory() as tmp:
            sid = Path(tmp) / "tune.sid"
            sid.write_bytes(make_sid(sweep=True))
            roots = []
            for extra in ((), ("--no-sweeps",)):
                res = run(sid, "-o", tmp, "--seconds", 20, "--no-wav", "-f", "xrns", *extra)
                self.assertEqual(res.returncode, 0, res.stderr)
                with zipfile.ZipFile(Path(tmp) / "tune.xrns") as z:
                    roots.append(ElementTree.fromstring(z.read("Song.xml")))
        swept, plain = roots
        self.assertEqual(plain.findall(".//InstrumentMacroDevice") + plain.findall(".//Automations"), [])
        self.assertEqual(swept.findtext(".//GlobalProperties/Macro0/Name"), "Pulse width")
        self.assertGreaterEqual(len(swept.findall(".//Samples/Sample")), 2 * len(plain.findall(".//Samples/Sample")))
        # Renoise's operand goes from 0 to 2, so full volume is halfway
        self.assertEqual({float(m.text) for m in swept.findall(".//Macro0/Mappings/Mapping/*")
                          if m.tag in ("Min", "Max")}, {0, 0.5})
        devices = swept.find("Tracks/SequencerTrack/FilterDevices/Devices")
        for e in swept.findall(".//Automations/Envelopes/Envelope"):
            self.assertEqual(devices[int(e.findtext("DeviceIndex"))].tag, "InstrumentMacroDevice")
        values = [float(p.text.split(",")[1]) for p in swept.findall(".//Automations//Point")]
        self.assertLess(min(values), 0.1)
        self.assertGreater(max(values), 0.9)

    def test_slow_bend_and_short_vibrato(self):
        up = np.linspace(67, 68, 17)
        bend = np.concatenate([up, up[-2::-1], np.full(15, 67.0)])      # Monty on the Run, pattern 39
        self.assertEqual(slow_or_short(bend), "bend")
        self.assertIsNone(slow_or_short(np.full(40, 67.0)))
        depth, period = slow_or_short(60 + 0.5 * np.sin(np.arange(12) * 2 * np.pi / 8))
        self.assertAlmostEqual(depth, 0.5, delta=0.05)
        self.assertEqual(period, 8)

    def test_siren_beside_wide_vibrato(self):
        def pitch(f):
            return 69 + 12 * np.log2(np.array(f, float) * 985248 / 2 ** 24 / 440)
        wave = [16705, 18049, 19393, 20737, 20737, 19393, 18049, 16705]      # Monty on the Run, start
        both = [wave[i % 8] if i % 2 == 0 else 16769 - 128 * i for i in range(128)] + wave * 20
        p = pitch(both)
        calm, fall, end = siren(p, 0, len(p))
        self.assertAlmostEqual(end, 128, delta=1)
        self.assertGreater(fall[0] - fall[-1], 30)
        self.assertLess(np.ptp(calm), 4)
        self.assertTrue(wide_vibrato(p, end, len(p)))
        chord = [60, 64, 67, 64] * 30
        self.assertFalse(wide_vibrato(np.array(chord, float), 0, 120))
        self.assertIsNone(siren(np.array(chord, float), 0, 120))

    def test_pitch_automation_holds_every_frame(self):
        swing = np.where(np.arange(40) % 2, -np.arange(40), 3.0)
        for speed in (4, 6, 7):
            rows = np.arange(40) / speed
            xml = ElementTree.fromstring(xrns._pitch_automation(swing, rows, 1, 2, 10, 1 / speed))
            x, y = zip(*(tuple(map(float, p.text.split(",")[:2])) for p in xml.iter("Point")))
            for part in (0, 0.5):                        # redan när ticken börjar, och mitt i den
                heard = (np.interp((rows + part / speed) * 256, x, y) - 0.5) * 2 * xrns.PITCH_RANGE
                self.assertLess(np.abs(heard - swing).max(), 0.01)

    def test_cut_note_is_silent_in_renoise(self):
        cell = xm.Cell()
        cell.note, cell.vol = xm.KEYOFF, 0x10
        self.assertIn("<Volume>C0</Volume>", xrns._track([cell], 6, 1))

    def test_rare_sound_joins_the_usual_one(self):
        log = SimpleNamespace(regs=np.zeros((4000, 25), np.uint8), fps=50.0, clock=985248)
        log.regs[:, 3] = 8                               # pulsbredd 50 procent
        usual, rare = (("tone", 0x4A, 0x69, (0x40,) * 4, False, 0), ("tone", 0x40, 0x6F, (0x40,) * 4, False, 0))
        def tune(last):
            return [Note(0, 60 * i, 60 * i + 50, 60 * i + 60, [Segment(60 * i, 60 * i + 60, last if i == 40 else 60)])
                    for i in range(41)]
        notes, keys = tune(62), [usual] * 40 + [rare]
        join_rare(notes, keys, log)
        self.assertEqual(keys, [usual] * 41)
        self.assertEqual(notes[40].env, (0x40, 0x6F))
        self.assertEqual(notes[0].env, ())
        notes, keys = tune(90), [usual] * 40 + [rare]    # en annan stämma: ska inte slås ihop
        join_rare(notes, keys, log)
        self.assertEqual(keys[40], rare)

    def test_bound_notes_are_not_an_arpeggio(self):
        run_up = np.repeat([39.0, 41, 44, 46, 44, 41], 5)
        self.assertTrue(bound_run(run_up))
        self.assertEqual([s.pitch for s in split_segments(run_up, 0, 30)], [39, 41, 44, 46, 44, 41])
        chord = np.tile(np.repeat([68.0, 65, 62, 58], 2), 3)       # fyra toner, två rutor var
        self.assertFalse(bound_run(chord))
        self.assertEqual([(s.pitch, s.arp) for s in split_segments(chord, 0, 24)], [(58, (4, 7, 10))])

    def test_wide_arpeggio_is_notes(self):
        round_ = np.array([73.0, 92, 73, 78, 92, 80, 92, 85, 92])        # Armalyte: fem toner över 19 halvtoner
        q = np.tile(round_, 6)
        segs = split_segments(q, 0, len(q))
        self.assertEqual([(s.pitch, s.arp) for s in segs], [(73, (5, 7, 12))])
        self.assertFalse(unplayable(q, segs, 0, len(q)))
        self.assertIsNone(wide_arpeggio(np.repeat([66.0, 71, 69, 64, 66, 71, 69, 83], 6)))       # en melodi
        siren = np.tile([88.1, 96.6, 102.3, 102.3, 96.6, 88.1, 70.6, 70.6], 6)       # Crazy Comets: en ljudeffekt
        self.assertIsNone(wide_arpeggio(siren))

    def test_arpeggio_keeps_its_order(self):
        self.assertEqual(split_segments(np.tile([60.0, 64, 67], 6), 0, 18)[0].arp, (4, 7))
        self.assertEqual(split_segments(np.tile([67.0, 64, 60], 6), 0, 18)[0].arp, (7, 4))

    def test_tuning(self):
        found = [(0, 0, 12, 12)]
        self.assertAlmostEqual(tuning([np.repeat([60.35, 64.35, 67.35], 4)], found), 0.35)
        self.assertEqual(tuning([np.repeat([60.0, 64.3, 67.6], 4)], found), 0.0)

    def test_glide_to_a_new_level(self):
        wobble = np.array([0, 0.3, 0, -0.3] * 4)
        tone = np.r_[60 + wobble, 60.5, 61, 61.5, 62 + wobble]     # svajar, glider upp och svajar vidare
        segs = split_segments(tone, 0, len(tone))
        self.assertEqual([s.pitch for s in segs if not s.slide], [60, 62])
        quick = np.r_[76, 77.1, 78.2, 79.2, np.full(12, 80.0)]
        segs = split_segments(quick, 0, 16)
        self.assertEqual([(s.start, s.end, s.pitch, round(s.slide)) for s in segs], [(0, 4, 76, 4), (4, 16, 80, 0)])

    def rows_for(self, curve):
        """Mönsterrader för en ensam ton, sex rutor per rad och speed 6."""
        n = Note(0, 0, len(curve), len(curve), split_segments(curve, 0, len(curve)), curve=curve)
        ins = Instrument("pulse", 0x09, 0xF0, False, [], family=("tone",))
        ins.notes.append(n)
        steps = len(curve) // 6
        song = Song("", "", 50.12, 6.0, [6 * i for i in range(steps + 1)], list(range(steps + 1)))
        song.instruments, song.steps = [ins], steps
        return [r[0] for r in xm._build_rows(song, xm.allocate_channels(song), 985248, 6.0, 6, 125)[0]]

    def test_scoop_does_not_end_sharp(self):
        rows = self.rows_for(np.r_[55.0, 58.6, np.full(10, 59.0)])
        self.assertEqual(rows[0].note, xm.xm_note(59))
        self.assertFalse(any(c.fx in (1, 2) for c in rows))
        rows = self.rows_for(np.r_[57.0, 60.2, np.full(10, 61.0)])
        self.assertEqual((rows[0].note, rows[0].fx), (xm.xm_note(61), 0))

    def test_glide_into_vibrato_lands_on_its_middle(self):
        wobble = np.tile([76.3, 76.5, 76.5, 76.3, 75.8, 75.5, 75.5, 75.8], 4)
        rows = self.rows_for(np.r_[np.linspace(74, 75.8, 8), wobble, 76, 76])
        self.assertIn(xm.xm_note(76), [c.note for c in rows])
        self.assertNotIn(xm.xm_note(77), [c.note for c in rows])

    def test_longest_pitch_wins_on_the_first_row(self):
        rows = self.rows_for(np.r_[45.0, np.full(11, 55.0)])       # förra tonens höjd ligger kvar en ruta
        self.assertEqual(rows[0].note, xm.xm_note(55))

    def test_not_a_sid(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.sid"
            bad.write_bytes(b"hello")
            res = run(bad, "-o", tmp)
        self.assertEqual(res.returncode, 1)
        self.assertIn("not a SID file", res.stderr)


if __name__ == "__main__":
    unittest.main()
