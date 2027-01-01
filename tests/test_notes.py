import unittest

import numpy as np

from sidconvert import notes
from sidconvert.model import Instrument, Note, Segment


def tones(segments, curve, fast=False):
    n = Note(0, 100, 100 + len(curve), 100 + len(curve), segments, curve=np.array(curve, float))
    return notes.runs(*notes.tones_per_frame(n, fast), fast)


class NotesTest(unittest.TestCase):
    def test_arpeggio(self):
        seg, curve = [Segment(100, 112, 60, arp=(4, 7))], [60, 64, 67] * 4
        self.assertEqual(tones(seg, curve), [(0, 12, (60, 64, 67))])
        self.assertEqual(tones(seg, curve, True), [(f, f + 1, (curve[f],)) for f in range(12)])

    def test_semitone_trill_is_no_chord(self):
        self.assertEqual(tones([Segment(100, 112, 74, arp=(1,))], [74, 74.6] * 6), [(0, 12, (74,))])

    def test_wide_vibrato_is_no_chord(self):
        curve = 40 + 2.5 * np.sin(np.arange(60) * 0.5)
        for fast in (False, True):
            self.assertEqual(tones([Segment(100, 160, 40, arp=(1, 2))], curve, fast), [(0, 60, (40,))])

    def test_wide_arpeggio_keeps_every_note(self):
        curve = [73, 92, 73, 78, 92, 80, 92, 85, 92] * 8                            # Armalyte
        seg = [Segment(100, 172, 73, 0.0, (5, 7, 12))]
        self.assertEqual(tones(seg, curve)[0], (0, 72, (73, 78, 80, 85, 92)))
        self.assertEqual([x[2][0] for x in tones(seg, curve, True)][:5], [73, 92, 73, 78, 92])

    def test_quick_pairs_are_not_one_big_chord(self):
        curve = [81, 88, 81, 88, 88, 95, 88, 93, 100, 93, 100, 86, 93, 86] * 4      # Citadel
        found = tones([Segment(100, 156, 81, 0.0, (5, 7, 12))], curve)
        self.assertEqual(found[:5], [(0, 4, (81, 88)), (4, 7, (88, 95)), (7, 11, (93, 100)), (11, 14, (86, 93)), (14, 18, (81, 88))])
        self.assertIsNone(notes.pair_changes([65, 65, 69, 69, 74, 74, 77, 77, 74, 74, 69, 69] * 4))      # Dominion: vandrar

    def test_chord_change_in_a_long_arpeggio(self):
        seg = [Segment(100, 220, 60, arp=(4, 7))]
        self.assertEqual(tones(seg, [60, 64, 67] * 20 + [60, 65, 69] * 20), [(0, 60, (60, 64, 67)), (60, 120, (60, 65, 69))])

    def test_slides(self):
        slow = tones([Segment(100, 140, 60, slide=4)], np.linspace(60, 64, 40))
        self.assertEqual([x for _, _, x in slow], [(60,), (61,), (62,), (63,), (64,)])
        fast = tones([Segment(100, 106, 60, slide=12), Segment(106, 130, 72)], [*np.linspace(60, 72, 6), *[72] * 24])
        self.assertEqual(fast, [(0, 30, (72,))])
        self.assertEqual(tones([Segment(100, 110, 90, slide=-50)], np.linspace(90, 40, 10)), [(0, 10, (90,))])

    def test_ringing_tail_is_held(self):
        ins = Instrument("", 0x5A, 0xEF, False, [])
        held = lambda gate, end: notes.sounding(Note(0, 0, gate, end, [Segment(0, end, 60)]), ins, 985248, 50)
        self.assertGreater(held(13, 735), 200)            # Combat School: slutackordet släpps direkt men klingar i sekunder
        self.assertEqual(held(9, 12), 9)                  # en kort lucka före nästa ton är kvar
        self.assertEqual(held(3, 5), 5)

    def test_tail_is_not_heard_twice(self):
        ins = Instrument("", 0x0D, 0xFB, False, [])       # Commando: gaten är öppen en ruta, tonen klingar i elva till
        self.assertEqual(notes.after([Note(0, 0, 1, 12, [Segment(0, 12, 93)])], ins, 985248, 50), 0)
        self.assertGreater(notes.after([Note(0, 0, 13, 735, [Segment(0, 735, 60)])], Instrument("", 0x5A, 0xEF, False, []), 985248, 50), 1)

    def test_columns(self):
        t = notes.Track()
        row = lambda tick: (tick // 6, tick % 6 * 256 // 6)
        for e in ((0, 12, 48, 127, 0), (0, 12, 52, 127, 0), (12, 14, 50, 64, 0), (18, 24, 50, 127, 0)):
            t.add(*e, row)
        cells = t.cells(row)
        self.assertEqual(len(t.columns), 2)
        self.assertEqual([cells[0][k]["Note"] for k in (0, 1)], ["C-4", "E-4"])
        self.assertEqual(cells[2][0], {"Note": "D-4", "Instrument": "00", "Volume": "40"})
        self.assertEqual(cells[2][1]["Note"], "OFF")
        self.assertEqual(cells[3][0]["Note"], "D-4")         # tonen på nästa rad tar över, inget notslut behövs


if __name__ == "__main__":
    unittest.main()
