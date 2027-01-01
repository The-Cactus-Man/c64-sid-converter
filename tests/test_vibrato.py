import unittest

import numpy as np

from sidconvert.analyze import analyze
from sidconvert.sidfile import RegLog


class VibratoTest(unittest.TestCase):
    def test_slow_shallow_vibrato(self):
        """Blasta: tonhöjden ändras så lite per ruta att ingen ruta räknades som rörelse."""
        regs = np.zeros((1000, 25), np.uint8)
        regs[:, 24] = 15
        for a in range(0, 800, 200):
            t = np.arange(199)
            f = np.round(9000 * 2 ** (0.07 * np.sin(2 * np.pi * t / 40) / 12)).astype(int)
            regs[a:a + 199, 0], regs[a:a + 199, 1] = f & 255, f >> 8
            regs[a:a + 199, 4], regs[a:a + 199, 6] = 0x21, 0xF0
        song = analyze(type("Sid", (), dict(title="", author="", released="", model8580=False)),
                       RegLog(985248, 19656, regs, [[] for _ in regs]), None)
        notes = [n for i in song.instruments for n in i.notes]
        self.assertEqual(len(notes), 4)
        self.assertAlmostEqual(notes[0].vib_depth, 0.07, 1)
        self.assertLess(notes[0].vib_from, notes[0].vib_to)


if __name__ == "__main__":
    unittest.main()
