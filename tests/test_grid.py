import unittest

import numpy as np

from sidconvert.analyze import find_grid


class GridTest(unittest.TestCase):
    def test_voices_one_frame_apart(self):
        """Stämmorna börjar 0, 1 och 2 rutor efter varje steg, som i Platoon."""
        rng = np.random.default_rng(1)
        on = [8 * s + int(v) for s in range(300) for v in rng.choice(3, rng.integers(1, 4), replace=False)]
        grid, frames, steps = find_grid(on)
        self.assertEqual(grid, 8)
        self.assertLess(max(abs(f - frames[0] - 8 * s) for f, s in zip(frames, steps)), 3)

    def test_swing_keeps_its_exact_place(self):
        on = [x for k in range(200) for x in (15 * k, 15 * k + 5, 15 * k + 10, *([15 * k + 13] if k % 4 == 0 else []))]
        grid, frames, steps = find_grid(on)
        self.assertEqual(grid, 5)
        self.assertLess(max(abs(5 * s - f) for f, s in zip(frames, steps)), 1)


if __name__ == "__main__":
    unittest.main()
