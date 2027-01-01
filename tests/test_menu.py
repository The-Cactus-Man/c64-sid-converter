import unittest
from unittest import mock

import numpy as np

from sidconvert import menu
from sidconvert.__main__ import asks


class MenuTest(unittest.TestCase):
    def test_numbers(self):
        self.assertEqual(menu.parse_numbers("1,3-5 4", 9), [1, 3, 4, 5])
        for bad in ("0", "10", "5-3", "x", ","):
            with self.assertRaises(ValueError):
                menu.parse_numbers(bad, 9)
        self.assertEqual(menu.short_list([1, 2, 3, 7]), "1-3, 7")

    def test_asks_only_without_options_and_in_a_terminal(self):
        with mock.patch("sys.stdin") as i, mock.patch("sys.stdout") as o:
            i.isatty.return_value = o.isatty.return_value = True
            self.assertTrue(asks([]) and asks(["a.sid", "b.sid"]))
            self.assertFalse(asks(["a.sid", "-s", "2"]))
            i.isatty.return_value = False
            self.assertFalse(asks(["a.sid"]))

    def test_short_subtunes_are_effects(self):
        self.assertEqual(menu.group({1: 200, 2: 3, 3: None, 4: 11}), ([1, 3], [2, 4]))
        self.assertEqual(menu.group({1: 2, 2: 3}), ([1, 2], []))       # bara korta: inget att skilja åt

    def test_held_note_is_not_activity(self):
        regs = np.zeros((500, 25), np.uint8)
        regs[50:, 4] = 0x41
        regs[:, 24] = np.arange(500) % 16                              # volymen räknas inte
        self.assertAlmostEqual(menu.active_seconds(regs, 50), 51 / 50)


if __name__ == "__main__":
    unittest.main()
