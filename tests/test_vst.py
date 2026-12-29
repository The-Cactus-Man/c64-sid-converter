import re
import unittest
import xml.etree.ElementTree as tree

import numpy as np

from sidconvert import surge, vst, xm, xrns
from sidconvert.analyze import split_segments
from sidconvert.model import Instrument, Note, Segment, Song


def lane(curve, segments=None, gate=None):
    """Ett spår med en enda ton, sex rutor per rad. Ger (celler, avvikelse från noten per ruta)."""
    size = len(curve)
    n = Note(0, 0, gate or size, size, segments or split_segments(curve, 0, size), inst=0, curve=curve)
    ins = Instrument("pulse", 0x09, 0xF0, False, [], family=("tone",), notes=[n])
    steps = size // 6 + 2
    song = Song("", "", 50.12, 6.0, [6 * i for i in range(steps + 1)], list(range(steps + 1)))
    song.instruments, song.steps, song.layout = [ins], steps, "instrument"
    chans = xm.allocate_channels(song)
    patterns, _, fpr, speed, *_ = xm.build_patterns(song, chans, 985248, rich=True)
    grid = vst.Grid(song, patterns, fpr, speed, 6 * steps)
    away = vst.rewrite(chans[0], 0, patterns, grid)
    return [r[0] for p in patterns for r in p], away, speed


class VstTest(unittest.TestCase):
    def test_vibrato_becomes_bend(self):
        curve = 60 + 0.5 * np.sin(np.arange(48) * np.pi / 4)
        cells, away, _ = lane(curve)
        self.assertEqual(cells[0].note, xm.xm_note(60))
        np.testing.assert_allclose(away[:48], curve - 60, atol=1e-6)
        self.assertFalse(any(f in (1, 2, 3, 4, 0xE) for c in cells for f, _ in [(c.fx, 0), *c.more]))

    def test_arpeggio_becomes_automation(self):
        curve = np.tile([60.0, 64.0, 67.0], 16)
        cells, away, _ = lane(curve, [Segment(0, 48, 60, arp=(4, 7))])
        self.assertFalse(any(c.arg for c in cells if c.fx != 0x14))
        np.testing.assert_allclose(away[:48], curve - 60, atol=1e-6)

    def test_tied_note_moves_to_the_other_column(self):
        cells = [xm.Cell() for _ in range(6)]
        for r, note, fx in ((0, 40, 0), (2, 45, 3), (3, xm.KEYOFF, 0), (4, 40, 0)):
            cells[r].note, cells[r].fx, cells[r].lane = note, fx, 0
        text = vst.Lane().lines(cells, 6)
        rows = [tree.fromstring(x + "</Line>") for x in text.split("</Line>")[:-1]]
        columns = [[c.findtext("Note") for c in r.iter("NoteColumn")] for r in rows]
        self.assertEqual(columns[1], ["OFF", xrns.note_name(44)])
        self.assertEqual(columns[2], [None, "OFF"])            # notslutet hör till kolumnen som ljuder
        self.assertEqual(columns[3], [xrns.note_name(39)])

    def test_own_envelope_becomes_volume(self):
        ins = Instrument("pulse", 0x00, 0xF0, False, [])
        n = Note(0, 0, 40, 48, [Segment(0, 48, 60)], inst=0, env=(0x00, 0x50))
        out = vst.loudness([n], [ins], 60, 50.0, 985248)
        self.assertAlmostEqual(out[30], 5 / 15, places=2)
        self.assertEqual(out[55], 1)

    def test_note_off_where_the_sid_lets_go(self):
        cells, _, speed = lane(np.full(48, 60.0), gate=24)
        ends = [i * 6 + (c.arg if c.fx == 0x14 else 0) * 6 / speed for i, c in enumerate(cells) if c.note == xm.KEYOFF or c.fx == 0x14]
        self.assertEqual(ends, [24.0])

    def test_cutoff_rises_with_the_register(self):
        for chip in (True, False):
            hz = [surge.cutoff_hz(v, chip) for v in range(0, 2048, 64)]
            self.assertTrue(all(a < b for a, b in zip(hz, hz[1:])))

    @unittest.skipUnless(surge.TEMPLATE.exists(), "Surge XT is not installed")
    def test_surge_patch(self):
        data = surge.patch("a/b", (0x41, 1024, 0, 0, 0), 0x09, 0xA9, 985248, True, [(0, 512, 2048)])
        text = data[data.find(b"<?xml"):].decode()
        self.assertIn('<a_pitch type="2" value="0.00000000000000" extend_range="1" />', text)
        self.assertIn('<modrouting source="7" depth="0.375000"', text)
        self.assertEqual(int.from_bytes(data[56:60], "big"), len(data) - 60)
        tree.fromstring(text)

    @unittest.skipUnless(surge.TEMPLATE.exists(), "Surge XT is not installed")
    def test_noise_at_the_start_of_a_sound(self):
        ins = Instrument("pulse/noise", 0x06, 0x4B, False, [(c, 1024, 0, 0, 0x0F, 5000) for c in (0x41, 0x81, 0x81, *[0x41] * 9)])
        hit = vst.lead(ins, (0x41, 1024, 0, 0, 0x0F), 985248, 50.0)
        np.testing.assert_allclose(hit[:2], (0.02, 0.06))
        data = surge.patch("t", (0x41, 1024, 0, 0, 0), 0x06, 0x4B, 985248, False, lead=hit)
        text = data[data.find(b"<?xml"):].decode()
        tree.fromstring(text)
        self.assertIn('<a_mute_noise type="0" value="0"', text)
        self.assertIn('<modrouting source="17" depth="-1.000000"', text)

    @unittest.skipUnless(surge.TEMPLATE.exists(), "Surge XT is not installed")
    def test_release_is_no_longer_than_in_the_song(self):
        def release(sr, tail):
            data = surge.patch("t", (0x11, 0, 0, 0, 0), 0x0F, sr, 985248, False, tail=tail)
            return 2 ** float(re.search(rb'<a_env1_release [^>]*value="([^"]*)"', data).group(1))
        self.assertAlmostEqual(release(0xFF, 0.06), 0.22, 3)
        self.assertAlmostEqual(release(0xF0, 5.0), release(0xF0, None), 6)          # kort release rörs inte

    @unittest.skipUnless(surge.TEMPLATE.exists(), "Surge XT is not installed")
    def test_noise_plays_on_when_the_note_is_released(self):
        data = surge.patch("t", (0x41, 1024, 0, 0, 0), 0x06, 0x4B, 985248, False, lead=(0.02, 0.06, 0x81, 2048, 60))
        self.assertIn(b'<a_lfo0_release type="2" value="5.0', data)

    @unittest.skipUnless(surge.TEMPLATE.exists(), "Surge XT is not installed")
    def test_ring_sync_and_noise_follow_a_macro(self):
        def text(ctrl, sweeps):
            data = surge.patch("t", (ctrl, 1024, 0, 0, 0), 0x06, 0x4B, 985248, False, sweeps)
            xml = data[data.find(b"<?xml"):].decode()
            tree.fromstring(xml)
            return xml
        ring = text(0x15, [(surge.RING, -24, 0)])
        self.assertIn('<a_mute_ring12 type="0" value="0"', ring)
        self.assertRegex(ring, r'<a_osc2_pitch [^>]*value="-2\.0+"[^>]*><modrouting source="7" depth="2\.0+"')
        sync = text(0x43, [(surge.SYNC, -24, 0)])
        self.assertRegex(sync, r'<a_osc1_param4 [^>]*value="24\.0+"[^>]*><modrouting source="7" depth="-24\.0+"')
        self.assertRegex(text(0x11, [(surge.NOISY, 60, 60)]), r'<a_level_noise [^>]*value="0\.0+"[^>]*><modrouting source="7" depth="1\.0+"')

    def test_steady_sound_has_no_lead(self):
        ins = Instrument("pulse", 0x06, 0x4B, False, [(0x41, 1024, 0, 0, 0x0F, 5000)] * 12)
        self.assertIsNone(vst.lead(ins, (0x41, 1024, 0, 0, 0x0F), 985248, 50.0))

    @unittest.skipUnless(surge.TEMPLATE.exists(), "Surge XT is not installed")
    def test_renoise_sends_an_octave_low(self):
        self.assertIn("<Transpose>12</Transpose>", surge.plugin(surge.patch("t", (0x41, 1024, 0, 0, 0), 0, 0xF0, 985248, True)))


if __name__ == "__main__":
    unittest.main()
