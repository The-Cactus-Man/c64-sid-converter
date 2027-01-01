import re
import unittest
import xml.etree.ElementTree as tree

import numpy as np

from sidconvert import analyze, surge, vst, xm, xrns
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
            data = surge.patch("t", (0x11, 0, 0, 0, 0), 0x0F, sr, 985248, False,
                               release=None if tail is None else surge.release_time(sr, 985248, tail))
            return 2 ** float(re.search(rb'<a_env1_release [^>]*value="([^"]*)"', data).group(1))
        self.assertAlmostEqual(release(0xFF, 0.06), 0.44, 3)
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
        self.assertRegex(ring, r'<a_osc2_pitch [^>]*value="0\.0+" extend_range="1" />')
        leap = text(0x43, [(surge.LEAP, -84, 84)])
        self.assertRegex(leap, r'<a_osc1_pitch [^>]*value="0\.0+" extend_range="1" />')
        sync = text(0x43, [(surge.SYNC, -24, 0)])
        self.assertRegex(sync, r'<a_osc1_param4 [^>]*value="24\.0+"[^>]*><modrouting source="7" depth="-24\.0+"')
        self.assertRegex(text(0x11, [(surge.NOISY, 60, 60)]), r'<a_level_noise [^>]*value="0\.0+"[^>]*><modrouting source="7" depth="1\.0+"')

    def test_a_jumping_partner_sets_the_pitch_directly(self):
        def controls(low):
            regs = np.zeros((60, 25), np.uint8)
            regs[:, 7:12] = 0, 32, 0, 2, 0x43                       # stämma 2 synkas av stämma 1
            regs[:, 1] = np.where(np.arange(60) % 2, low, 64)
            log = type("Log", (), dict(regs=regs, clock=985248, fps=50.0))
            ins = Instrument("pulse sync", 0, 0xF0, False, [(0x43, 512, 0, 0, 0x0F, 8192)] * 12, [Note(1, 0, 60, 60, [])])
            return vst._partners(ins, (0x43, 512, 0, 0, 0x0F), log)
        (axis, _, _, _, values), = controls(1)
        self.assertEqual(axis, surge.LEAP)
        np.testing.assert_allclose((values[:2] - 0.5) * 168, (12, 0))     # långt under: den egna tonen
        self.assertAlmostEqual((controls(14)[0][4][1] - 0.5) * 168, 12 * np.log2(28 / 32))       # andra övertonen ligger närmast
        self.assertEqual(controls(64)[0][0], surge.SYNC)
        self.assertIn("<ParameterNumber1>258</ParameterNumber1>", vst._device(0, "x", controls(1)))

    def test_one_frame_longer_noise_is_the_same_sound(self):
        regs = np.zeros((400, 25), np.uint8)
        regs[:, 3] = 4
        log = type("Log", (), dict(regs=regs, clock=985248, fps=50.0))
        notes = [Note(0, i * 13, i * 13 + 1, i * 13 + 13, [Segment(i * 13, i * 13 + 13, 60)]) for i in range(8)]
        key = lambda *look: ("tone", 0x09, 0x0C, look, False, 0)
        usual, longer, later, other = key(64, 128, 128, 64), key(64, 128, 128, 128), key(64, 64, 128, 128), key(128, 64, 64, 64)
        keys = [usual, usual, usual, usual, longer, later, other, other]
        analyze.join_jitter(notes, keys, log)
        self.assertEqual(keys, [usual] * 6 + [other] * 2)

    def test_few_long_tails_are_kept(self):
        joined = [Note(0, i * 10, i * 10 + 10, i * 10 + 10, []) for i in range(20)]
        ringing = Note(0, 300, 350, 450, [])
        self.assertAlmostEqual(vst.tail([*joined, ringing], 50.0), 2.0)
        self.assertEqual(vst.tail(joined, 50.0), 0)
        out = vst.silence([*joined, ringing], 600, 50.0, 8.0)          # sista bundna tonen klipps, 200-300, och svansen vid 450
        self.assertEqual((out[199], out[200], out[299], out[300], out[449], out[450]), (1, 0, 0, 1, 1, 0))
        self.assertIsNone(vst.silence([*joined, ringing], 600, 50.0, 0.4))

    def test_a_short_hit_falls_by_itself(self):
        notes = [Note(0, i * 6, i * 6 + 1, i * 6 + 6, []) for i in range(8)]
        self.assertAlmostEqual(vst.hit(notes, 50.0), 0.02)
        self.assertIsNone(vst.hit([Note(0, 0, 5, 6, [])] * 8, 50.0))
        if surge.TEMPLATE.exists():
            text = surge.patch("t", (0x41, 1024, 0, 0, 0), 0x0F, 0xC4, 985248, False, hit=0.02).decode("latin1")
            value = lambda key: float(re.search(rf'<{key} [^>]*value="([^"]*)"', text).group(1))
            self.assertEqual(value("a_env1_sustain"), 0)
            self.assertAlmostEqual(2 ** value("a_env1_decay"), 0.103, 2)          # 36 ms kvar på toppen, sedan 67 ms fall

    def test_synced_triangle_has_two_overtones(self):
        regs = np.zeros((60, 25), np.uint8)
        regs[:, 7:12] = 0, 32, 0, 0, 0x13
        regs[:, 1] = np.where(np.arange(60) % 2, 16, 9)               # styrstämman: 16/32 och 9/32 av den egna
        log = type("Log", (), dict(regs=regs, clock=985248, fps=50.0))
        ins = Instrument("tri sync", 0, 0xF0, False, [(0x13, 0, 0, 0, 0x0F, 8192)] * 12, [Note(1, 0, 60, 60, [])])
        found = {c[0]: c for c in vst._partners(ins, (0x13, 0, 0, 0, 0x0F), log)}
        tone = lambda axis: (found[axis][4][:2] - 0.5) * 168
        np.testing.assert_allclose(tone(surge.LEAP), (12 * np.log2(4 * 9 / 32), 0), atol=1e-9)
        self.assertAlmostEqual(tone(surge.SIDE)[0], 12 * np.log2(3 * 9 / 32))
        self.assertEqual(found[surge.SIDE_LEVEL][4][1], 0)            # exakt på en överton: bara den hörs
        self.assertGreater(found[surge.SIDE_LEVEL][4][0], 0.6)
        if surge.TEMPLATE.exists():
            text = surge.patch("t", (0x13, 0, 0, 0, 0), 0, 0xF0, 985248, False, [c[:3] for c in found.values()]).decode("latin1")
            self.assertRegex(text, r'<a_level_o2 [^>]*>(<modrouting [^>]*/>)+</a_level_o2>')

    def test_steady_sound_has_no_lead(self):
        ins = Instrument("pulse", 0x06, 0x4B, False, [(0x41, 1024, 0, 0, 0x0F, 5000)] * 12)
        self.assertIsNone(vst.lead(ins, (0x41, 1024, 0, 0, 0x0F), 985248, 50.0))

    @unittest.skipUnless(surge.TEMPLATE.exists(), "Surge XT is not installed")
    def test_renoise_sends_an_octave_low(self):
        self.assertIn("<Transpose>12</Transpose>", surge.plugin(surge.patch("t", (0x41, 1024, 0, 0, 0), 0, 0xF0, 985248, True)))


if __name__ == "__main__":
    unittest.main()
