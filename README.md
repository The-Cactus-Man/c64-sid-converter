# C64 SID Converter

Converts Commodore 64 SID music to tracker modules (`.xm`) and Renoise songs (`.xrns`) that you can actually edit.

The goal is not a module that sounds exactly like the SID file. The goal is to carry over the **notes and effects**, so
that a tune can be replayed and remixed with other instruments. It is made with [Renoise](https://www.renoise.com/) in
mind, and avoids XM features that Renoise drops on import.

## Install

Needs Python 3.10 or newer.

    pip install git+https://github.com/The-Cactus-Man/c64-sid-converter

## Use

    sidconvert tune.sid

This asks for the format, the subtunes (short ones are listed as sound effects) and the folder. With any option it does not ask:

    sidconvert tune.sid -o out

This writes `tune.xm`, a reference recording of the original (`tune_original.wav`) and one recording per SID voice.

| Option | |
|---|---|
| `-s 2` | convert subtune 2 |
| `--seconds 180` | maximum length |
| `--no-wav` | skip the reference recordings |
| `-f xrns` | write a Renoise song instead of XM (`both` writes both). Fades are smooth, slides and arpeggios can play at the same time, and pulse width and filter sweeps become automation |
| `--no-sweeps` | leave out all macro automation from the `.xrns`, so that more patterns repeat |
| `--layout instrument` | one track per instrument instead of one per SID voice, handy for remixing. An instrument that plays in several voices at once gets an extra track |
| `--layout sound` | one track per kind of sound (same waveform and envelope) |
| `--vst` | write a Renoise song (`tune_vst.xrns`) where the notes are played by the free synth [Surge XT](https://surge-synthesizer.github.io/), see below |
| `--notes chords` | experimental: write a Renoise song (`tune_chords.xrns`) with nothing but notes, for any synth, see below. `--notes fast` keeps arpeggios as fast notes (`tune_fast.xrns`) |
| `--songlengths FILE` | path to `Songlengths.md5` |

On Windows you can also drop SID files on `SID Converter.bat` in a downloaded copy of this repository. It asks the
same questions.

The tune ends where it loops or goes silent. If it does neither, the length is looked up in `Songlengths.md5` from the
[High Voltage SID Collection](https://www.hvsc.c64.org/). The file is found automatically if the tune is inside an HVSC
folder. Otherwise use `--songlengths` or set the environment variable `SID_SONGLENGTHS`. Without it, 400 seconds are
analysed.

## What ends up where

- **In the patterns:** notes, note-offs, slides, vibrato, arpeggios and fades (written as volume values, one per row).
- **In the instruments:** the ADSR envelope and a short, static waveform. Drums and sound effects are short recordings.
- **Pulse width and filter sweeps** are left out of XM, which has no effects for them. In `.xrns` they are automation curves on the instrument macros "Pulse width" and "Filter cutoff", which blend between two or more plain samples. If you swap the instrument, link the macro to whatever you like in the new one. Sweeps that this kind of blend cannot follow well are left out.
- **One voice playing two pitches by turns**, switching every frame, becomes one note in `.xrns`, with the switching as automation of the macro "Pitch" (0.5 = no change, full range = ±96 semitones). In XM, and with `--no-sweeps`, it becomes two notes in separate channels.

One tick is one SID frame, so arpeggios and slides run at their original speed. The BPM is therefore usually 125 and does
not show the musical tempo.

Instruments named `... held` are the same sound without the attack. They take over when an arpeggio changes chord in the
middle of a note. If you replace an instrument, replace its `held` version too.

## Played by a synth (`--vst`)

`sidconvert tune.sid --vst` writes `tune_vst.xrns`, where every instrument except the drums is played by Surge XT (VST3).
Surge XT must be installed, both where you convert (on Windows, in its default folder) and where you play the song. The
sounds are stored in the song, so there is nothing to load.

- Each instrument has its own track, and an instrument that plays in several voices at once gets more than one.
- The Surge sound has the waveform, envelope and filter of the SID instrument, and a burst of noise in the attack if the original has one.
- Slides, vibrato and arpeggios are automation of Surge's own pitch parameter, because Renoise's pitch effects do not reach plugins.
- Pulse width, filter and noise that comes and goes are automation of Surge's macros, which are named after what they do. Ring modulation and sync are automation of an oscillator's pitch, because macros are too slow for them.
- If a voice moves on to another sound while a note still rings, the track volume cuts it off, as in the SID.
- Change the sound in Surge as you like: notes and pitch automation keep working. With another synth, only the notes and volumes carry over as they are. Point the *Instr. Automation* device at that synth's pitch parameter to get the rest.

## For any synth (`--notes`, experimental)

This mode is new and only tried on a few tunes. Expect some wrong or missing notes, and the result may change in later versions.

`sidconvert tune.sid --notes chords` writes a song with only notes, note-offs and volumes, so you can use any plugin and
any patch. Nothing in the song controls the synth. If Surge XT is installed, it is loaded with a simple version of each SID
sound to begin with, otherwise the instruments are samples. Drums are always samples.

- Arpeggios become chords. With `--notes fast` they stay fast notes, one SID frame each, which suits one-voice (mono) patches. Those patterns have more rows per beat.
- Slow slides become semitone steps. Fast slides only keep the note they land on.
- Vibrato, pulse width and filter movements are left out. Use the ones in your synth.
- A note that is released at once but rings for a long time in the SID is held for as long as it is heard, so that it works without a long release.

## Limitations

- Tunes for more than one SID chip and tunes written in BASIC are not supported.
- Tunes with their own software synth (such as Hi Fi Sky) are only partly converted: the notes of the digital voices never reach the SID chip.
- RSID tunes run on a small built-in C64 emulation without badlines, so some may not work.
- An XM cell only holds one effect (`.xrns` has no such limit), so an effect is occasionally left out. The program tells you when that happens.
- `.xrns` export and `--vst` are new and only tested with Renoise 3.5.3 on Windows. `.mid` export is planned.

## How it works

`sidfile.py` runs the player routine on an emulated 6502 (`cpu6502.py`, `c64.py`) and logs every write to the SID chip.
`analyze.py` turns the log into notes, effects and instruments (`model.py`), `digi.py` finds sampled drums, `render.py`
records the instruments with [pyresidfp](https://github.com/pyresidfp/pyresidfp), and `xm.py` writes the module.

The scripts in `tools/` compare a module with the original and look for common faults. `compare.py` needs an `ffmpeg`
with libopenmpt. Code comments are in Swedish.

    python -m unittest discover -s tests

## License

GPL-3.0-or-later, see [LICENSE](LICENSE). SID tunes belong to their composers. Converting one does not give you the right
to publish the result.
