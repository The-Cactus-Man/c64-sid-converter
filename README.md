# C64 SID Converter

Converts Commodore 64 SID music to tracker modules (`.xm`) that you can actually edit.

The goal is not a module that sounds exactly like the SID file. The goal is to carry over the **notes and effects**, so
that a tune can be replayed and remixed with other instruments. It is made with [Renoise](https://www.renoise.com/) in
mind, and avoids XM features that Renoise drops on import.

## Install

Needs Python 3.10 or newer.

    pip install git+https://github.com/The-Cactus-Man/c64-sid-converter

## Use

    sidconvert tune.sid -o out

This writes `tune.xm`, a reference recording of the original (`tune_original.wav`) and one recording per SID voice.

| Option | |
|---|---|
| `-s 2` | convert subtune 2 |
| `--seconds 180` | maximum length |
| `--no-wav` | skip the reference recordings |
| `--layout sound` | one track per sound instead of one per SID voice |
| `--songlengths FILE` | path to `Songlengths.md5` |

The tune ends where it loops or goes silent. If it does neither, the length is looked up in `Songlengths.md5` from the
[High Voltage SID Collection](https://www.hvsc.c64.org/). The file is found automatically if the tune is inside an HVSC
folder. Otherwise use `--songlengths` or set the environment variable `SID_SONGLENGTHS`. Without it, 400 seconds are
analysed.

## What ends up where

- **In the patterns:** notes, note-offs, slides, vibrato, arpeggios and fades (written as volume values, one per row).
- **In the instruments:** the ADSR envelope and a short, static waveform. Drums and sound effects are short recordings.
- **Not included:** pulse width and filter sweeps, since XM has no effects for them.

One tick is one SID frame, so arpeggios and slides run at their original speed. The BPM is therefore usually 125 and does
not show the musical tempo.

Instruments named `... held` are the same sound without the attack. They take over when an arpeggio changes chord in the
middle of a note. If you replace an instrument, replace its `held` version too.

## Limitations

- Tunes for more than one SID chip and tunes written in BASIC are not supported.
- RSID tunes run on a small built-in C64 emulation without badlines, so some may not work.
- An XM cell only holds one effect, so an effect is occasionally left out. The program tells you when that happens.
- `.xrns` and `.mid` export are planned.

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
