"""python -m sidconvert tune.sid [-o folder]. Utan några val ställer menu.py frågor i stället."""
import argparse
import sys
import wave
from pathlib import Path

import numpy as np

from . import __version__, notes as plain_notes, songlengths, vst, xm, xrns
from .analyze import analyze
from .render import render_log
from .sidfile import SidFile, capture
from .xm import LOST


def write_wav(path, x, rate=44100):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(np.asarray(x, np.int16).tobytes())


def asks(args):
    """Bara filer, inga val, och någon som kan svara. Skript utan terminal får standardvalen."""
    return not any(a.startswith("-") for a in args) and sys.stdin.isatty() and sys.stdout.isatty()


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    if asks(sys.argv[1:]):
        from . import menu
        return menu.main()
    ap = argparse.ArgumentParser(prog="sidconvert", description="Converts C64 SID music to tracker modules (XM) and Renoise songs. "
                                 "Without any options it asks what you want.")
    ap.add_argument("sid", help="PSID or RSID file")
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    ap.add_argument("-o", "--out", default=".", help="output folder")
    ap.add_argument("-s", "--song", type=int, help="subtune number (1 = first)")
    ap.add_argument("--seconds", type=float, help="maximum length; overrides Songlengths.md5")
    ap.add_argument("--songlengths", help="path to HVSC's Songlengths.md5")
    ap.add_argument("--layout", choices=("voice", "instrument", "sound"), default="voice",
                    help="voice: one track per SID voice (default), instrument: one track per instrument, "
                         "handy for remixing, sound: one track per kind of sound")
    ap.add_argument("-f", "--format", choices=("xm", "xrns", "both"), default="xm",
                    help="xm (default), xrns: Renoise song, or both")
    ap.add_argument("--vst", action="store_true",
                    help="Renoise song played by the free synth Surge XT, which must be installed (experimental)")
    ap.add_argument("--notes", choices=("chords", "fast"),
                    help="experimental: Renoise song with nothing but notes, for any synth: arpeggios as chords or as fast notes")
    ap.add_argument("--no-sweeps", action="store_true",
                    help="xrns: leave out macro automation (pulse width, filter and pitch), so that more patterns repeat")
    ap.add_argument("--no-wav", action="store_true", help="skip the reference recordings")
    a = ap.parse_args()
    try:
        sid = SidFile.read(a.sid)
        limit, source = a.seconds, "--seconds"
        if not limit:
            db = songlengths.find_database(a.sid, a.songlengths)
            hit = db and songlengths.lookup(a.sid, a.song or sid.start, sid.songs, db)
            limit, source = (hit[0], f"Songlengths via {hit[1]}") if hit else (None, "")
        # lyssna en bit förbi slutet för att kunna känna igen en slinga eller tystnad
        log = capture(sid, a.song, limit + 60 if limit else 400)
        song = analyze(sid, log, limit)
        if song.ending == "given length":
            song.ending = source
        song.layout = a.layout
        song.sweeps = not a.no_sweeps
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        base = Path(a.sid).stem + (f"_{a.song}" if a.song else "")
        if a.vst:
            info = vst.export(song, log, out / f"{base}_vst.xrns", sid.model8580)
        if a.notes:
            info = plain_notes.export(song, log, out / f"{base}_{a.notes}.xrns", sid.model8580, a.notes == "fast")
        for ext, writer in () if a.vst or a.notes else (("xm", xm), ("xrns", xrns)):
            if a.format in (ext, "both"):
                info = writer.export(song, log, out / f"{base}.{ext}", sid.model8580)
    except (ValueError, RuntimeError, OSError) as e:
        sys.exit(f"Error: {e}")
    print(f"{sid.title} - {sid.author} ({sid.released})")
    if sid.songs > 1:
        print(f"Song {a.song or sid.start} of {sid.songs}; choose another with -s")
    loop = f"ends by: {song.ending}" if song.loop_step is None else f"loops to {(song.to_frame(song.loop_step) - song.offset) / song.fps:.1f} s"
    print(f"Length {song.length / song.fps:.1f} s, {loop}, grid {song.grid:.2f} frames")
    notes = info.pop("notes")
    print(", ".join(f"{k} {v}" for k, v in info.items()))
    lost, cut = notes.get(LOST, 0), notes.get("effects that did not fit", 0)
    if cut:
        print(f"Note: {cut} effects did not fit")
    if lost:
        print(f"WARNING: {lost} of {sum(len(i.notes) for i in song.instruments)} notes did not fit and are missing from the module")
    if log.stream:
        print(f"WARNING: voice {log.stream} is the output of a software synth or sample player; its notes are not in the module")
    if song.grid < 3:
        print("WARNING: no steady grid found, notes may be off the rows")
    for i, ins in enumerate(song.instruments, 1):
        print(f"  {i:2} {ins.name:28} {len(ins.notes):4} notes  ADSR {ins.ad:02x}{ins.sr:02x}"
              f"  vibrato {ins.vib_depth:.2f}/{ins.vib_period:.0f}")
    if not a.no_wav:
        n = song.offset + song.length
        jobs = [("original", None)] + [(f"original_v{v + 1}", v) for v in range(3)]
        for name, v in jobs:
            write_wav(out / f"{base}_{name}.wav", render_log(log, n, 44100, sid.model8580, v))


if __name__ == "__main__":
    main()
