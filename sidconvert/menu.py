"""Frågar efter format, underlåtar och mapp och konverterar sedan. Körs av "SID Converter.bat" och av sidconvert utan val."""
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import songlengths
from .sidfile import SidFile, capture

FORMATS = {"1": (".xm", "tracker module", ["-f", "xm"], ".xm"),
           "2": (".xrns", "Renoise song with samples", ["-f", "xrns"], ".xrns"),
           "3": (".xrns VSTi", "Renoise song played by Surge XT", ["--vst"], "_vst.xrns"),
           "4": (".xrns notes", "Renoise song for any synth: only notes, no automation (experimental)", None, None)}
ARPEGGIOS = {"1": "chords", "2": "fast"}
SHORT = 12                     # sekunder; kortare underlåtar räknas som ljudeffekter
SCAN = 25                      # så länge lyssnar vi när längden inte finns i Songlengths.md5
JOBS = max(1, min(3, (os.cpu_count() or 2) // 2))


def active_seconds(regs, fps):
    """Sekunder tills stämmorna slutat ändras. En ton som bara ligger kvar räknas inte."""
    voices = np.asarray(regs)[:, :21]
    changed = np.flatnonzero((voices[1:] != voices[:-1]).any(axis=1))
    return (int(changed[-1]) + 2) / fps if len(changed) else 0.0


def scan(job):
    path, song = job
    try:
        log = capture(SidFile.read(path), song, SCAN)
        return active_seconds(log.regs, log.fps)
    except Exception:                                   # en trasig underlåt ska inte stoppa de andra
        return None


def find_lengths(path, sid):
    """{underlåt: sekunder eller None}, och om längderna är uppmätta här (då är SCAN det längsta som syns)."""
    songs = range(1, sid.songs + 1)
    db = songlengths.find_database(path)
    found = {n: songlengths.lookup(path, n, sid.songs, db) for n in songs} if db else {}
    if db and all(found.values()):
        return {n: hit[0] for n, hit in found.items()}, False
    if sid.songs == 1:
        return {1: None}, False
    print(f"Listening to {sid.songs} subtunes ...", flush=True)
    with ProcessPoolExecutor(min(JOBS, sid.songs)) as pool:
        return dict(zip(songs, pool.map(scan, [(path, n) for n in songs]))), True


def group(lengths):
    """(musik, ljudeffekter). Är allt kort finns det inget att skilja åt."""
    effects = [n for n, s in lengths.items() if s is not None and s < SHORT]
    music = [n for n in lengths if n not in effects]
    return (music, effects) if music else (effects, [])


def parse_numbers(text, last):
    """"1,3-5" -> [1, 3, 4, 5]; ValueError om något inte finns."""
    out = []
    for part in text.replace(",", " ").split():
        a, _, b = part.partition("-")
        a, b = int(a), int(b or a)
        if not 1 <= a <= b <= last:
            raise ValueError(part)
        out += range(a, b + 1)
    if not out:
        raise ValueError(text)
    return sorted(set(out))


def short_list(numbers):
    """[1, 2, 3, 7] -> "1-3, 7"."""
    runs = []
    for n in numbers:
        if runs and n == runs[-1][1] + 1:
            runs[-1][1] = n
        else:
            runs.append([n, n])
    return ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in runs)


def ask(text, default, check):
    while True:
        answer = input(f"{text} [{default}]: ").strip() or default
        try:
            return check(answer)
        except (KeyError, ValueError):
            print("  Sorry, that is not one of the choices.")


def choose_songs(sid, lengths, measured):
    if sid.songs == 1:
        return [1], []
    music, effects = group(lengths)

    def show(n):
        s = lengths[n]
        if s is None:
            return f"{n} (?)"
        long = measured and s > SCAN - 2
        return f"{n} ({'over ' if long else ''}{int(SCAN if long else s) // 60}:{int(SCAN if long else s) % 60:02})"

    print(f"\n{sid.songs} subtunes, the main one is {sid.start}")
    for name, part in (("Music", music), (f"Sound effects and jingles under {SHORT} s", effects)):
        if part:
            print(f"  {name}:")
            for i in range(0, len(part), 6):
                print("    " + "   ".join(f"{show(n):14}" for n in part[i:i + 6]).rstrip())
    print("  Numbers (such as 1,3-5), A = all" + (", M = all music, E = all sound effects" if effects else ""))
    words = {"a": list(lengths)} | ({"m": music, "e": effects} if effects else {})
    return ask("Subtunes", str(sid.start),
               lambda t: words[t.lower()] if t.lower() in words else parse_numbers(t, sid.songs)), effects


def choose_folder(path):
    print(f"\nSave in\n  1  the same folder: {path.parent}\n  2  a subfolder: {path.parent / path.stem}\n"
          "  3  another folder (or type the path here)")

    def check(t):
        if t == "1":
            return path.parent
        if t == "2":
            return path.parent / path.stem
        if t == "3":
            t = input("Folder: ")
        t = t.strip().strip('"')
        if not t or t.isdigit():
            raise ValueError(t)
        return (path.parent / t).resolve()              # en halv sökväg utgår från låtens mapp

    return ask("Folder", "1", check)


def run(job):
    args, target, effect = job
    p = subprocess.run([sys.executable, "-m", "sidconvert", *args], capture_output=True, text=True, encoding="utf-8",
                       errors="replace")
    if p.returncode:
        error = (p.stderr.strip().splitlines() or ["unknown error"])[-1]
        return f"  FAILED  {target.name}: {error.removeprefix('Error: ')}", False
    notes = [s for s in p.stdout.splitlines() if s.startswith(("WARNING", "Note:"))
             and not (effect and "grid" in s)]           # en ljudeffekt har ingen takt att hitta
    return "\n".join([f"  OK      {target}"] + [f"          {s}" for s in notes]), True


def convert(path):
    sid = SidFile.read(path)
    print(f"\n{'=' * 70}\n{sid.title} - {sid.author} ({sid.released})\n{path}")
    print("\nFormat")
    for key, (name, text, *_) in FORMATS.items():
        print(f"  {key}  {name:12} {text}")
    formats = ask("Format, or several such as 1,3", "2",
                  lambda t: [FORMATS[k] for k in dict.fromkeys(t.replace(",", " ").split())] or FORMATS[t])
    if any(f[2] is None for f in formats):
        print("\nArpeggios in the song for any synth\n  1  chords      good for pianos, pads and strings\n"
              "  2  fast notes  the C64 sound, best with one-voice (mono) patches")
        kinds = ask("Arpeggios, or both as 1,2", "1",
                    lambda t: [ARPEGGIOS[k] for k in dict.fromkeys(t.replace(",", " ").split())] or ARPEGGIOS[t])
        formats = [g for f in formats for g in
                   ([f] if f[2] else [(f[0], f[1], ["--notes", k], f"_{k}.xrns") for k in kinds])]
    lengths, measured = find_lengths(path, sid)
    songs, effects = choose_songs(sid, lengths, measured)
    folder = choose_folder(path)

    jobs = []
    for n in songs:
        # många låtar på en gång: ljudeffekterna för sig, så att musiken är lätt att hitta
        out = folder / "effects" if n in effects and len(songs) > 1 else folder
        base = path.stem + (f"_{n}" if sid.songs > 1 else "")
        for _, _, options, ending in formats:
            args = [str(path), *options, "--no-wav", "-o", str(out)]
            if sid.songs > 1:
                args += ["-s", str(n)]
            if measured and n in effects:
                args += ["--seconds", str(round(lengths[n] + 3, 1))]
            jobs.append((args, out / (base + ending), n in effects))
    old = [j for j in jobs if j[1].exists()]
    if old:
        print(f"\n{len(old)} of {len(jobs)} files already exist, such as {old[0][1].name}")
        if ask("Overwrite them? Y = yes, N = keep them and make the rest", "N",
               lambda t: {"y": True, "n": False}[t.lower()]) is False:
            jobs = [j for j in jobs if j not in old]
    if not jobs:
        print("Nothing to do.")
        return
    print(f"\nConverting {len(jobs)} file{'s' * (len(jobs) > 1)}, this can take a while ...", flush=True)
    good = 0
    with ThreadPoolExecutor(JOBS) as pool:
        for text, ok in pool.map(run, jobs):
            print(text, flush=True)
            good += ok
    print(f"Done: {good} of {len(jobs)} converted, subtunes {short_list(songs)}" if sid.songs > 1
          else f"Done: {good} of {len(jobs)} converted")


def main():
    files = sys.argv[1:]
    try:
        if not files:
            files = [input("Drag a SID file here and press Enter: ").strip().strip('"')]
        for f in files:
            try:
                convert(Path(f).resolve())
            except (ValueError, RuntimeError, OSError) as e:
                print(f"Error: {f}: {e}")
    except (KeyboardInterrupt, EOFError):
        print("\nStopped.")


if __name__ == "__main__":
    main()
